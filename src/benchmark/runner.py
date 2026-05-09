"""
Benchmark Çalıştırıcı (Async)

Her iki sistemi (FTS ve RAG) farklı eşzamanlılık seviyelerinde test eder.
Performans metriklerini, kaynak kullanımını ve yanıt kalitesini ölçer.

asyncio.gather() kullanılarak gerçek anlamda I/O eşzamanlılığı sağlanmıştır.

Kullanım:
    python -m src.benchmark.runner --system fts
    python -m src.benchmark.runner --system rag
    python -m src.benchmark.runner --system both
"""

import json
import time
import asyncio
import argparse
import statistics
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils import load_config, QueryResult, ResourceMonitor
from src.system_a.fts_engine import FullTextSearchEngine
from src.system_b.rag_engine import RAGEngine
from src.analysis.stats import confidence_interval_95, bootstrap_ci


console = Console()
PROJECT_ROOT = Path(__file__).parent.parent.parent


class BenchmarkRunner:
    """Benchmark testlerini yöneten ana sınıf (async)."""

    def __init__(self):
        self.config = load_config()
        self.benchmark_config = self.config["benchmark"]
        self.monitor = ResourceMonitor()
        self.results: List[Dict] = []

        queries_path = PROJECT_ROOT / "data" / "test_queries.json"
        with open(queries_path, "r", encoding="utf-8") as f:
            self.test_queries = json.load(f)

    async def run_fts_benchmark(self) -> List[Dict]:
        """Sistem A (Full-Text Search) benchmark testlerini çalıştırır."""
        console.print("\n[bold blue]═══ SİSTEM A: Full-Text Search Benchmark ═══[/bold blue]\n")

        engine = FullTextSearchEngine()
        await engine.connect()

        docs_path = PROJECT_ROOT / "data" / "documents.json"
        with open(docs_path, "r", encoding="utf-8") as f:
            documents = json.load(f)
        await engine.load_documents(documents)

        # Isınma sorguları
        console.print("[dim]Isınma sorguları çalıştırılıyor...[/dim]")
        for i in range(self.benchmark_config["warmup_queries"]):
            q = self.test_queries[i % len(self.test_queries)]
            await engine.search(q["question"])

        fts_results = []
        discard_first = self.benchmark_config.get("discard_first_repeat", False)

        for concurrent_users in self.benchmark_config["concurrent_users"]:
            console.print(f"\n[yellow]▶ Eşzamanlı kullanıcı: {concurrent_users}[/yellow]")

            for repeat in range(self.benchmark_config["repeat_count"]):
                repeat_num = repeat + 1
                is_warmup_repeat = discard_first and repeat_num == 1

                if is_warmup_repeat:
                    console.print(f"[dim]  Tekrar {repeat_num}: Isınma turu (analize dahil edilmez)[/dim]")

                test_result = await self._run_concurrent_test(
                    engine=engine,
                    system_type="fts",
                    concurrent_users=concurrent_users,
                    repeat_num=repeat_num
                )
                test_result["is_warmup_repeat"] = is_warmup_repeat

                if not is_warmup_repeat:
                    fts_results.append(test_result)

                await asyncio.sleep(self.benchmark_config["cooldown_seconds"])

        await engine.disconnect()
        return fts_results

    async def run_rag_benchmark(self) -> List[Dict]:
        """Sistem B (RAG) benchmark testlerini çalıştırır."""
        console.print("\n[bold green]═══ SİSTEM B: RAG Pipeline Benchmark ═══[/bold green]\n")

        engine = RAGEngine()
        engine.initialize()  # sync — setup sırasında, concurrency yok

        docs_path = PROJECT_ROOT / "data" / "documents.json"
        with open(docs_path, "r", encoding="utf-8") as f:
            documents = json.load(f)
        engine.load_documents(documents)  # sync — setup sırasında

        # Isınma sorguları
        console.print("[dim]Isınma sorguları çalıştırılıyor...[/dim]")
        for i in range(self.benchmark_config["warmup_queries"]):
            q = self.test_queries[i % len(self.test_queries)]
            await engine.query(q["question"])

        rag_results = []
        discard_first = self.benchmark_config.get("discard_first_repeat", False)

        for concurrent_users in self.benchmark_config["concurrent_users"]:
            console.print(f"\n[yellow]▶ Eşzamanlı kullanıcı: {concurrent_users}[/yellow]")

            for repeat in range(self.benchmark_config["repeat_count"]):
                repeat_num = repeat + 1
                is_warmup_repeat = discard_first and repeat_num == 1

                if is_warmup_repeat:
                    console.print(f"[dim]  Tekrar {repeat_num}: Isınma turu (analize dahil edilmez)[/dim]")

                test_result = await self._run_concurrent_test(
                    engine=engine,
                    system_type="rag",
                    concurrent_users=concurrent_users,
                    repeat_num=repeat_num
                )
                test_result["is_warmup_repeat"] = is_warmup_repeat

                if not is_warmup_repeat:
                    rag_results.append(test_result)

                await asyncio.sleep(self.benchmark_config["cooldown_seconds"])

        return rag_results

    async def _run_concurrent_test(self, engine, system_type: str,
                                   concurrent_users: int, repeat_num: int) -> Dict:
        """Belirli sayıda eşzamanlı kullanıcı ile async test çalıştırır."""

        queries_per_user = self.benchmark_config["queries_per_user"]
        all_results: List[QueryResult] = []
        lock = asyncio.Lock()

        resource_samples = []
        stop_event = asyncio.Event()

        async def monitor_resources():
            while not stop_event.is_set():
                sample = self.monitor.snapshot()
                async with lock:
                    resource_samples.append(sample)
                await asyncio.sleep(0.1)

        async def execute_queries(user_id: int) -> List[QueryResult]:
            """Tek bir kullanıcının sorgularını çalıştırır."""
            user_results = []
            for i in range(queries_per_user):
                query_idx = (user_id * queries_per_user + i) % len(self.test_queries)
                query = self.test_queries[query_idx]

                try:
                    if system_type == "fts":
                        result = await engine.search(query["question"])
                    else:
                        result = await engine.query(query["question"])

                    result.expected_answer = query.get("expected_answer", "")
                    result.relevant_doc_ids_expected = query.get("relevant_doc_ids", [])
                    user_results.append(result)
                except Exception as e:
                    console.print(f"[red]Hata (Kullanıcı {user_id}, Sorgu {i}): {e}[/red]")

            return user_results

        # Kaynak izlemeyi başlat
        monitor_task = asyncio.create_task(monitor_resources())

        start_time = time.perf_counter()

        # Tüm kullanıcıları gerçek anlamda eşzamanlı çalıştır
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            console=console
        ) as progress:
            task = progress.add_task(
                f"Tekrar {repeat_num}/{self.benchmark_config['repeat_count']}",
                total=concurrent_users
            )

            user_coroutines = [execute_queries(uid) for uid in range(concurrent_users)]
            results_lists = await asyncio.gather(*user_coroutines)

            progress.advance(task, concurrent_users)

        total_time = (time.perf_counter() - start_time) * 1000

        # İzlemeyi durdur
        stop_event.set()
        await monitor_task

        for r_list in results_lists:
            all_results.extend(r_list)

        # Metrikleri hesapla
        response_times = [r.response_time_ms for r in all_results]

        if not response_times:
            return {}

        cpu_samples = [s["cpu_percent"] for s in resource_samples]
        ram_samples = [s["ram_usage_mb"] for s in resource_samples]
        vram_samples = [s["vram_usage_mb"] for s in resource_samples]

        ci_lower, ci_upper = confidence_interval_95(response_times)
        boot_ci_lower, boot_ci_upper = bootstrap_ci(response_times)

        test_result = {
            "test_name": f"{system_type}_{concurrent_users}users_r{repeat_num}",
            "system_type": system_type,
            "concurrent_users": concurrent_users,
            "repeat_num": repeat_num,
            "total_queries": len(all_results),
            "total_time_ms": total_time,
            "avg_response_time_ms": statistics.mean(response_times),
            "median_response_time_ms": statistics.median(response_times),
            "p95_response_time_ms": self._percentile(response_times, 95),
            "p99_response_time_ms": self._percentile(response_times, 99),
            "min_response_time_ms": min(response_times),
            "max_response_time_ms": max(response_times),
            "std_response_time_ms": statistics.stdev(response_times) if len(response_times) > 1 else 0,
            "ci_95_lower_ms": ci_lower,
            "ci_95_upper_ms": ci_upper,
            "bootstrap_ci_lower_ms": boot_ci_lower,
            "bootstrap_ci_upper_ms": boot_ci_upper,
            "throughput_qps": len(all_results) / (total_time / 1000) if total_time > 0 else 0,
            "avg_cpu_percent": statistics.mean(cpu_samples) if cpu_samples else 0,
            "max_cpu_percent": max(cpu_samples) if cpu_samples else 0,
            "avg_ram_mb": statistics.mean(ram_samples) if ram_samples else 0,
            "max_ram_mb": max(ram_samples) if ram_samples else 0,
            "avg_vram_mb": statistics.mean(vram_samples) if vram_samples else 0,
            "max_vram_mb": max(vram_samples) if vram_samples else 0,
            "timestamp": datetime.now().isoformat(),
            "query_results": [
                {
                    "query": r.query,
                    "response": r.response[:500],
                    "response_time_ms": r.response_time_ms,
                    "cpu_percent": r.cpu_percent,
                    "ram_usage_mb": r.ram_usage_mb,
                    "vram_usage_mb": r.vram_usage_mb,
                    "relevant_docs": r.relevant_docs,
                }
                for r in all_results
            ]
        }

        self._print_test_summary(test_result)
        return test_result

    def _percentile(self, data: List[float], p: int) -> float:
        """Yüzdelik dilim hesaplar."""
        if not data:
            return 0.0
        sorted_data = sorted(data)
        idx = int(len(sorted_data) * p / 100)
        idx = min(idx, len(sorted_data) - 1)
        return sorted_data[idx]

    def _print_test_summary(self, result: Dict):
        """Test sonuç özetini yazdırır."""
        table = Table(title=f"Test: {result['test_name']}")
        table.add_column("Metrik", style="cyan")
        table.add_column("Değer", style="green")

        table.add_row("Toplam Sorgu", str(result["total_queries"]))
        table.add_row("Ort. Yanıt Süresi", f"{result['avg_response_time_ms']:.2f} ms")
        table.add_row("P95 Yanıt Süresi", f"{result['p95_response_time_ms']:.2f} ms")
        table.add_row("P99 Yanıt Süresi", f"{result['p99_response_time_ms']:.2f} ms")
        table.add_row("Throughput", f"{result['throughput_qps']:.2f} sorgu/sn")
        table.add_row("Ort. CPU", f"{result['avg_cpu_percent']:.1f}%")
        table.add_row("Ort. RAM", f"{result['avg_ram_mb']:.1f} MB")
        table.add_row("Ort. VRAM", f"{result['avg_vram_mb']:.1f} MB")

        console.print(table)

    async def run_ablation_study(self) -> List[Dict]:
        """
        Ablasyon çalışması: chunk_size × top_k × search_type kombinasyonlarını test eder.
        config/settings.yaml içinde ablation.enabled: true olmalıdır.
        """
        ablation_config = self.config.get("ablation", {})
        if not ablation_config.get("enabled", False):
            console.print("[dim]Ablasyon çalışması devre dışı (settings.yaml: ablation.enabled: false)[/dim]")
            return []

        chunk_sizes = ablation_config.get("chunk_sizes", [512])
        top_k_values = ablation_config.get("top_k_values", [5])
        search_types = ablation_config.get("search_types", ["similarity"])

        rag_config = self.config.get("rag", {})
        ablation_results = []

        console.print("\n[bold magenta]═══ ABLASYON ÇALIŞMASI ═══[/bold magenta]")
        total_combos = len(chunk_sizes) * len(top_k_values) * len(search_types)
        console.print(f"Toplam kombinasyon: {total_combos}")

        docs_path = PROJECT_ROOT / "data" / "documents.json"
        with open(docs_path, "r", encoding="utf-8") as f:
            documents = json.load(f)

        for chunk_size in chunk_sizes:
            for top_k in top_k_values:
                for search_type in search_types:
                    console.print(
                        f"\n[cyan]chunk_size={chunk_size}, top_k={top_k}, search_type={search_type}[/cyan]"
                    )

                    # RAG engine'i bu kombinasyonla yeniden başlat
                    engine = RAGEngine()
                    engine.config["rag"]["chunk_size"] = chunk_size
                    engine.config["rag"]["top_k"] = top_k
                    engine.config["rag"]["search_type"] = search_type
                    engine.initialize()
                    engine.load_documents(documents)

                    # Isınma
                    for i in range(min(3, self.benchmark_config["warmup_queries"])):
                        q = self.test_queries[i % len(self.test_queries)]
                        await engine.query(q["question"])

                    # Sadece 1 eşzamanlı kullanıcı, 3 tekrar
                    combo_results = []
                    for repeat in range(3):
                        test_result = await self._run_concurrent_test(
                            engine=engine,
                            system_type="rag",
                            concurrent_users=1,
                            repeat_num=repeat + 1,
                        )
                        test_result["ablation_chunk_size"] = chunk_size
                        test_result["ablation_top_k"] = top_k
                        test_result["ablation_search_type"] = search_type
                        combo_results.append(test_result)
                        await asyncio.sleep(5)

                    ablation_results.extend(combo_results)

        console.print("\n[bold magenta]Ablasyon çalışması tamamlandı.[/bold magenta]")
        return ablation_results

    def save_results(self, results: List[Dict], filename: str):
        """Sonuçları JSON ve CSV olarak kaydeder."""
        results_dir = PROJECT_ROOT / "results"
        results_dir.mkdir(exist_ok=True)

        json_path = results_dir / f"{filename}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        summary_rows = []
        for r in results:
            row = {k: v for k, v in r.items() if k != "query_results"}
            summary_rows.append(row)

        df = pd.DataFrame(summary_rows)
        csv_path = results_dir / f"{filename}.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8")

        console.print(f"\n[bold]Sonuçlar kaydedildi:[/bold]")
        console.print(f"  JSON: {json_path}")
        console.print(f"  CSV:  {csv_path}")


async def main():
    parser = argparse.ArgumentParser(description="RAG vs FTS Benchmark")
    parser.add_argument(
        "--system",
        choices=["fts", "rag", "both"],
        default="both",
        help="Test edilecek sistem (fts, rag veya both)"
    )
    args = parser.parse_args()

    runner = BenchmarkRunner()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.system in ("fts", "both"):
        fts_results = await runner.run_fts_benchmark()
        runner.save_results(fts_results, f"fts_benchmark_{timestamp}")

    if args.system in ("rag", "both"):
        rag_results = await runner.run_rag_benchmark()
        runner.save_results(rag_results, f"rag_benchmark_{timestamp}")

    if args.system == "both":
        all_results = {
            "fts": fts_results,
            "rag": rag_results,
            "metadata": {
                "timestamp": timestamp,
                "config": runner.config
            }
        }
        runner.save_results([all_results], f"combined_benchmark_{timestamp}")

    console.print("\n[bold green]Benchmark tamamlandı![/bold green]")


if __name__ == "__main__":
    asyncio.run(main())
