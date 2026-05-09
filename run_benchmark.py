"""
Ana Benchmark Çalıştırıcı (Async)

Tüm süreçleri sırasıyla çalıştırır:
1. Veri setini oluştur
2. Sistem A (FTS) testlerini çalıştır
3. Sistem B (RAG) testlerini çalıştır
4. Yanıt kalitesini değerlendir
4b. İstatistiksel testleri çalıştır (t-test, Mann-Whitney U, Cohen's d)
5. Grafikleri ve tabloları üret
6. Maliyet analizini çalıştır
7. Ablasyon çalışması (opsiyonel)

Kullanım:
    python run_benchmark.py              # Tüm testleri çalıştır
    python run_benchmark.py --step 1     # Sadece veri seti oluştur
    python run_benchmark.py --step 2     # Sadece FTS testi
    python run_benchmark.py --step 3     # Sadece RAG testi
    python run_benchmark.py --step 4     # Sadece değerlendirme
    python run_benchmark.py --step 4b    # Sadece istatistiksel testler
    python run_benchmark.py --step 5     # Sadece grafikler
    python run_benchmark.py --step 6     # Sadece maliyet analizi
    python run_benchmark.py --step 7     # Sadece ablasyon çalışması
    python run_benchmark.py --no-bertscore   # BERTScore olmadan çalıştır
    python run_benchmark.py --no-llm-judge   # LLM judge olmadan çalıştır
"""

import os
# ChromaDB telemetri devre disi
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()
PROJECT_ROOT = Path(__file__).parent


def step1_generate_data():
    """Adım 1: Veri setini oluştur."""
    console.print(Panel("[bold]ADIM 1: Veri Seti Oluşturuluyor[/bold]", style="blue"))
    from src.generate_dataset import save_dataset
    docs, queries = save_dataset()
    console.print(f"[green]✓ {len(docs)} doküman, {len(queries)} sorgu oluşturuldu.[/green]\n")
    return docs, queries


async def step2_run_fts(timestamp: str):
    """Adım 2: FTS benchmark çalıştır."""
    console.print(Panel("[bold]ADIM 2: Full-Text Search Benchmark[/bold]", style="blue"))
    from src.benchmark.runner import BenchmarkRunner

    runner = BenchmarkRunner()
    fts_results = await runner.run_fts_benchmark()
    runner.save_results(fts_results, f"fts_benchmark_{timestamp}")
    console.print(f"[green]✓ FTS benchmark tamamlandı. ({len(fts_results)} test)[/green]\n")
    return fts_results


async def step3_run_rag(timestamp: str):
    """Adım 3: RAG benchmark çalıştır."""
    console.print(Panel("[bold]ADIM 3: RAG Pipeline Benchmark[/bold]", style="green"))
    from src.benchmark.runner import BenchmarkRunner

    runner = BenchmarkRunner()
    rag_results = await runner.run_rag_benchmark()
    runner.save_results(rag_results, f"rag_benchmark_{timestamp}")
    console.print(f"[green]✓ RAG benchmark tamamlandı. ({len(rag_results)} test)[/green]\n")
    return rag_results


def step4_evaluate(fts_results, rag_results, timestamp: str,
                    use_bertscore: bool = True, use_llm_judge: bool = True):
    """Adım 4: Yanıt kalitesini değerlendir (BERTScore + LLM-as-Judge dahil)."""
    console.print(Panel("[bold]ADIM 4: Kalite Değerlendirmesi[/bold]", style="yellow"))
    from src.benchmark.evaluator import ResponseEvaluator

    queries_path = PROJECT_ROOT / "data" / "test_queries.json"
    with open(queries_path, "r", encoding="utf-8") as f:
        test_queries = json.load(f)

    evaluator = ResponseEvaluator(
        use_bertscore=use_bertscore,
        use_llm_judge=use_llm_judge,
    )

    console.print(f"[dim]BERTScore: {'Aktif' if use_bertscore else 'Devre dışı'} | "
                  f"LLM Judge: {'Aktif' if use_llm_judge else 'Devre dışı'}[/dim]")

    for result in fts_results:
        if "query_results" in result:
            scores = evaluator.evaluate_batch(result["query_results"], test_queries)
            result["quality_metrics"] = scores
            console.print(
                f"  FTS [{result.get('test_name', '')}] "
                f"Kalite: {scores.get('avg_quality_score', 0):.4f} | "
                f"ROUGE-L: {scores.get('avg_rougeL_f', 0):.4f} | "
                f"BERTScore: {scores.get('avg_bert_score_f1', 0):.4f}"
            )

    for result in rag_results:
        if "query_results" in result:
            scores = evaluator.evaluate_batch(result["query_results"], test_queries)
            result["quality_metrics"] = scores
            console.print(
                f"  RAG [{result.get('test_name', '')}] "
                f"Kalite: {scores.get('avg_quality_score', 0):.4f} | "
                f"ROUGE-L: {scores.get('avg_rougeL_f', 0):.4f} | "
                f"Guvenilirlik: {scores.get('avg_faithfulness_score', 0):.4f}"
            )

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / f"fts_evaluated_{timestamp}.json", "w", encoding="utf-8") as f:
        json.dump(fts_results, f, ensure_ascii=False, indent=2)
    with open(results_dir / f"rag_evaluated_{timestamp}.json", "w", encoding="utf-8") as f:
        json.dump(rag_results, f, ensure_ascii=False, indent=2)

    console.print(f"[green]✓ Kalite değerlendirmesi tamamlandı.[/green]\n")
    return fts_results, rag_results


def step4b_statistical_tests(fts_results, rag_results, timestamp: str) -> dict:
    """Adım 4b: İstatistiksel testleri çalıştır."""
    console.print(Panel("[bold]ADIM 4b: İstatistiksel Analiz[/bold]", style="cyan"))
    from src.analysis.stats import run_full_statistical_analysis

    # Metrik listelerini oluştur
    def collect(results, key):
        vals = []
        for r in results:
            v = r.get(key, 0)
            if v > 0:
                vals.append(v)
        return vals

    def collect_quality(results, metric_key):
        vals = []
        for r in results:
            qm = r.get("quality_metrics", {})
            v = qm.get(metric_key, 0)
            if v > 0:
                vals.append(v)
        return vals

    stat_input = {
        "system_a": {
            "response_times": collect(fts_results, "avg_response_time_ms"),
            "throughput": collect(fts_results, "throughput_qps"),
            "quality_scores": collect_quality(fts_results, "avg_quality_score"),
            "rouge_l_scores": collect_quality(fts_results, "avg_rougeL_f"),
            "bert_scores": collect_quality(fts_results, "avg_bert_score_f1"),
            "faithfulness_scores": collect_quality(fts_results, "avg_faithfulness_score"),
        },
        "system_b": {
            "response_times": collect(rag_results, "avg_response_time_ms"),
            "throughput": collect(rag_results, "throughput_qps"),
            "quality_scores": collect_quality(rag_results, "avg_quality_score"),
            "rouge_l_scores": collect_quality(rag_results, "avg_rougeL_f"),
            "bert_scores": collect_quality(rag_results, "avg_bert_score_f1"),
            "faithfulness_scores": collect_quality(rag_results, "avg_faithfulness_score"),
        },
    }

    stat_results = run_full_statistical_analysis(stat_input)

    # Sonuçları kaydet
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    stat_path = results_dir / f"statistical_analysis_{timestamp}.json"
    with open(stat_path, "w", encoding="utf-8") as f:
        json.dump(stat_results, f, ensure_ascii=False, indent=2)

    # Tablo olarak göster
    table = Table(title="İstatistiksel Analiz Özeti")
    table.add_column("Metrik", style="cyan")
    table.add_column("FTS Ort.", style="blue")
    table.add_column("RAG Ort.", style="green")
    table.add_column("p-değeri", style="yellow")
    table.add_column("Anlamlılık", style="red")
    table.add_column("Cohen's d", style="magenta")

    for key, result in stat_results.items():
        a = result.get("system_a", {})
        b = result.get("system_b", {})
        test = result.get("statistical_test", {})
        effect = result.get("effect_size", {})
        table.add_row(
            result.get("metric", key),
            f"{a.get('mean', 0):.4f}",
            f"{b.get('mean', 0):.4f}",
            f"{test.get('p_value', 1.0):.4f}",
            test.get("significance_level", "ns"),
            f"{effect.get('abs_d', 0):.3f} ({effect.get('magnitude', '?')})",
        )

    console.print(table)
    console.print(f"[green]✓ İstatistiksel analiz kaydedildi: {stat_path}[/green]\n")
    return stat_results


def step5_visualize(fts_results, rag_results, stat_results: dict = None,
                     ablation_results: list = None):
    """Adım 5: Grafikleri üret."""
    console.print(Panel("[bold]ADIM 5: Görselleştirme[/bold]", style="magenta"))
    from src.analysis.visualizer import BenchmarkVisualizer

    viz = BenchmarkVisualizer(fts_results, rag_results)
    viz.generate_all()

    if stat_results:
        viz.plot_statistical_significance(stat_results)

    if ablation_results:
        viz.plot_ablation_heatmap(ablation_results)

    console.print(f"[green]✓ Tüm grafikler oluşturuldu.[/green]\n")


def step6_cost_analysis(fts_results, rag_results, timestamp: str) -> dict:
    """Adım 6: Maliyet analizi çalıştır."""
    console.print(Panel("[bold]ADIM 6: Maliyet Analizi[/bold]", style="yellow"))
    from src.analysis.cost_calculator import run_cost_analysis

    # Kalite skorlarını topla (ortalama)
    def avg_quality(results):
        scores = [r.get("quality_metrics", {}).get("avg_quality_score", 0) for r in results]
        valid = [s for s in scores if s > 0]
        return sum(valid) / len(valid) if valid else 0.0

    fts_q = avg_quality(fts_results)
    rag_q = avg_quality(rag_results)

    cost_result = run_cost_analysis(fts_results, rag_results, fts_q, rag_q)

    # Sonuçları kaydet
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    cost_path = results_dir / f"cost_analysis_{timestamp}.json"
    with open(cost_path, "w", encoding="utf-8") as f:
        json.dump(cost_result, f, ensure_ascii=False, indent=2)

    # Özet göster
    comp = cost_result.get("comparison", {})
    table = Table(title="Maliyet Analizi Özeti")
    table.add_column("Sistem", style="cyan")
    table.add_column("Yıllık Maliyet ($)", style="yellow")
    table.add_column("1000 Sorgu ($)", style="yellow")
    table.add_column("1000 Sorgu (₺)", style="green")

    fts_c = cost_result.get("fts", {})
    rag_c = cost_result.get("rag", {})
    table.add_row(
        "FTS (PostgreSQL)",
        f"${fts_c.get('annual_costs_usd', {}).get('total', 0):,.2f}",
        f"${fts_c.get('cost_per_1000_queries_usd', 0):.4f}",
        f"₺{fts_c.get('cost_per_1000_queries_try', 0):.2f}",
    )
    table.add_row(
        "RAG (Yerel Ollama)",
        f"${rag_c.get('annual_costs_usd', {}).get('total', 0):,.2f}",
        f"${rag_c.get('cost_per_1000_queries_usd', 0):.4f}",
        f"₺{rag_c.get('cost_per_1000_queries_try', 0):.2f}",
    )

    console.print(table)
    console.print(f"  Ucuz sistem: [bold]{comp.get('cheaper_system', '?')}[/bold] "
                  f"(RAG/FTS oran: {comp.get('cost_ratio_rag_to_fts', 0):.1f}x)")
    console.print(f"  Yorum: {comp.get('interpretation', '')}")
    console.print(f"[green]✓ Maliyet analizi kaydedildi: {cost_path}[/green]\n")
    return cost_result


async def step7_ablation(timestamp: str) -> list:
    """Adım 7: Ablasyon çalışması."""
    console.print(Panel("[bold]ADIM 7: Ablasyon Çalışması[/bold]", style="magenta"))
    from src.benchmark.runner import BenchmarkRunner

    runner = BenchmarkRunner()
    ablation_results = await runner.run_ablation_study()

    if ablation_results:
        results_dir = PROJECT_ROOT / "results"
        results_dir.mkdir(exist_ok=True)
        ablation_path = results_dir / f"ablation_{timestamp}.json"
        with open(ablation_path, "w", encoding="utf-8") as f:
            json.dump(ablation_results, f, ensure_ascii=False, indent=2)
        console.print(f"[green]✓ Ablasyon sonuçları kaydedildi: {ablation_path}[/green]\n")

    return ablation_results


async def main():
    parser = argparse.ArgumentParser(description="RAG vs FTS Benchmark")
    parser.add_argument(
        "--step",
        choices=["1", "2", "3", "4", "4b", "5", "6", "7"],
        help="Sadece belirli bir adımı çalıştır"
    )
    parser.add_argument("--no-bertscore", action="store_true",
                        help="BERTScore hesaplamayı devre dışı bırak (hızlı çalıştırma)")
    parser.add_argument("--no-llm-judge", action="store_true",
                        help="LLM-as-Judge değerlendirmesini devre dışı bırak")
    args = parser.parse_args()

    use_bertscore = not args.no_bertscore
    use_llm_judge = not args.no_llm_judge
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    console.print(Panel(
        "[bold white]RAG vs FTS Benchmark Sistemi[/bold white]\n"
        "Kurumsal Bilgi Sistemlerinde Yerel LLM Tabanlı RAG Mimarisi\n"
        "ile Geleneksel Arama Yöntemlerinin Karşılaştırılması\n\n"
        f"[dim]BERTScore: {'Aktif' if use_bertscore else 'Devre dışı'} | "
        f"LLM Judge: {'Aktif' if use_llm_judge else 'Devre dışı'}[/dim]",
        style="bold cyan", width=65
    ))

    fts_results = []
    rag_results = []
    stat_results = {}
    cost_result = {}
    ablation_results = []

    run_all = args.step is None

    if run_all or args.step == "1":
        step1_generate_data()

    if run_all or args.step == "2":
        fts_results = await step2_run_fts(timestamp)

    if run_all or args.step == "3":
        rag_results = await step3_run_rag(timestamp)

    if run_all or args.step == "4":
        if fts_results and rag_results:
            fts_results, rag_results = step4_evaluate(
                fts_results, rag_results, timestamp, use_bertscore, use_llm_judge
            )
        else:
            console.print("[yellow]Adım 4 için FTS ve RAG sonuçları gerekli.[/yellow]")

    if run_all or args.step == "4b":
        if fts_results and rag_results:
            stat_results = step4b_statistical_tests(fts_results, rag_results, timestamp)
        else:
            console.print("[yellow]Adım 4b için FTS ve RAG sonuçları gerekli.[/yellow]")

    if run_all or args.step == "5":
        if fts_results or rag_results:
            step5_visualize(fts_results, rag_results, stat_results, ablation_results)
        else:
            console.print("[yellow]Görselleştirme için sonuç verisi gerekli.[/yellow]")

    if run_all or args.step == "6":
        if fts_results and rag_results:
            cost_result = step6_cost_analysis(fts_results, rag_results, timestamp)
        else:
            console.print("[yellow]Adım 6 için FTS ve RAG sonuçları gerekli.[/yellow]")

    if args.step == "7":
        ablation_results = await step7_ablation(timestamp)
        step5_visualize([], [], {}, ablation_results)

    console.print(Panel(
        "[bold green]BENCHMARK TAMAMLANDI![/bold green]\n\n"
        f"Sonuclar: {PROJECT_ROOT / 'results'}\n"
        f"Grafikler: {PROJECT_ROOT / 'results' / 'figures'}",
        style="green"
    ))


if __name__ == "__main__":
    asyncio.run(main())
