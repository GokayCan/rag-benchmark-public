"""
Maliyet Analizi Modülü

FTS ve RAG sistemleri için sorgu başına maliyet hesaplar.
Donanım amortismanı, elektrik maliyeti ve lisans ücretlerini dikkate alır.

Akademik katkı: Performans kıyaslamasına ek olarak ekonomik analiz sağlar.
Şirketlerin sistem seçiminde maliyet-fayda değerlendirmesi yapmasına yardımcı olur.
"""

from typing import Dict, List, Optional


# ==========================================
# VARSAYILAN DONANIM PROFİLLERİ
# ==========================================

DEFAULT_HARDWARE = {
    # FTS Sunucu Profili (ortalama kurumsal PostgreSQL sunucusu)
    "fts_server": {
        "name": "PostgreSQL Sunucusu (4 vCPU, 16GB RAM)",
        "purchase_cost_usd": 3000,          # Satın alma fiyatı ($)
        "amortization_years": 5,            # Amortisman süresi (yıl)
        "power_consumption_watts": 150,     # Güç tüketimi (W)
        "utilization_factor": 0.7,          # Ortalama kullanım oranı
    },
    # RAG Sunucu Profili (GPU'lu LLM sunucusu)
    "rag_server": {
        "name": "GPU Sunucusu (8 vCPU, 32GB RAM, RTX 3090)",
        "purchase_cost_usd": 5500,          # CPU sunucu + GPU (~$2500)
        "amortization_years": 3,            # GPU'lar daha hızlı eskir
        "power_consumption_watts": 450,     # GPU (~350W) + sistem (~100W)
        "utilization_factor": 0.6,
    },
}

DEFAULT_ELECTRICITY = {
    "turkey_kwh_usd": 0.065,               # Türkiye elektrik fiyatı ($/kWh, 2024 endüstriyel)
    "pue_factor": 1.4,                      # PUE (güç kullanım etkinliği) — veri merkezi soğutma
}

# Ortalama çalışma parametreleri
HOURS_PER_YEAR = 8760
HOURS_PER_DAY = 24
WORKING_DAYS_PER_YEAR = 250


class CostCalculator:
    """
    Sorgu başına maliyet hesaplama.

    Hesaplama modeli:
        Toplam_Yıllık_Maliyet = Amortisman + Elektrik + Bakım + İşletim
        Sorgu_Başına_Maliyet = Toplam_Yıllık_Maliyet / Yıllık_Sorgu_Sayısı
    """

    def __init__(
        self,
        hardware_profile: Optional[Dict] = None,
        electricity_config: Optional[Dict] = None,
        currency: str = "USD",
    ):
        self.hw = hardware_profile or DEFAULT_HARDWARE
        self.elec = electricity_config or DEFAULT_ELECTRICITY
        self.currency = currency

    def calculate_fts_cost(
        self,
        queries_per_second: float,
        operational_hours_per_day: float = 16.0,
        maintenance_factor: float = 0.15,
    ) -> Dict:
        """
        FTS (PostgreSQL) sistemi için sorgu başına maliyet hesaplar.

        Args:
            queries_per_second: Ortalama sorgu/saniye kapasitesi
            operational_hours_per_day: Günlük aktif çalışma saati
            maintenance_factor: Satın alma maliyetinin bakım oranı (yıllık)

        Returns:
            Detaylı maliyet analizi dict'i
        """
        server = self.hw["fts_server"]
        elec_price = self.elec["turkey_kwh_usd"] * self.elec["pue_factor"]

        # Yıllık amortisman maliyeti
        annual_amortization = (
            server["purchase_cost_usd"] / server["amortization_years"]
        )

        # Yıllık elektrik maliyeti
        annual_electricity = (
            server["power_consumption_watts"]
            / 1000  # W → kW
            * server["utilization_factor"]
            * HOURS_PER_YEAR
            * elec_price
        )

        # Yıllık bakım maliyeti
        annual_maintenance = server["purchase_cost_usd"] * maintenance_factor

        total_annual_cost = annual_amortization + annual_electricity + annual_maintenance

        # Yıllık toplam sorgu sayısı
        queries_per_year = (
            queries_per_second * 3600 * operational_hours_per_day * WORKING_DAYS_PER_YEAR
        )

        cost_per_query = total_annual_cost / max(queries_per_year, 1)
        cost_per_1000_queries = cost_per_query * 1000

        return {
            "system": "FTS (PostgreSQL)",
            "hardware": server["name"],
            "annual_costs_usd": {
                "amortization": round(annual_amortization, 2),
                "electricity": round(annual_electricity, 2),
                "maintenance": round(annual_maintenance, 2),
                "total": round(total_annual_cost, 2),
            },
            "queries_per_year": round(queries_per_year),
            "cost_per_query_usd": round(cost_per_query, 6),
            "cost_per_1000_queries_usd": round(cost_per_1000_queries, 4),
            "cost_per_1000_queries_try": round(
                cost_per_1000_queries * self._usd_to_try(), 2
            ),
            "queries_per_second": queries_per_second,
        }

    def calculate_rag_cost(
        self,
        queries_per_second: float,
        operational_hours_per_day: float = 16.0,
        maintenance_factor: float = 0.20,
        model_license_annual_usd: float = 0.0,  # Ollama local = 0
    ) -> Dict:
        """
        RAG (LLM) sistemi için sorgu başına maliyet hesaplar.

        Args:
            queries_per_second: Ortalama sorgu/saniye kapasitesi
            operational_hours_per_day: Günlük aktif çalışma saati
            maintenance_factor: Bakım oranı (GPU'lar için daha yüksek)
            model_license_annual_usd: LLM lisans maliyeti (local Ollama için 0)
        """
        server = self.hw["rag_server"]
        elec_price = self.elec["turkey_kwh_usd"] * self.elec["pue_factor"]

        annual_amortization = (
            server["purchase_cost_usd"] / server["amortization_years"]
        )

        annual_electricity = (
            server["power_consumption_watts"]
            / 1000
            * server["utilization_factor"]
            * HOURS_PER_YEAR
            * elec_price
        )

        annual_maintenance = server["purchase_cost_usd"] * maintenance_factor

        total_annual_cost = (
            annual_amortization + annual_electricity
            + annual_maintenance + model_license_annual_usd
        )

        queries_per_year = (
            queries_per_second * 3600 * operational_hours_per_day * WORKING_DAYS_PER_YEAR
        )

        cost_per_query = total_annual_cost / max(queries_per_year, 1)
        cost_per_1000_queries = cost_per_query * 1000

        return {
            "system": "RAG (Yerel LLM - Ollama)",
            "hardware": server["name"],
            "model_license_annual_usd": model_license_annual_usd,
            "annual_costs_usd": {
                "amortization": round(annual_amortization, 2),
                "electricity": round(annual_electricity, 2),
                "maintenance": round(annual_maintenance, 2),
                "model_license": round(model_license_annual_usd, 2),
                "total": round(total_annual_cost, 2),
            },
            "queries_per_year": round(queries_per_year),
            "cost_per_query_usd": round(cost_per_query, 6),
            "cost_per_1000_queries_usd": round(cost_per_1000_queries, 4),
            "cost_per_1000_queries_try": round(
                cost_per_1000_queries * self._usd_to_try(), 2
            ),
            "queries_per_second": queries_per_second,
        }

    def compare_systems(
        self,
        fts_qps: float,
        rag_qps: float,
        fts_quality_score: float = 0.0,
        rag_quality_score: float = 0.0,
    ) -> Dict:
        """
        İki sistemi maliyet ve kalite açısından karşılaştırır.
        Maliyet etkinliği skoru = kalite / maliyet olarak hesaplanır.
        """
        fts_cost = self.calculate_fts_cost(fts_qps)
        rag_cost = self.calculate_rag_cost(rag_qps)

        fts_cpm = fts_cost["cost_per_1000_queries_usd"]
        rag_cpm = rag_cost["cost_per_1000_queries_usd"]
        cost_ratio = rag_cpm / max(fts_cpm, 1e-9)

        # Maliyet etkinliği: kalite / (maliyet / 1000 sorgu)
        fts_efficiency = fts_quality_score / max(fts_cpm, 1e-9) if fts_quality_score > 0 else None
        rag_efficiency = rag_quality_score / max(rag_cpm, 1e-9) if rag_quality_score > 0 else None

        cheaper = "FTS" if fts_cpm < rag_cpm else "RAG"

        return {
            "fts": fts_cost,
            "rag": rag_cost,
            "comparison": {
                "cheaper_system": cheaper,
                "cost_ratio_rag_to_fts": round(cost_ratio, 2),
                "fts_cost_per_1000_usd": fts_cpm,
                "rag_cost_per_1000_usd": rag_cpm,
                "fts_annual_total_usd": fts_cost["annual_costs_usd"]["total"],
                "rag_annual_total_usd": rag_cost["annual_costs_usd"]["total"],
                "annual_cost_difference_usd": round(
                    rag_cost["annual_costs_usd"]["total"]
                    - fts_cost["annual_costs_usd"]["total"], 2
                ),
                "fts_cost_effectiveness": round(fts_efficiency, 4) if fts_efficiency else None,
                "rag_cost_effectiveness": round(rag_efficiency, 4) if rag_efficiency else None,
                "interpretation": self._interpret_comparison(cost_ratio, fts_quality_score, rag_quality_score),
            }
        }

    def calculate_from_benchmark_results(
        self,
        fts_results: List[Dict],
        rag_results: List[Dict],
        fts_quality: float = 0.0,
        rag_quality: float = 0.0,
    ) -> Dict:
        """
        Gerçek benchmark sonuçlarından maliyet analizi yapar.
        Throughput verilerini kullanarak ortalama QPS hesaplar.
        """
        fts_qps = self._avg_throughput(fts_results)
        rag_qps = self._avg_throughput(rag_results)

        result = self.compare_systems(fts_qps, rag_qps, fts_quality, rag_quality)
        result["source"] = "benchmark_results"
        result["fts_avg_qps"] = round(fts_qps, 3)
        result["rag_avg_qps"] = round(rag_qps, 3)

        return result

    def _avg_throughput(self, results: List[Dict]) -> float:
        """Benchmark sonuçlarından ortalama throughput (QPS) hesaplar."""
        values = [r.get("throughput_qps", 0) for r in results if r.get("throughput_qps", 0) > 0]
        return float(sum(values) / len(values)) if values else 1.0

    def _usd_to_try(self) -> float:
        """USD → TRY dönüşüm kuru (yaklaşık 2024 yılı ortası)."""
        return 32.5

    def _interpret_comparison(
        self, cost_ratio: float, fts_q: float, rag_q: float
    ) -> str:
        """Sonuçların yorumlanması (Türkçe)."""
        if cost_ratio > 3:
            cost_comment = f"RAG sistemi FTS'e göre {cost_ratio:.1f}x daha pahalıdır."
        elif cost_ratio > 1.5:
            cost_comment = f"RAG sistemi FTS'e göre %{(cost_ratio-1)*100:.0f} daha pahalıdır."
        elif cost_ratio < 0.8:
            cost_comment = "RAG sistemi FTS'e göre daha ekonomiktir."
        else:
            cost_comment = "İki sistem benzer maliyete sahiptir."

        if fts_q > 0 and rag_q > 0:
            q_ratio = rag_q / fts_q
            if q_ratio > 1.2:
                quality_comment = f"Ancak RAG kalite skoru FTS'e göre %{(q_ratio-1)*100:.0f} daha yüksektir."
            elif q_ratio < 0.8:
                quality_comment = f"Ayrıca FTS kalite skoru RAG'e göre %{(1-q_ratio)*100:.0f} daha yüksektir."
            else:
                quality_comment = "Kalite skorları iki sistemde benzerdir."
            return f"{cost_comment} {quality_comment}"

        return cost_comment


def run_cost_analysis(
    fts_results: List[Dict],
    rag_results: List[Dict],
    fts_quality: float = 0.0,
    rag_quality: float = 0.0,
) -> Dict:
    """
    Benchmark sonuçları için tam maliyet analizi çalıştırır.
    run_benchmark.py tarafından çağrılır.
    """
    calc = CostCalculator()
    return calc.calculate_from_benchmark_results(
        fts_results, rag_results, fts_quality, rag_quality
    )


if __name__ == "__main__":
    # Örnek kullanım — farklı QPS senaryoları için maliyet hesabı
    calc = CostCalculator()

    print("=" * 60)
    print("MALİYET ANALİZİ — FTS vs RAG (Yerel Ollama)")
    print("=" * 60)

    for scenario_name, fts_qps, rag_qps in [
        ("Düşük Yük (1 kullanıcı)", 10.0, 0.5),
        ("Orta Yük (10 kullanıcı)", 50.0, 2.0),
        ("Yüksek Yük (50 kullanıcı)", 100.0, 4.0),
    ]:
        result = calc.compare_systems(fts_qps, rag_qps)
        comp = result["comparison"]
        print(f"\n{scenario_name}:")
        print(f"  FTS: ${comp['fts_cost_per_1000_usd']:.4f} / 1000 sorgu")
        print(f"  RAG: ${comp['rag_cost_per_1000_usd']:.4f} / 1000 sorgu")
        print(f"  Ucuz sistem: {comp['cheaper_system']} ({comp['cost_ratio_rag_to_fts']:.1f}x fark)")
        print(f"  Yorum: {comp['interpretation']}")
