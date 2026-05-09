"""
Benchmark Sonuç Görselleştirici

Akademik düzeyde grafikler ve tablolar üretir.
Dönem projesi raporunda kullanılmak üzere Türkçe etiketli çıktılar oluşturur.

Üretilen Grafikler:
1. Yanıt süresi karşılaştırması (bar + CI bantları)
2. Eşzamanlılık vs yanıt süresi (line + CI bantları)
3. Kaynak kullanımı karşılaştırması (grouped bar)
4. Throughput karşılaştırması
5. Yanıt süresi dağılımı (violin plot)
6. Kalite metrikleri karşılaştırması (bar)
7. Radar grafiği (kalite metrikleri çok boyutlu)
8. İstatistiksel anlamlılık gösterimli karşılaştırma
9. Ablasyon ısı haritası (chunk_size × top_k)
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # GUI olmadan çalış
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

PROJECT_ROOT = Path(__file__).parent.parent.parent

# Türkçe karakter desteği için font ayarı
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['figure.figsize'] = (10, 6)

# Renk paleti
FTS_COLOR = '#2196F3'   # Mavi
RAG_COLOR = '#4CAF50'   # Yeşil
ACCENT_COLOR = '#FF9800' # Turuncu
FTS_LIGHT = '#BBDEFB'
RAG_LIGHT = '#C8E6C9'


class BenchmarkVisualizer:
    """Benchmark sonuçlarını görselleştirir."""

    def __init__(self, fts_results: List[Dict], rag_results: List[Dict]):
        self.fts_results = fts_results
        self.rag_results = rag_results
        self.figures_dir = PROJECT_ROOT / "results" / "figures"
        self.figures_dir.mkdir(parents=True, exist_ok=True)

    def generate_all(self):
        """Tüm grafikleri üretir."""
        print("Grafikler oluşturuluyor...")

        self.plot_response_time_comparison()
        self.plot_concurrent_users_vs_response_time()
        self.plot_resource_usage_comparison()
        self.plot_throughput_comparison()
        self.plot_response_time_distribution_violin()
        self.plot_quality_comparison()
        self.plot_quality_radar()
        self.generate_summary_table()

        print(f"Tüm grafikler kaydedildi: {self.figures_dir}")

    def plot_response_time_comparison(self, stat_results: Optional[Dict] = None):
        """Şekil 4.1: Ortalama Yanıt Süresi Karşılaştırması (CI bantları ile)"""
        fig, ax = plt.subplots(figsize=(12, 6))

        fts_data = self._group_by_users(self.fts_results)
        rag_data = self._group_by_users(self.rag_results)

        users = sorted(set(list(fts_data.keys()) + list(rag_data.keys())))
        x = np.arange(len(users))
        width = 0.35

        fts_means = [fts_data.get(u, {}).get("avg_response_time_ms", 0) for u in users]
        rag_means = [rag_data.get(u, {}).get("avg_response_time_ms", 0) for u in users]

        # CI bantları
        fts_ci_lo = [fts_data.get(u, {}).get("ci_95_lower_ms", m) for u, m in zip(users, fts_means)]
        fts_ci_hi = [fts_data.get(u, {}).get("ci_95_upper_ms", m) for u, m in zip(users, fts_means)]
        rag_ci_lo = [rag_data.get(u, {}).get("ci_95_lower_ms", m) for u, m in zip(users, rag_means)]
        rag_ci_hi = [rag_data.get(u, {}).get("ci_95_upper_ms", m) for u, m in zip(users, rag_means)]

        fts_yerr = [
            [m - lo for m, lo in zip(fts_means, fts_ci_lo)],
            [hi - m for m, hi in zip(fts_means, fts_ci_hi)],
        ]
        rag_yerr = [
            [m - lo for m, lo in zip(rag_means, rag_ci_lo)],
            [hi - m for m, hi in zip(rag_means, rag_ci_hi)],
        ]

        bars1 = ax.bar(x - width/2, fts_means, width, yerr=fts_yerr,
                       label='FTS (Geleneksel)', color=FTS_COLOR, capsize=5, alpha=0.85,
                       error_kw={"elinewidth": 1.5, "ecolor": "navy"})
        bars2 = ax.bar(x + width/2, rag_means, width, yerr=rag_yerr,
                       label='RAG (LLM Tabanli)', color=RAG_COLOR, capsize=5, alpha=0.85,
                       error_kw={"elinewidth": 1.5, "ecolor": "darkgreen"})

        ax.set_xlabel('Eszamanli Kullanici Sayisi', fontsize=12)
        ax.set_ylabel('Ortalama Yanit Suresi (ms)', fontsize=12)
        ax.set_title('Ortalama Yanit Suresi Karsilastirmasi\n(%95 Guven Araligi ile)',
                     fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(users)
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)

        for bar, val in zip(bars1, fts_means):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                       f'{val:.0f}', ha='center', va='bottom', fontsize=9)
        for bar, val in zip(bars2, rag_means):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                       f'{val:.0f}', ha='center', va='bottom', fontsize=9)

        # İstatistiksel anlamlılık işaretleri
        if stat_results:
            self._add_significance_markers(ax, x, users, fts_means, rag_means, stat_results, width)

        plt.tight_layout()
        plt.savefig(self.figures_dir / "sekil_4_1_yanit_suresi_karsilastirma.png",
                    bbox_inches='tight')
        plt.close()
        print("  ✓ Sekil 4.1: Yanit suresi karsilastirmasi (CI bantlari ile)")

    def plot_concurrent_users_vs_response_time(self):
        """Şekil 4.2: Eşzamanlılık Seviyesi vs Yanıt Süresi (CI bantları ile)"""
        fig, ax = plt.subplots(figsize=(10, 6))

        fts_data = self._group_by_users(self.fts_results)
        rag_data = self._group_by_users(self.rag_results)

        users = sorted(set(list(fts_data.keys()) + list(rag_data.keys())))

        fts_avg = [fts_data.get(u, {}).get("avg_response_time_ms", 0) for u in users]
        fts_p95 = [fts_data.get(u, {}).get("p95_response_time_ms", 0) for u in users]
        rag_avg = [rag_data.get(u, {}).get("avg_response_time_ms", 0) for u in users]
        rag_p95 = [rag_data.get(u, {}).get("p95_response_time_ms", 0) for u in users]

        # CI bantları
        fts_ci_lo = [fts_data.get(u, {}).get("ci_95_lower_ms", a) for u, a in zip(users, fts_avg)]
        fts_ci_hi = [fts_data.get(u, {}).get("ci_95_upper_ms", a) for u, a in zip(users, fts_avg)]
        rag_ci_lo = [rag_data.get(u, {}).get("ci_95_lower_ms", a) for u, a in zip(users, rag_avg)]
        rag_ci_hi = [rag_data.get(u, {}).get("ci_95_upper_ms", a) for u, a in zip(users, rag_avg)]

        ax.plot(users, fts_avg, 'o-', color=FTS_COLOR, label='FTS - Ortalama',
                linewidth=2, markersize=8)
        ax.fill_between(users, fts_ci_lo, fts_ci_hi, color=FTS_COLOR, alpha=0.15,
                         label='FTS - %95 GA')
        ax.plot(users, fts_p95, 's--', color=FTS_COLOR, label='FTS - P95',
                linewidth=1.5, markersize=6, alpha=0.7)

        ax.plot(users, rag_avg, 'o-', color=RAG_COLOR, label='RAG - Ortalama',
                linewidth=2, markersize=8)
        ax.fill_between(users, rag_ci_lo, rag_ci_hi, color=RAG_COLOR, alpha=0.15,
                         label='RAG - %95 GA')
        ax.plot(users, rag_p95, 's--', color=RAG_COLOR, label='RAG - P95',
                linewidth=1.5, markersize=6, alpha=0.7)

        ax.set_xlabel('Eszamanli Kullanici Sayisi', fontsize=12)
        ax.set_ylabel('Yanit Suresi (ms)', fontsize=12)
        ax.set_title('Eszamanlilik Seviyesine Gore Yanit Suresi\n(%95 Guven Araligi bantlari ile)',
                     fontsize=14, fontweight='bold')
        ax.legend(fontsize=9, loc='upper left')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.figures_dir / "sekil_4_2_eszamanlilik_yanit_suresi.png",
                    bbox_inches='tight')
        plt.close()
        print("  ✓ Sekil 4.2: Eszamanlilik vs yanit suresi (CI bantlari)")

    def plot_resource_usage_comparison(self):
        """Şekil 4.3: Kaynak Kullanımı Karşılaştırması"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        fts_data = self._group_by_users(self.fts_results)
        rag_data = self._group_by_users(self.rag_results)
        users = sorted(set(list(fts_data.keys()) + list(rag_data.keys())))

        x = np.arange(len(users))
        width = 0.35

        # CPU
        fts_cpu = [fts_data.get(u, {}).get("avg_cpu_percent", 0) for u in users]
        rag_cpu = [rag_data.get(u, {}).get("avg_cpu_percent", 0) for u in users]
        axes[0].bar(x - width/2, fts_cpu, width, label='FTS', color=FTS_COLOR, alpha=0.85)
        axes[0].bar(x + width/2, rag_cpu, width, label='RAG', color=RAG_COLOR, alpha=0.85)
        axes[0].set_title('CPU Kullanimi (%)', fontsize=12, fontweight='bold')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(users)
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)

        # RAM
        fts_ram = [fts_data.get(u, {}).get("avg_ram_mb", 0) for u in users]
        rag_ram = [rag_data.get(u, {}).get("avg_ram_mb", 0) for u in users]
        axes[1].bar(x - width/2, fts_ram, width, label='FTS', color=FTS_COLOR, alpha=0.85)
        axes[1].bar(x + width/2, rag_ram, width, label='RAG', color=RAG_COLOR, alpha=0.85)
        axes[1].set_title('RAM Kullanimi (MB)', fontsize=12, fontweight='bold')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(users)
        axes[1].legend()
        axes[1].grid(axis='y', alpha=0.3)

        # VRAM
        fts_vram = [fts_data.get(u, {}).get("avg_vram_mb", 0) for u in users]
        rag_vram = [rag_data.get(u, {}).get("avg_vram_mb", 0) for u in users]
        axes[2].bar(x - width/2, fts_vram, width, label='FTS', color=FTS_COLOR, alpha=0.85)
        axes[2].bar(x + width/2, rag_vram, width, label='RAG', color=RAG_COLOR, alpha=0.85)
        axes[2].set_title('VRAM Kullanimi (MB)', fontsize=12, fontweight='bold')
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(users)
        axes[2].legend()
        axes[2].grid(axis='y', alpha=0.3)

        for ax in axes:
            ax.set_xlabel('Eszamanli Kullanici')

        plt.suptitle('Kaynak Kullanimi Karsilastirmasi', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(self.figures_dir / "sekil_4_3_kaynak_kullanimi.png", bbox_inches='tight')
        plt.close()
        print("  ✓ Sekil 4.3: Kaynak kullanimi karsilastirmasi")

    def plot_throughput_comparison(self):
        """Şekil 4.4: Throughput (İş Hacmi) Karşılaştırması"""
        fig, ax = plt.subplots(figsize=(10, 6))

        fts_data = self._group_by_users(self.fts_results)
        rag_data = self._group_by_users(self.rag_results)
        users = sorted(set(list(fts_data.keys()) + list(rag_data.keys())))

        fts_tp = [fts_data.get(u, {}).get("throughput_qps", 0) for u in users]
        rag_tp = [rag_data.get(u, {}).get("throughput_qps", 0) for u in users]

        ax.plot(users, fts_tp, 'o-', color=FTS_COLOR, label='FTS', linewidth=2.5, markersize=10)
        ax.plot(users, rag_tp, 's-', color=RAG_COLOR, label='RAG', linewidth=2.5, markersize=10)

        ax.set_xlabel('Eszamanli Kullanici Sayisi', fontsize=12)
        ax.set_ylabel('Throughput (sorgu/saniye)', fontsize=12)
        ax.set_title('Is Hacmi (Throughput) Karsilastirmasi', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.figures_dir / "sekil_4_4_throughput.png", bbox_inches='tight')
        plt.close()
        print("  ✓ Sekil 4.4: Throughput karsilastirmasi")

    def plot_response_time_distribution_violin(self):
        """Şekil 4.5: Yanıt Süresi Dağılımı (Violin Plot — Box Plot'un yerini alır)"""
        fig, ax = plt.subplots(figsize=(14, 6))

        all_data = []
        all_labels = []
        all_colors = []

        fts_grouped = {}
        for r in self.fts_results:
            u = r.get("concurrent_users", 0)
            if u not in fts_grouped:
                fts_grouped[u] = []
            if "query_results" in r:
                fts_grouped[u].extend([q["response_time_ms"] for q in r["query_results"]])

        rag_grouped = {}
        for r in self.rag_results:
            u = r.get("concurrent_users", 0)
            if u not in rag_grouped:
                rag_grouped[u] = []
            if "query_results" in r:
                rag_grouped[u].extend([q["response_time_ms"] for q in r["query_results"]])

        users = sorted(set(list(fts_grouped.keys()) + list(rag_grouped.keys())))

        positions = []
        pos = 1
        for u in users:
            if u in fts_grouped and fts_grouped[u]:
                all_data.append(fts_grouped[u])
                all_labels.append(f'FTS\n{u}')
                all_colors.append(FTS_COLOR)
                positions.append(pos)
                pos += 1
            if u in rag_grouped and rag_grouped[u]:
                all_data.append(rag_grouped[u])
                all_labels.append(f'RAG\n{u}')
                all_colors.append(RAG_COLOR)
                positions.append(pos)
                pos += 1
            pos += 0.5

        if all_data:
            parts = ax.violinplot(all_data, positions=positions, widths=0.6,
                                  showmeans=True, showmedians=True, showextrema=True)

            for pc, color in zip(parts['bodies'], all_colors):
                pc.set_facecolor(color)
                pc.set_alpha(0.6)

            for part_name in ['cmeans', 'cmedians', 'cbars', 'cmins', 'cmaxes']:
                if part_name in parts:
                    parts[part_name].set_color('black')
                    parts[part_name].set_linewidth(1.5)

            ax.set_xticks(positions)
            ax.set_xticklabels(all_labels, fontsize=9)

        fts_patch = mpatches.Patch(color=FTS_COLOR, alpha=0.6, label='FTS')
        rag_patch = mpatches.Patch(color=RAG_COLOR, alpha=0.6, label='RAG')
        ax.legend(handles=[fts_patch, rag_patch], fontsize=11)
        ax.set_ylabel('Yanit Suresi (ms)', fontsize=12)
        ax.set_title('Yanit Suresi Dagilimi (Violin Plot)\nMean: -, Median: -',
                     fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.figures_dir / "sekil_4_5_yanit_suresi_violin.png", bbox_inches='tight')
        plt.close()
        print("  ✓ Sekil 4.5: Yanit suresi violin plot")

    def plot_quality_comparison(self):
        """Şekil 4.6: Yanıt Kalitesi Karşılaştırması (Genişletilmiş metrikler)"""
        fig, ax = plt.subplots(figsize=(12, 6))

        metrics = ['ROUGE-L', 'BERTScore', 'Cosine\nBenzerlik',
                   'Anahtar\nKelime', 'Dokuman\nGetirme',
                   'LLM\nGuvenirligi', 'Genel\nKalite']
        metric_keys = [
            'avg_rougeL_f', 'avg_bert_score_f1', 'avg_cosine_similarity',
            'avg_keyword_recall', 'avg_retrieval_precision',
            'avg_faithfulness_score', 'avg_quality_score',
        ]

        fts_scores = self._extract_quality_scores_extended(self.fts_results, metric_keys)
        rag_scores = self._extract_quality_scores_extended(self.rag_results, metric_keys)

        x = np.arange(len(metrics))
        width = 0.35

        bars1 = ax.bar(x - width/2, fts_scores, width, label='FTS', color=FTS_COLOR, alpha=0.85)
        bars2 = ax.bar(x + width/2, rag_scores, width, label='RAG', color=RAG_COLOR, alpha=0.85)

        ax.set_ylabel('Skor (0-1)', fontsize=12)
        ax.set_title('Yanit Kalitesi Karsilastirmasi (Akademik Metrikler)',
                     fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=10)
        ax.set_ylim(0, 1.15)
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)

        for bar, val in zip(bars1, fts_scores):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=8)
        for bar, val in zip(bars2, rag_scores):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=8)

        plt.tight_layout()
        plt.savefig(self.figures_dir / "sekil_4_6_kalite_karsilastirma.png", bbox_inches='tight')
        plt.close()
        print("  ✓ Sekil 4.6: Kalite karsilastirmasi")

    def plot_quality_radar(self):
        """Şekil 4.7: Radar Grafiği — Çok Boyutlu Kalite Karşılaştırması"""
        categories = ['ROUGE-L', 'BERTScore', 'Cosine\nSim', 'Keyword\nRecall',
                      'Retrieval\nPrec', 'Faithfulness', 'Quality\nScore']
        metric_keys = [
            'avg_rougeL_f', 'avg_bert_score_f1', 'avg_cosine_similarity',
            'avg_keyword_recall', 'avg_retrieval_precision',
            'avg_faithfulness_score', 'avg_quality_score',
        ]

        fts_scores = self._extract_quality_scores_extended(self.fts_results, metric_keys)
        rag_scores = self._extract_quality_scores_extended(self.rag_results, metric_keys)

        if all(v == 0 for v in fts_scores) and all(v == 0 for v in rag_scores):
            print("  ! Sekil 4.7 atland (kalite verisi yok)")
            return

        N = len(categories)
        angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
        fts_scores_c = fts_scores + [fts_scores[0]]
        rag_scores_c = rag_scores + [rag_scores[0]]
        angles_c = angles + [angles[0]]

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

        ax.plot(angles_c, fts_scores_c, 'o-', color=FTS_COLOR, linewidth=2, label='FTS')
        ax.fill(angles_c, fts_scores_c, color=FTS_COLOR, alpha=0.2)

        ax.plot(angles_c, rag_scores_c, 's-', color=RAG_COLOR, linewidth=2, label='RAG')
        ax.fill(angles_c, rag_scores_c, color=RAG_COLOR, alpha=0.2)

        ax.set_xticks(angles)
        ax.set_xticklabels(categories, fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8)
        ax.grid(True, alpha=0.4)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
        ax.set_title('Kalite Metrikleri Radar Grafigi\n(FTS vs RAG)',
                     fontsize=13, fontweight='bold', pad=20)

        plt.tight_layout()
        plt.savefig(self.figures_dir / "sekil_4_7_radar_kalite.png", bbox_inches='tight')
        plt.close()
        print("  ✓ Sekil 4.7: Radar grafiği (kalite metrikleri)")

    def plot_statistical_significance(self, stat_analysis: Dict):
        """Şekil 4.8: İstatistiksel Anlamlılık Gösterimi"""
        if not stat_analysis:
            print("  ! Sekil 4.8 atland (istatistiksel analiz verisi yok)")
            return

        metrics = []
        p_values = []
        effect_sizes = []
        labels = []

        for key, result in stat_analysis.items():
            test = result.get("statistical_test", {})
            effect = result.get("effect_size", {})
            p = test.get("p_value", 1.0)
            d = effect.get("abs_d", 0.0)
            name = result.get("metric", key)
            metrics.append(key)
            p_values.append(p)
            effect_sizes.append(d)
            labels.append(name)

        if not metrics:
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # p-değerleri
        colors_p = [FTS_COLOR if p < 0.05 else 'gray' for p in p_values]
        bars = axes[0].barh(labels, [-np.log10(max(p, 1e-10)) for p in p_values],
                             color=colors_p, alpha=0.8)
        axes[0].axvline(x=-np.log10(0.05), color='red', linestyle='--',
                         linewidth=1.5, label='p=0.05 esigi')
        axes[0].set_xlabel('-log10(p-degeri)', fontsize=11)
        axes[0].set_title('Istatistiksel Anlamlilik\n(Welch t-testi / Mann-Whitney U)',
                           fontsize=12, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(axis='x', alpha=0.3)

        # Cohen's d etki büyüklükleri
        effect_colors = []
        for d in effect_sizes:
            if d >= 0.8:
                effect_colors.append('#d32f2f')  # Büyük
            elif d >= 0.5:
                effect_colors.append('#f57c00')  # Orta
            elif d >= 0.2:
                effect_colors.append('#fbc02d')  # Küçük
            else:
                effect_colors.append('gray')       # Önemsiz

        axes[1].barh(labels, effect_sizes, color=effect_colors, alpha=0.8)
        axes[1].axvline(x=0.2, color='#fbc02d', linestyle=':', linewidth=1.5, label='kucuk (d=0.2)')
        axes[1].axvline(x=0.5, color='#f57c00', linestyle=':', linewidth=1.5, label='orta (d=0.5)')
        axes[1].axvline(x=0.8, color='#d32f2f', linestyle=':', linewidth=1.5, label='buyuk (d=0.8)')
        axes[1].set_xlabel("Cohen's d (Etki Buyuklugu)", fontsize=11)
        axes[1].set_title("Etki Buyuklugu Analizi\n(Cohen's d)", fontsize=12, fontweight='bold')
        axes[1].legend(fontsize=9)
        axes[1].grid(axis='x', alpha=0.3)

        plt.suptitle('Istatistiksel Analiz Ozeti', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.figures_dir / "sekil_4_8_istatistiksel_anlamlilik.png",
                    bbox_inches='tight')
        plt.close()
        print("  ✓ Sekil 4.8: İstatistiksel anlamlılık gösterimi")

    def plot_ablation_heatmap(self, ablation_results: List[Dict]):
        """Şekil 4.9: Ablasyon Isı Haritası (chunk_size × top_k)"""
        if not ablation_results:
            print("  ! Sekil 4.9 atland (ablasyon verisi yok)")
            return

        # chunk_size × top_k matrisini oluştur
        data_map = {}
        for r in ablation_results:
            cs = r.get("ablation_chunk_size", 0)
            tk = r.get("ablation_top_k", 0)
            rt = r.get("avg_response_time_ms", 0)
            qs = r.get("quality_metrics", {}).get("avg_quality_score", 0)
            key = (cs, tk)
            if key not in data_map:
                data_map[key] = {"rt": [], "qs": []}
            if rt > 0:
                data_map[key]["rt"].append(rt)
            if qs > 0:
                data_map[key]["qs"].append(qs)

        chunk_sizes = sorted(set(k[0] for k in data_map))
        top_k_vals = sorted(set(k[1] for k in data_map))

        if not chunk_sizes or not top_k_vals:
            print("  ! Ablasyon verisi yetersiz")
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Yanıt süresi ısı haritası
        rt_matrix = np.zeros((len(chunk_sizes), len(top_k_vals)))
        qs_matrix = np.zeros((len(chunk_sizes), len(top_k_vals)))

        for i, cs in enumerate(chunk_sizes):
            for j, tk in enumerate(top_k_vals):
                vals = data_map.get((cs, tk), {})
                rt_matrix[i, j] = np.mean(vals.get("rt", [0])) if vals.get("rt") else 0
                qs_matrix[i, j] = np.mean(vals.get("qs", [0])) if vals.get("qs") else 0

        sns.heatmap(rt_matrix, ax=axes[0], xticklabels=top_k_vals,
                    yticklabels=chunk_sizes, annot=True, fmt='.0f',
                    cmap='YlOrRd', cbar_kws={'label': 'Yanit Suresi (ms)'})
        axes[0].set_xlabel('top_k', fontsize=12)
        axes[0].set_ylabel('chunk_size', fontsize=12)
        axes[0].set_title('Yanit Suresi (ms)\nchunk_size x top_k', fontsize=12, fontweight='bold')

        sns.heatmap(qs_matrix, ax=axes[1], xticklabels=top_k_vals,
                    yticklabels=chunk_sizes, annot=True, fmt='.3f',
                    cmap='YlGn', cbar_kws={'label': 'Kalite Skoru'})
        axes[1].set_xlabel('top_k', fontsize=12)
        axes[1].set_ylabel('chunk_size', fontsize=12)
        axes[1].set_title('Kalite Skoru\nchunk_size x top_k', fontsize=12, fontweight='bold')

        plt.suptitle('Ablasyon Calismasi: Hiper-parametre Analizi',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.figures_dir / "sekil_4_9_ablasyon_haritasi.png", bbox_inches='tight')
        plt.close()
        print("  ✓ Sekil 4.9: Ablasyon ısı haritası")

    def generate_summary_table(self):
        """Çizelge 4.1: Genel Karşılaştırma Özet Tablosu (CSV)"""
        fts_data = self._group_by_users(self.fts_results)
        rag_data = self._group_by_users(self.rag_results)
        users = sorted(set(list(fts_data.keys()) + list(rag_data.keys())))

        rows = []
        for u in users:
            fts = fts_data.get(u, {})
            rag = rag_data.get(u, {})
            rows.append({
                "Eszamanli Kullanici": u,
                "FTS Ort. Yanit (ms)": round(fts.get("avg_response_time_ms", 0), 2),
                "RAG Ort. Yanit (ms)": round(rag.get("avg_response_time_ms", 0), 2),
                "FTS CI95 Alt (ms)": round(fts.get("ci_95_lower_ms", 0), 2),
                "FTS CI95 Ust (ms)": round(fts.get("ci_95_upper_ms", 0), 2),
                "RAG CI95 Alt (ms)": round(rag.get("ci_95_lower_ms", 0), 2),
                "RAG CI95 Ust (ms)": round(rag.get("ci_95_upper_ms", 0), 2),
                "FTS P95 (ms)": round(fts.get("p95_response_time_ms", 0), 2),
                "RAG P95 (ms)": round(rag.get("p95_response_time_ms", 0), 2),
                "FTS Throughput (q/s)": round(fts.get("throughput_qps", 0), 2),
                "RAG Throughput (q/s)": round(rag.get("throughput_qps", 0), 2),
                "FTS CPU (%)": round(fts.get("avg_cpu_percent", 0), 1),
                "RAG CPU (%)": round(rag.get("avg_cpu_percent", 0), 1),
                "FTS RAM (MB)": round(fts.get("avg_ram_mb", 0), 1),
                "RAG RAM (MB)": round(rag.get("avg_ram_mb", 0), 1),
                "RAG VRAM (MB)": round(rag.get("avg_vram_mb", 0), 1),
            })

        df = pd.DataFrame(rows)
        csv_path = self.figures_dir / "cizelge_4_1_genel_karsilastirma.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print("  ✓ Cizelge 4.1: Genel karsilastirma tablosu (CI sutunlari ile)")

    # --- Yardımcı Metotlar ---

    def _group_by_users(self, results: List[Dict]) -> Dict:
        """Sonuçları eşzamanlılık seviyesine göre gruplar ve ortalamasını alır."""
        grouped = {}
        for r in results:
            if not r:
                continue
            u = r.get("concurrent_users", 0)
            if u not in grouped:
                grouped[u] = []
            grouped[u].append(r)

        averaged = {}
        for u, items in grouped.items():
            avg = {}
            numeric_keys = [
                "avg_response_time_ms", "p95_response_time_ms", "p99_response_time_ms",
                "std_response_time_ms", "throughput_qps",
                "avg_cpu_percent", "max_cpu_percent",
                "avg_ram_mb", "max_ram_mb",
                "avg_vram_mb", "max_vram_mb",
                "ci_95_lower_ms", "ci_95_upper_ms",
                "bootstrap_ci_lower_ms", "bootstrap_ci_upper_ms",
            ]
            for key in numeric_keys:
                values = [item.get(key, 0) for item in items if item.get(key, 0) > 0]
                avg[key] = float(np.mean(values)) if values else 0.0
            averaged[u] = avg

        return averaged

    def _extract_quality_scores(self, results: List[Dict]) -> List[float]:
        """Eski format için (geriye uyumluluk)."""
        keys = [
            'avg_rougeL_f', 'avg_cosine_similarity', 'avg_keyword_recall',
            'avg_retrieval_precision', 'avg_quality_score',
        ]
        return self._extract_quality_scores_extended(results, keys)

    def _extract_quality_scores_extended(self, results: List[Dict],
                                          metric_keys: List[str]) -> List[float]:
        """Belirtilen metrik anahtarları için kalite skorlarını çıkarır."""
        all_metrics = []
        for r in results:
            if "quality_metrics" in r:
                m = r["quality_metrics"]
                row = [m.get(k, 0.0) for k in metric_keys]
                all_metrics.append(row)

        if all_metrics:
            return [float(v) for v in np.mean(all_metrics, axis=0)]
        return [0.0] * len(metric_keys)

    def _add_significance_markers(self, ax, x, users, fts_means, rag_means,
                                   stat_results: Dict, width: float):
        """Bar grafiğine istatistiksel anlamlılık işaretleri ekler (* ** ***)."""
        rt_stat = stat_results.get("response_times", {})
        sig_label = rt_stat.get("statistical_test", {}).get("significance_level", "ns")

        if sig_label != "ns":
            y_max = max(max(fts_means), max(rag_means)) * 1.15
            for i in range(len(users)):
                ax.text(x[i], y_max, sig_label, ha='center', va='bottom',
                        fontsize=12, fontweight='bold', color='red')


def generate_visualizations(fts_path: str, rag_path: str,
                              stat_path: Optional[str] = None,
                              ablation_path: Optional[str] = None):
    """Kaydedilmiş sonuçlardan grafikleri üretir."""
    with open(fts_path, "r", encoding="utf-8") as f:
        fts_results = json.load(f)
    with open(rag_path, "r", encoding="utf-8") as f:
        rag_results = json.load(f)

    stat_analysis = None
    if stat_path:
        with open(stat_path, "r", encoding="utf-8") as f:
            stat_analysis = json.load(f)

    ablation_results = []
    if ablation_path:
        with open(ablation_path, "r", encoding="utf-8") as f:
            ablation_results = json.load(f)

    viz = BenchmarkVisualizer(fts_results, rag_results)
    viz.generate_all()

    if stat_analysis:
        viz.plot_statistical_significance(stat_analysis)

    if ablation_results:
        viz.plot_ablation_heatmap(ablation_results)


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3:
        stat_p = sys.argv[3] if len(sys.argv) > 3 else None
        abla_p = sys.argv[4] if len(sys.argv) > 4 else None
        generate_visualizations(sys.argv[1], sys.argv[2], stat_p, abla_p)
    else:
        print("Kullanim: python visualizer.py <fts.json> <rag.json> [stat.json] [ablation.json]")
