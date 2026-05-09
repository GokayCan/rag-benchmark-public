"""
İstatistiksel Analiz Modülü
Akademik kaliteli benchmark karşılaştırması için istatistiksel testler.
"""

import numpy as np
from scipy import stats
from typing import Dict, List, Tuple, Optional


def confidence_interval_95(data: List[float]) -> Tuple[float, float]:
    """
    %95 güven aralığı hesaplar (t-dağılımı kullanarak, n<30 için de geçerli).

    Returns:
        (lower, upper) tuple
    """
    data = np.array(data)
    n = len(data)
    if n < 2:
        return (float(data[0]) if n == 1 else 0.0, float(data[0]) if n == 1 else 0.0)

    mean = np.mean(data)
    se = stats.sem(data)
    t_crit = stats.t.ppf(0.975, df=n - 1)
    margin = t_crit * se
    return (float(mean - margin), float(mean + margin))


def bootstrap_ci(
    data: List[float],
    n_bootstrap: int = 10000,
    ci: float = 0.95,
    statistic=np.mean,
) -> Tuple[float, float]:
    """
    Bootstrap yöntemiyle güven aralığı hesaplar.
    Parametrik olmayan, dağılım varsayımı gerektirmez.

    Returns:
        (lower, upper) tuple
    """
    data = np.array(data)
    rng = np.random.default_rng(seed=42)
    boot_stats = [
        statistic(rng.choice(data, size=len(data), replace=True))
        for _ in range(n_bootstrap)
    ]
    alpha = 1 - ci
    lower = float(np.percentile(boot_stats, 100 * alpha / 2))
    upper = float(np.percentile(boot_stats, 100 * (1 - alpha / 2)))
    return (lower, upper)


def welch_t_test(
    group_a: List[float], group_b: List[float]
) -> Dict[str, float]:
    """
    Welch t-testi (eşit varyans varsayımı gerektirmez).
    H0: Grupların ortalamaları eşittir.

    Returns:
        Dict with t_statistic, p_value, significant (p<0.05)
    """
    group_a = np.array(group_a)
    group_b = np.array(group_b)

    if len(group_a) < 2 or len(group_b) < 2:
        return {"t_statistic": 0.0, "p_value": 1.0, "significant": False, "df": 0.0}

    t_stat, p_val = stats.ttest_ind(group_a, group_b, equal_var=False)
    df = _welch_df(group_a, group_b)

    return {
        "t_statistic": float(t_stat),
        "p_value": float(p_val),
        "degrees_of_freedom": float(df),
        "significant": bool(p_val < 0.05),
        "significance_level": _significance_label(p_val),
    }


def mann_whitney_u(
    group_a: List[float], group_b: List[float]
) -> Dict[str, float]:
    """
    Mann-Whitney U testi (parametrik olmayan, normallik gerektirmez).
    H0: İki grubun dağılımları aynıdır.

    Returns:
        Dict with u_statistic, p_value, significant
    """
    group_a = np.array(group_a)
    group_b = np.array(group_b)

    if len(group_a) < 2 or len(group_b) < 2:
        return {"u_statistic": 0.0, "p_value": 1.0, "significant": False}

    u_stat, p_val = stats.mannwhitneyu(group_a, group_b, alternative="two-sided")

    return {
        "u_statistic": float(u_stat),
        "p_value": float(p_val),
        "significant": bool(p_val < 0.05),
        "significance_level": _significance_label(p_val),
    }


def cohens_d(group_a: List[float], group_b: List[float]) -> Dict[str, float]:
    """
    Cohen's d etki büyüklüğü hesaplar.
    |d| < 0.2: küçük, 0.2-0.5: orta, 0.5-0.8: büyük, >0.8: çok büyük

    Returns:
        Dict with d, magnitude label, interpretation
    """
    group_a = np.array(group_a)
    group_b = np.array(group_b)

    mean_diff = np.mean(group_a) - np.mean(group_b)

    # Pooled standard deviation (Hedges' correction for small samples)
    n_a, n_b = len(group_a), len(group_b)
    if n_a < 2 or n_b < 2:
        return {"d": 0.0, "magnitude": "unknown", "interpretation": "Yetersiz veri"}

    pooled_std = np.sqrt(
        ((n_a - 1) * np.var(group_a, ddof=1) + (n_b - 1) * np.var(group_b, ddof=1))
        / (n_a + n_b - 2)
    )

    if pooled_std == 0:
        return {"d": 0.0, "magnitude": "none", "interpretation": "Varyans yok"}

    d = mean_diff / pooled_std
    magnitude, interpretation = _cohens_d_label(abs(d))

    return {
        "d": float(d),
        "abs_d": float(abs(d)),
        "magnitude": magnitude,
        "interpretation": interpretation,
    }


def normality_test(data: List[float]) -> Dict[str, float]:
    """
    Shapiro-Wilk normallik testi.
    H0: Veri normal dağılıma sahiptir.
    n >= 3 gerektirir.
    """
    data = np.array(data)
    if len(data) < 3:
        return {"statistic": 0.0, "p_value": 1.0, "is_normal": True, "note": "n<3"}

    stat, p_val = stats.shapiro(data)
    return {
        "statistic": float(stat),
        "p_value": float(p_val),
        "is_normal": bool(p_val >= 0.05),
    }


def compare_systems(
    system_a_values: List[float],
    system_b_values: List[float],
    metric_name: str = "metric",
    higher_is_better: bool = False,
) -> Dict:
    """
    İki sistem arasında kapsamlı istatistiksel karşılaştırma yapar.

    Args:
        system_a_values: Sistem A (FTS) ölçümleri
        system_b_values: Sistem B (RAG) ölçümleri
        metric_name: Metrik adı (raporlama için)
        higher_is_better: True ise büyük değer daha iyidir (kalite metrikleri)

    Returns:
        Kapsamlı istatistiksel analiz sonuçları
    """
    a = np.array(system_a_values)
    b = np.array(system_b_values)

    ci_a = confidence_interval_95(system_a_values)
    ci_b = confidence_interval_95(system_b_values)
    boot_ci_a = bootstrap_ci(system_a_values)
    boot_ci_b = bootstrap_ci(system_b_values)
    normal_a = normality_test(system_a_values)
    normal_b = normality_test(system_b_values)

    # Normallik varsa t-test, yoksa Mann-Whitney U
    if normal_a["is_normal"] and normal_b["is_normal"]:
        primary_test = welch_t_test(system_a_values, system_b_values)
        primary_test["test_name"] = "Welch t-testi"
    else:
        primary_test = mann_whitney_u(system_a_values, system_b_values)
        primary_test["test_name"] = "Mann-Whitney U"

    effect = cohens_d(system_a_values, system_b_values)

    mean_diff = float(np.mean(a) - np.mean(b))
    if higher_is_better:
        winner = "Sistem A (FTS)" if mean_diff > 0 else "Sistem B (RAG)"
    else:
        winner = "Sistem A (FTS)" if mean_diff < 0 else "Sistem B (RAG)"

    return {
        "metric": metric_name,
        "system_a": {
            "mean": float(np.mean(a)),
            "std": float(np.std(a, ddof=1)),
            "median": float(np.median(a)),
            "p5": float(np.percentile(a, 5)),
            "p95": float(np.percentile(a, 95)),
            "ci_95": ci_a,
            "bootstrap_ci_95": boot_ci_a,
            "n": len(system_a_values),
        },
        "system_b": {
            "mean": float(np.mean(b)),
            "std": float(np.std(b, ddof=1)),
            "median": float(np.median(b)),
            "p5": float(np.percentile(b, 5)),
            "p95": float(np.percentile(b, 95)),
            "ci_95": ci_b,
            "bootstrap_ci_95": boot_ci_b,
            "n": len(system_b_values),
        },
        "statistical_test": primary_test,
        "effect_size": effect,
        "normality": {
            "system_a_normal": normal_a["is_normal"],
            "system_b_normal": normal_b["is_normal"],
        },
        "winner": winner,
        "mean_difference": mean_diff,
        "mean_difference_percent": float(mean_diff / np.mean(b) * 100) if np.mean(b) != 0 else 0.0,
    }


def run_full_statistical_analysis(results: Dict) -> Dict:
    """
    Tüm metrikler için sistem karşılaştırması yapar.

    Args:
        results: Benchmark sonuçları dict'i
            {
                "system_a": {"response_times": [...], "throughput": [...]},
                "system_b": {"response_times": [...], "throughput": [...]},
            }

    Returns:
        Her metrik için istatistiksel karşılaştırma
    """
    analysis = {}

    metrics_config = [
        ("response_times", "Yanıt Süresi (ms)", False),
        ("throughput", "Verim (sorgu/sn)", True),
        ("quality_scores", "Kalite Skoru", True),
        ("rouge_l_scores", "ROUGE-L", True),
        ("bert_scores", "BERTScore", True),
        ("faithfulness_scores", "Güvenilirlik Skoru", True),
    ]

    a_data = results.get("system_a", {})
    b_data = results.get("system_b", {})

    for key, name, higher_better in metrics_config:
        a_vals = a_data.get(key, [])
        b_vals = b_data.get(key, [])
        if a_vals and b_vals:
            analysis[key] = compare_systems(a_vals, b_vals, name, higher_better)

    return analysis


# --- Yardımcı fonksiyonlar ---

def _welch_df(a: np.ndarray, b: np.ndarray) -> float:
    """Welch-Satterthwaite serbestlik derecesi."""
    var_a = np.var(a, ddof=1) / len(a)
    var_b = np.var(b, ddof=1) / len(b)
    if var_a + var_b == 0:
        return 0.0
    return (var_a + var_b) ** 2 / (
        var_a ** 2 / (len(a) - 1) + var_b ** 2 / (len(b) - 1)
    )


def _significance_label(p: float) -> str:
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return "ns"


def _cohens_d_label(abs_d: float) -> Tuple[str, str]:
    if abs_d < 0.2:
        return "negligible", "Önemsiz etki"
    elif abs_d < 0.5:
        return "small", "Küçük etki"
    elif abs_d < 0.8:
        return "medium", "Orta etki"
    else:
        return "large", "Büyük etki"
