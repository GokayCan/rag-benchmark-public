"""
Yanıt Kalitesi Değerlendirici

Ground-truth cevaplarla karşılaştırma yaparak yanıt kalitesini ölçer.

Metrikler:
- ROUGE-L: Uzun ortak alt dizi tabanlı benzerlik
- BERTScore: Bağlamsal gömme tabanlı benzerlik (dil modeli)
- Cosine Similarity: TF-IDF tabanlı metin benzerliği
- Keyword Recall: Anahtar kelime yakalama oranı
- Retrieval Precision: Doğru doküman getirme oranı
- LLM-as-Judge: Yerel Ollama ile alaka/güvenilirlik/tamlık (1-5 puan)
- Faithfulness: Halüsinasyon tespiti skoru
"""

import json
import re
import time
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils import load_config

PROJECT_ROOT = Path(__file__).parent.parent.parent
logger = logging.getLogger(__name__)


class ResponseEvaluator:
    """Yanıt kalitesini çeşitli metriklerle değerlendirir."""

    def __init__(self, use_bertscore: bool = True, use_llm_judge: bool = True):
        self.config = load_config()
        self.ollama_url = self.config["ollama"]["base_url"]
        self.judge_model = self.config["ollama"]["model"]

        self.rouge = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=False  # Türkçe için stemmer yok
        )
        self.tfidf = TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(2, 4),  # Türkçe için karakter n-gram daha iyi
            max_features=5000
        )

        self.use_bertscore = use_bertscore
        self.use_llm_judge = use_llm_judge
        self._bert_scorer = None  # Lazy-load

    def _get_bert_scorer(self):
        """BERTScore değerlendiriciyi gerektiğinde yükler."""
        if self._bert_scorer is None:
            try:
                from bert_score import BERTScorer
                # multilingual model — Türkçe dahil
                self._bert_scorer = BERTScorer(
                    model_type="bert-base-multilingual-cased",
                    lang="tr",
                    rescale_with_baseline=False,
                )
                logger.info("BERTScore yüklendi.")
            except ImportError:
                logger.warning("bert-score kurulu değil. `pip install bert-score` çalıştırın.")
                self.use_bertscore = False
        return self._bert_scorer

    def _bertscore(self, response: str, expected: str) -> float:
        """BERTScore F1 hesaplar."""
        scorer = self._get_bert_scorer()
        if scorer is None:
            return 0.0
        try:
            P, R, F1 = scorer.score([response], [expected])
            return float(F1[0])
        except Exception as e:
            logger.warning(f"BERTScore hatası: {e}")
            return 0.0

    def _llm_judge(self, query: str, response: str, context: str) -> Dict[str, float]:
        """
        Ollama LLM kullanarak yanıtı değerlendirir.
        Döndürülen skorlar 1-5 arası (5 en iyi).
        """
        prompt = f"""Sen bir akademik değerlendiricisin. Aşağıdaki soruyu, verilen bağlamı ve sistemi yanıtını değerlendir.

SORU: {query}

BAĞLAM (Sistemin eriştiği belgeler):
{context[:1000]}

SİSTEM YANITI:
{response[:800]}

Aşağıdaki kriterleri 1-5 arasında puanla (5 en iyi):
1. ALAKA (relevance): Yanıt soruyla ne kadar ilgili?
2. GÜVENİLİRLİK (faithfulness): Yanıt bağlamda yer alan bilgilere dayanıyor mu? Uydurulmuş bilgi var mı?
3. TAMLIK (completeness): Yanıt soruyu yeterince kapsamlı yanıtlıyor mu?

SADECE aşağıdaki JSON formatında yanıt ver (başka metin ekleme):
{{"relevance": <1-5>, "faithfulness": <1-5>, "completeness": <1-5>}}"""

        try:
            resp = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.judge_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.0, "num_ctx": 2048},
                },
                timeout=60,
            )
            resp.raise_for_status()
            text = resp.json().get("response", "")

            # JSON çıkar
            match = re.search(r'\{[^}]+\}', text)
            if match:
                scores = json.loads(match.group())
                return {
                    "llm_relevance": float(scores.get("relevance", 3)) / 5.0,
                    "llm_faithfulness": float(scores.get("faithfulness", 3)) / 5.0,
                    "llm_completeness": float(scores.get("completeness", 3)) / 5.0,
                }
        except Exception as e:
            logger.warning(f"LLM Judge hatası: {e}")

        return {
            "llm_relevance": 0.0,
            "llm_faithfulness": 0.0,
            "llm_completeness": 0.0,
        }

    def evaluate_single(
        self,
        response: str,
        expected: str,
        retrieved_doc_ids: List[int],
        expected_doc_ids: List[int],
        query: str = "",
        context: str = "",
    ) -> Dict[str, float]:
        """Tek bir yanıtı değerlendirir."""

        # ROUGE skorları
        rouge_scores = self.rouge.score(expected, response)

        # Cosine similarity (TF-IDF)
        try:
            tfidf_matrix = self.tfidf.fit_transform([expected, response])
            cos_sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        except Exception:
            cos_sim = 0.0

        # Keyword recall
        keyword_recall = self._keyword_recall(response, expected)

        # Retrieval precision
        retrieval_precision = self._retrieval_precision(retrieved_doc_ids, expected_doc_ids)

        # BERTScore
        bert_f1 = 0.0
        if self.use_bertscore:
            bert_f1 = self._bertscore(response, expected)

        # LLM-as-Judge
        llm_scores = {"llm_relevance": 0.0, "llm_faithfulness": 0.0, "llm_completeness": 0.0}
        if self.use_llm_judge and query:
            llm_scores = self._llm_judge(query, response, context)

        faithfulness = llm_scores["llm_faithfulness"]

        # Birleşik kalite skoru (ağırlıklı ortalama — akademik öneme göre)
        # ROUGE-L:20%, BERTScore:25%, Cosine:15%, Keyword:15%, Retrieval:15%, Faithfulness:10%
        if self.use_bertscore and bert_f1 > 0:
            quality_score = (
                0.20 * rouge_scores['rougeL'].fmeasure +
                0.25 * bert_f1 +
                0.15 * float(cos_sim) +
                0.15 * keyword_recall +
                0.15 * retrieval_precision +
                0.10 * faithfulness
            )
        else:
            # BERTScore yoksa eski ağırlıklar (geriye dönük uyumluluk)
            quality_score = (
                0.30 * rouge_scores['rougeL'].fmeasure +
                0.25 * float(cos_sim) +
                0.25 * keyword_recall +
                0.20 * retrieval_precision
            )

        return {
            "rouge1_f": rouge_scores['rouge1'].fmeasure,
            "rouge2_f": rouge_scores['rouge2'].fmeasure,
            "rougeL_f": rouge_scores['rougeL'].fmeasure,
            "cosine_similarity": float(cos_sim),
            "keyword_recall": keyword_recall,
            "retrieval_precision": retrieval_precision,
            "bert_score_f1": bert_f1,
            "llm_relevance": llm_scores["llm_relevance"],
            "llm_faithfulness": llm_scores["llm_faithfulness"],
            "llm_completeness": llm_scores["llm_completeness"],
            "faithfulness_score": faithfulness,
            "quality_score": quality_score,
        }

    def evaluate_batch(self, results: List[Dict],
                        test_queries: List[Dict]) -> Dict[str, float]:
        """Bir test setinin tüm yanıtlarını değerlendirir."""

        query_map = {q["question"]: q for q in test_queries}
        all_scores = []

        for result in results:
            query = result.get("query", "")
            response = result.get("response", "")
            retrieved_ids = result.get("relevant_docs", [])
            context = " ".join(str(d) for d in result.get("retrieved_context", []))

            if query in query_map:
                expected = query_map[query]
                scores = self.evaluate_single(
                    response=response,
                    expected=expected["expected_answer"],
                    retrieved_doc_ids=retrieved_ids,
                    expected_doc_ids=expected.get("relevant_doc_ids", []),
                    query=query,
                    context=context,
                )
                scores["query"] = query
                all_scores.append(scores)

        if not all_scores:
            return {"avg_quality_score": 0.0}

        metric_keys = [
            "rouge1_f", "rouge2_f", "rougeL_f",
            "cosine_similarity", "keyword_recall",
            "retrieval_precision", "bert_score_f1",
            "llm_relevance", "llm_faithfulness", "llm_completeness",
            "faithfulness_score", "quality_score",
        ]

        avg_scores = {}
        for key in metric_keys:
            values = [s[key] for s in all_scores if key in s]
            if values:
                avg_scores[f"avg_{key}"] = float(np.mean(values))
                avg_scores[f"std_{key}"] = float(np.std(values))
                avg_scores[f"min_{key}"] = float(np.min(values))
                avg_scores[f"max_{key}"] = float(np.max(values))

        avg_scores["total_evaluated"] = len(all_scores)
        avg_scores["detailed_scores"] = all_scores

        return avg_scores

    def _keyword_recall(self, response: str, expected: str) -> float:
        """Beklenen cevaptaki anahtar kelimelerin yanıtta bulunma oranı."""
        stop_words = {
            "bir", "bu", "ve", "ile", "için", "da", "de", "den", "dan",
            "olarak", "gibi", "kadar", "daha", "en", "çok", "her",
            "olan", "olup", "olduğu", "ise", "ya", "veya"
        }

        expected_words = set(
            w.lower() for w in re.findall(r'\w+', expected)
            if len(w) > 2 and w.lower() not in stop_words
        )

        if not expected_words:
            return 1.0

        response_lower = response.lower()
        found = sum(1 for w in expected_words if w in response_lower)
        return found / len(expected_words)

    def _retrieval_precision(self, retrieved: List[int],
                              expected: List[int]) -> float:
        """Getirilen dokümanların doğruluk oranı."""
        if not expected:
            return 1.0
        if not retrieved:
            return 0.0

        correct = len(set(retrieved) & set(expected))
        return correct / len(expected)


def evaluate_benchmark_results(results_path: str,
                                 use_bertscore: bool = True,
                                 use_llm_judge: bool = True):
    """Kaydedilmiş benchmark sonuçlarını değerlendirir."""

    with open(results_path, "r", encoding="utf-8") as f:
        benchmark_data = json.load(f)

    queries_path = PROJECT_ROOT / "data" / "test_queries.json"
    with open(queries_path, "r", encoding="utf-8") as f:
        test_queries = json.load(f)

    evaluator = ResponseEvaluator(
        use_bertscore=use_bertscore,
        use_llm_judge=use_llm_judge,
    )

    for test_result in benchmark_data:
        if "query_results" in test_result:
            scores = evaluator.evaluate_batch(
                test_result["query_results"], test_queries
            )
            test_result["quality_metrics"] = scores
            print(f"\n{test_result['test_name']}:")
            print(f"  Ortalama Kalite Skoru: {scores.get('avg_quality_score', 0):.4f}")
            print(f"  ROUGE-L:              {scores.get('avg_rougeL_f', 0):.4f}")
            print(f"  BERTScore F1:         {scores.get('avg_bert_score_f1', 0):.4f}")
            print(f"  Cosine Sim:           {scores.get('avg_cosine_similarity', 0):.4f}")
            print(f"  LLM Güvenilirlik:     {scores.get('avg_llm_faithfulness', 0):.4f}")

    output_path = results_path.replace(".json", "_evaluated.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_data, f, ensure_ascii=False, indent=2)

    print(f"\nDeğerlendirilmiş sonuçlar: {output_path}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        evaluate_benchmark_results(sys.argv[1])
    else:
        print("Kullanım: python evaluator.py <results_json_path>")
