"""
Sistem A: PostgreSQL Türkçe Full-Text Search Motoru (Async)

Bu modül, geleneksel arama yöntemini temsil eder.
PostgreSQL'in yerleşik tsvector/tsquery yapısı ile
Türkçe Full-Text Search gerçekleştirir.

asyncpg kullanılarak async/await destekli hale getirilmiştir.
Her sorgu bağlantı havuzundan kendi bağlantısını alır — thread-safety sorunu yoktur.
"""

import json
import asyncpg
from pathlib import Path
from typing import List, Dict

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils import load_config, QueryResult, ResourceMonitor, Timer


class FullTextSearchEngine:
    """PostgreSQL tabanlı Türkçe Full-Text Search motoru (async)."""

    def __init__(self):
        self.config = load_config()
        self.db_config = self.config["database"]
        self.monitor = ResourceMonitor()
        self.pool: asyncpg.Pool = None

    async def connect(self):
        """Async bağlantı havuzu oluşturur."""
        self.pool = await asyncpg.create_pool(
            host=self.db_config["host"],
            port=self.db_config["port"],
            database=self.db_config["name"],
            user=self.db_config["user"],
            password=self.db_config["password"],
            min_size=1,
            max_size=20,
        )
        print("[Sistem A] PostgreSQL async bağlantı havuzu oluşturuldu.")

    async def disconnect(self):
        """Bağlantı havuzunu kapatır."""
        if self.pool:
            await self.pool.close()
            print("[Sistem A] PostgreSQL bağlantı havuzu kapatıldı.")

    async def load_documents(self, documents: List[Dict]):
        """Dokümanları veritabanına yükler."""
        async with self.pool.acquire() as conn:
            await conn.execute("TRUNCATE TABLE documents RESTART IDENTITY CASCADE;")

            for doc in documents:
                await conn.execute(
                    """
                    INSERT INTO documents (title, content, category, source)
                    VALUES ($1, $2, $3, $4)
                    """,
                    doc["title"], doc["content"], doc["category"], doc["source"]
                )

            await conn.execute("ANALYZE documents;")

        print(f"[Sistem A] {len(documents)} doküman yüklendi.")

    async def search(self, query: str, top_k: int = 5) -> QueryResult:
        """
        Türkçe Full-Text Search sorgusu çalıştırır.

        Üç aşamalı arama stratejisi:
        1. Tam eşleşme (tsquery)
        2. Benzerlik araması (trigram)
        3. LIKE araması (fallback)
        """
        pre_snapshot = self.monitor.snapshot()

        async with Timer() as timer:
            results = await self._execute_search(query, top_k)

        post_snapshot = self.monitor.snapshot()

        if results:
            response_text = self._format_response(query, results)
        else:
            response_text = "Aramanızla eşleşen sonuç bulunamadı."

        return QueryResult(
            query=query,
            response=response_text,
            response_time_ms=timer.elapsed_ms,
            cpu_percent=(pre_snapshot["cpu_percent"] + post_snapshot["cpu_percent"]) / 2,
            ram_usage_mb=post_snapshot["ram_usage_mb"],
            vram_usage_mb=0.0,
            relevant_docs=[r["id"] for r in results] if results else [],
            system_type="fts"
        )

    async def _execute_search(self, query: str, top_k: int) -> List[Dict]:
        """Üç aşamalı arama stratejisi uygular."""
        async with self.pool.acquire() as conn:
            # Aşama 1: Türkçe Full-Text Search
            rows = await conn.fetch(
                """
                SELECT id, title, content, category, source,
                       ts_rank_cd(content_tsv, plainto_tsquery('turkish', $1)) AS rank
                FROM documents
                WHERE content_tsv @@ plainto_tsquery('turkish', $2)
                ORDER BY rank DESC
                LIMIT $3
                """,
                query, query, top_k
            )
            if rows:
                return [dict(r) for r in rows]

            # Aşama 2: Trigram benzerlik araması
            rows = await conn.fetch(
                """
                SELECT id, title, content, category, source,
                       similarity(content, $1) AS rank
                FROM documents
                WHERE similarity(content, $2) > 0.05
                ORDER BY rank DESC
                LIMIT $3
                """,
                query, query, top_k
            )
            if rows:
                return [dict(r) for r in rows]

            # Aşama 3: LIKE fallback — parameterized ile SQL injection riski önlendi
            search_terms = [t for t in query.split() if len(t) > 2]
            if not search_terms:
                return []

            # Her terim için ayrı parametre ($1, $2, ...) kullan
            conditions = " OR ".join(
                f"content ILIKE ${i + 1}" for i in range(len(search_terms))
            )
            params = [f"%{term}%" for term in search_terms]
            params.append(top_k)

            rows = await conn.fetch(
                f"""
                SELECT id, title, content, category, source,
                       0.1 AS rank
                FROM documents
                WHERE {conditions}
                LIMIT ${len(search_terms) + 1}
                """,
                *params
            )
            return [dict(r) for r in rows]

    def _format_response(self, query: str, results: List[Dict]) -> str:
        """Arama sonuçlarını okunabilir formatta döndürür."""
        if not results:
            return "Sonuç bulunamadı."

        best_result = results[0]
        content = best_result["content"]

        query_terms = [t.lower() for t in query.split() if len(t) > 2]
        paragraphs = content.split("\n\n")

        best_paragraph = ""
        best_score = 0
        for para in paragraphs:
            para_lower = para.lower()
            score = sum(1 for term in query_terms if term in para_lower)
            if score > best_score:
                best_score = score
                best_paragraph = para

        if best_paragraph:
            return best_paragraph.strip()
        else:
            return content[:500].strip()


async def setup_and_load():
    """Veri setini yükleyip sistemi hazırlar."""
    data_path = Path(__file__).parent.parent.parent / "data" / "documents.json"
    with open(data_path, "r", encoding="utf-8") as f:
        documents = json.load(f)

    engine = FullTextSearchEngine()
    await engine.connect()
    await engine.load_documents(documents)
    return engine


if __name__ == "__main__":
    import asyncio

    async def main():
        engine = await setup_and_load()
        result = await engine.search("Yıllık izin süresi kaç gündür?")
        print(f"\nSorgu: {result.query}")
        print(f"Yanıt süresi: {result.response_time_ms:.2f} ms")
        print(f"Yanıt: {result.response[:200]}...")
        await engine.disconnect()

    asyncio.run(main())
