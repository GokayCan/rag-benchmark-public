"""
Sistem B: Yerel LLM Tabanlı RAG (Retrieval-Augmented Generation) Pipeline

Bu modül, ChromaDB vektör veritabanı + Ollama yerel LLM kullanarak
RAG tabanlı soru-cevap sistemi sunar.

Mimari:
1. Dokümanlar chunk'lara bölünür
2. Her chunk embedding vektörüne dönüştürülür (nomic-embed-text)
3. Vektörler ChromaDB'de saklanır
4. Sorgu geldiğinde, semantik benzerlikle ilgili chunk'lar bulunur
5. Chunk'lar + sorgu LLM'e (Llama 3.1 8B) gönderilir
6. LLM bağlamdan yanıt üretir
"""

import json
from pathlib import Path
from typing import List, Dict

from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils import load_config, QueryResult, ResourceMonitor, Timer


# Türkçe RAG prompt şablonu
TURKISH_RAG_PROMPT = PromptTemplate(
    template="""Sen bir kurumsal bilgi asistanısın. Aşağıda verilen bağlam bilgilerini kullanarak soruyu yanıtla.

KURALLAR:
- Yalnızca verilen bağlamdan bilgi kullan.
- Bağlamda bulunmayan bilgiyi uydurma.
- Yanıtını kısa ve net tut.
- Yanıtını Türkçe olarak ver.
- Eğer bağlamda sorunun cevabı yoksa, "Bu sorunun cevabı mevcut dokümanlarda bulunamadı." de.

BAĞLAM:
{context}

SORU: {question}

YANIT:""",
    input_variables=["context", "question"]
)


class RAGEngine:
    """Yerel LLM tabanlı RAG motoru."""

    def __init__(self):
        self.config = load_config()
        self.ollama_config = self.config["ollama"]
        self.rag_config = self.config["rag"]
        self.chromadb_config = self.config["chromadb"]
        self.monitor = ResourceMonitor()

        self.vectorstore = None
        self.qa_chain = None
        self.embeddings = None
        self.llm = None

    def initialize(self):
        """LLM ve embedding modellerini başlatır."""
        print("[Sistem B] Ollama modelleri başlatılıyor...")

        # Embedding modeli
        self.embeddings = OllamaEmbeddings(
            model=self.ollama_config["embedding_model"],
            base_url=self.ollama_config["base_url"]
        )

        # LLM (Yerel)
        self.llm = ChatOllama(
            model=self.ollama_config["model"],
            base_url=self.ollama_config["base_url"],
            temperature=self.ollama_config["temperature"],
            num_ctx=self.ollama_config["num_ctx"],
            top_p=self.ollama_config["top_p"]
        )

        print(f"[Sistem B] LLM: {self.ollama_config['model']}")
        print(f"[Sistem B] Embedding: {self.ollama_config['embedding_model']}")

    def load_documents(self, documents: List[Dict]):
        """
        Dokümanları chunk'lara böl, embedding oluştur ve ChromaDB'ye yükle.
        """
        print("[Sistem B] Dokümanlar işleniyor...")

        # LangChain Document nesnelerine dönüştür
        lang_docs = []
        for doc in documents:
            lang_docs.append(Document(
                page_content=doc["content"],
                metadata={
                    "id": doc["id"],
                    "title": doc["title"],
                    "category": doc["category"],
                    "source": doc["source"]
                }
            ))

        # Chunk'lara böl
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.rag_config["chunk_size"],
            chunk_overlap=self.rag_config["chunk_overlap"],
            separators=["\n\n", "\n", ".", " "],
            length_function=len
        )
        chunks = text_splitter.split_documents(lang_docs)
        print(f"[Sistem B] {len(lang_docs)} doküman -> {len(chunks)} chunk")

        # ChromaDB'ye yükle
        persist_dir = str(Path(__file__).parent.parent.parent / self.chromadb_config["persist_directory"])

        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=persist_dir,
            collection_name=self.chromadb_config["collection_name"],
            collection_metadata={"hnsw:space": "cosine"}
        )

        print(f"[Sistem B] {len(chunks)} chunk ChromaDB'ye yüklendi.")

        # QA zincirini oluştur
        retriever = self.vectorstore.as_retriever(
            search_type=self.rag_config["search_type"],
            search_kwargs={"k": self.rag_config["top_k"]}
        )

        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": TURKISH_RAG_PROMPT}
        )

        print("[Sistem B] RAG pipeline hazır.")

    async def query(self, question: str) -> QueryResult:
        """
        RAG pipeline ile soru-cevap gerçekleştirir (async).
        """
        pre_snapshot = self.monitor.snapshot()

        async with Timer() as timer:
            result = await self.qa_chain.ainvoke({"query": question})

        post_snapshot = self.monitor.snapshot()

        source_ids = []
        if "source_documents" in result:
            for doc in result["source_documents"]:
                if "id" in doc.metadata:
                    source_ids.append(doc.metadata["id"])

        return QueryResult(
            query=question,
            response=result["result"],
            response_time_ms=timer.elapsed_ms,
            cpu_percent=(pre_snapshot["cpu_percent"] + post_snapshot["cpu_percent"]) / 2,
            ram_usage_mb=post_snapshot["ram_usage_mb"],
            vram_usage_mb=post_snapshot["vram_usage_mb"],
            relevant_docs=list(set(source_ids)),
            system_type="rag"
        )

    def similarity_search(self, question: str, top_k: int = 5) -> List[Document]:
        """Sadece benzerlik araması yapar (LLM çağırmadan)."""
        if self.vectorstore is None:
            raise RuntimeError("Önce load_documents() çağrılmalıdır.")
        return self.vectorstore.similarity_search(question, k=top_k)


def setup_and_load():
    """Veri setini yükleyip RAG pipeline'ı hazırlar."""
    data_path = Path(__file__).parent.parent.parent / "data" / "documents.json"
    with open(data_path, "r", encoding="utf-8") as f:
        documents = json.load(f)

    engine = RAGEngine()
    engine.initialize()
    engine.load_documents(documents)
    return engine


if __name__ == "__main__":
    import asyncio

    async def main():
        engine = setup_and_load()
        result = await engine.query("Yıllık izin süresi kaç gündür?")
        print(f"\nSorgu: {result.query}")
        print(f"Yanıt süresi: {result.response_time_ms:.2f} ms")
        print(f"CPU: {result.cpu_percent:.1f}%")
        print(f"RAM: {result.ram_usage_mb:.1f} MB")
        print(f"VRAM: {result.vram_usage_mb:.1f} MB")
        print(f"Yanıt: {result.response}")

    asyncio.run(main())
