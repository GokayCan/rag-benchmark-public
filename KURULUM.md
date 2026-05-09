# Kurulum ve Çalıştırma Rehberi

Bu repo, PostgreSQL tabanlı Full-Text Search (FTS) ile yerel Ollama tabanlı
RAG mimarisini karşılaştırmak için hazırlanmıştır.

## Gereksinimler

- Python 3.10 veya üzeri
- Docker
- Ollama
- RAG adımlarını çalıştırmak için tercihen NVIDIA GPU ve yeterli VRAM
- Büyük veri/LLM yükleri için yeterli sistem belleği

## 1. Python ortamını kur

```bash
cd rag-benchmark
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

Linux / macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. PostgreSQL servisini başlat

```bash
docker compose up -d
```

Kontrol:

```bash
docker compose ps
```

`postgres` servisinin çalışıyor görünmesi beklenir.

## 3. Ollama modellerini indir

```bash
ollama pull llama3.1:8b-instruct-q4_K_M
ollama pull nomic-embed-text
```

Kontrol:

```bash
ollama list
```

## 4. Veri setini oluştur

Repo içinde örnek veri dosyaları zaten yer almaktadır. Veri setini yeniden
üretmek istersen:

```bash
python -m src.generate_dataset
```

## 5. Benchmark'ı çalıştır

Tüm adımları sırayla çalıştırmak için:

```bash
python run_benchmark.py
```

Adım adım çalıştırmak için:

```bash
python run_benchmark.py --step 1   # Veri seti
python run_benchmark.py --step 2   # FTS benchmark
python run_benchmark.py --step 3   # RAG benchmark
python run_benchmark.py --step 4   # Kalite değerlendirmesi
python run_benchmark.py --step 4b  # İstatistiksel analiz
python run_benchmark.py --step 5   # Grafik üretimi
python run_benchmark.py --step 6   # Maliyet analizi
python run_benchmark.py --step 7   # Ablasyon çalışması
```

İsteğe bağlı bayraklar:

```bash
python run_benchmark.py --no-bertscore
python run_benchmark.py --no-llm-judge
```

## 6. Sonuçlar

- `results/`: benchmark, değerlendirme, istatistik ve maliyet çıktıları
- `results/figures/`: üretilen grafikler ve karşılaştırma görselleri

## Proje yapısı

```text
rag-benchmark/
├── config/
│   ├── init.sql
│   └── settings.yaml
├── data/
│   ├── documents.json
│   ├── test_queries.json
│   └── documents/
├── results/
├── src/
│   ├── analysis/
│   ├── benchmark/
│   ├── system_a/
│   ├── system_b/
│   ├── generate_dataset.py
│   └── utils.py
├── docker-compose.yml
├── requirements.txt
├── run_benchmark.py
└── KURULUM.md
```
