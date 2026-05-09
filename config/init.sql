-- Veritabanı başlangıç ayarları
-- Türkçe Full-Text Search konfigürasyonu

-- Unaccent eklentisi (Türkçe karakter desteği)
CREATE EXTENSION IF NOT EXISTS unaccent;

-- pg_trgm eklentisi (trigram benzerlik araması)
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- Dökümanlar tablosu
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    title VARCHAR(500) NOT NULL,
    content TEXT NOT NULL,
    category VARCHAR(100),
    source VARCHAR(200),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    -- Türkçe full-text search vektörü
    content_tsv TSVECTOR
);

-- Türkçe tsvector otomatik güncelleme trigger'ı
CREATE OR REPLACE FUNCTION update_content_tsv()
RETURNS TRIGGER AS $$
BEGIN
    NEW.content_tsv := to_tsvector('turkish', COALESCE(NEW.title, '') || ' ' || COALESCE(NEW.content, ''));
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trigger_update_content_tsv
    BEFORE INSERT OR UPDATE ON documents
    FOR EACH ROW
    EXECUTE FUNCTION update_content_tsv();

-- GIN indeksi (Full-Text Search performansı için)
CREATE INDEX IF NOT EXISTS idx_documents_tsv ON documents USING GIN(content_tsv);

-- Trigram indeksi (benzerlik araması için)
CREATE INDEX IF NOT EXISTS idx_documents_content_trgm ON documents USING GIN(content gin_trgm_ops);

-- Sorgu logları tablosu
CREATE TABLE IF NOT EXISTS query_logs (
    id SERIAL PRIMARY KEY,
    query_text TEXT NOT NULL,
    system_type VARCHAR(10) NOT NULL, -- 'fts' veya 'rag'
    response_text TEXT,
    response_time_ms FLOAT,
    cpu_usage_percent FLOAT,
    ram_usage_mb FLOAT,
    vram_usage_mb FLOAT,
    concurrent_users INT DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Benchmark sonuçları tablosu
CREATE TABLE IF NOT EXISTS benchmark_results (
    id SERIAL PRIMARY KEY,
    test_name VARCHAR(200) NOT NULL,
    system_type VARCHAR(10) NOT NULL,
    concurrent_users INT,
    total_queries INT,
    avg_response_time_ms FLOAT,
    p50_response_time_ms FLOAT,
    p95_response_time_ms FLOAT,
    p99_response_time_ms FLOAT,
    throughput_qps FLOAT,
    avg_cpu_percent FLOAT,
    avg_ram_mb FLOAT,
    avg_vram_mb FLOAT,
    avg_accuracy_score FLOAT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

RAISE NOTICE 'Veritabanı başarıyla oluşturuldu!';
