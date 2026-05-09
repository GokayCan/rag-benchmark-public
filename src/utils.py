"""
Yardımcı fonksiyonlar ve ortak araçlar.
"""

import time
import yaml
import psutil
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

try:
    import pynvml
    pynvml.nvmlInit()
    GPU_AVAILABLE = True
except Exception:
    GPU_AVAILABLE = False


PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


def load_config() -> dict:
    """Konfigürasyon dosyasını yükler."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class QueryResult:
    """Bir sorgu sonucunu temsil eder."""
    query: str
    response: str
    response_time_ms: float
    cpu_percent: float
    ram_usage_mb: float
    vram_usage_mb: float = 0.0
    relevant_docs: list = field(default_factory=list)
    system_type: str = ""


class ResourceMonitor:
    """Sistem kaynak kullanımını izler."""

    def __init__(self):
        self.process = psutil.Process()

    def get_cpu_percent(self) -> float:
        """Anlık CPU kullanım yüzdesini döndürür."""
        return psutil.cpu_percent(interval=None)

    def get_ram_usage_mb(self) -> float:
        """Anlık RAM kullanımını MB cinsinden döndürür."""
        return self.process.memory_info().rss / (1024 * 1024)

    def get_vram_usage_mb(self) -> float:
        """Anlık VRAM kullanımını MB cinsinden döndürür."""
        if not GPU_AVAILABLE:
            return 0.0
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return info.used / (1024 * 1024)
        except Exception:
            return 0.0

    def snapshot(self) -> dict:
        """Anlık kaynak kullanım görüntüsü alır."""
        return {
            "cpu_percent": self.get_cpu_percent(),
            "ram_usage_mb": self.get_ram_usage_mb(),
            "vram_usage_mb": self.get_vram_usage_mb(),
            "timestamp": time.time()
        }


class Timer:
    """Bağlam yöneticisi olarak kullanılabilen zamanlayıcı (sync ve async destekli)."""

    def __init__(self):
        self.start_time = 0
        self.end_time = 0
        self.elapsed_ms = 0

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.end_time = time.perf_counter()
        self.elapsed_ms = (self.end_time - self.start_time) * 1000

    async def __aenter__(self):
        self.start_time = time.perf_counter()
        return self

    async def __aexit__(self, *args):
        self.end_time = time.perf_counter()
        self.elapsed_ms = (self.end_time - self.start_time) * 1000
