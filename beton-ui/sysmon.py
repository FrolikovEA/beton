"""Показания системы для панели мониторинга.

Видеокарта читается кодом самой Strata (serve/telemetry.py, на Windows с AMD это
драйверная библиотека ADL), процессор, память и диск — через psutil из её .venv.
Замер делается только когда страница его просит: без открытой панели нагрузки нет.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None

ENGINE_NAMES = {"strata.exe", "strata"}


class SystemMonitor:
    def __init__(self, strata_dir: Path):
        self.strata_dir = strata_dir
        self.lock = threading.Lock()
        self.last: dict = {}
        self.at = 0.0
        self.gpu = None
        self.gpu_tried = False
        self.disk_prev = None
        self.cpu_prev = None
        if psutil:
            self._cpu()                            # точка отсчёта для первого замера

    def _gpu_reader(self):
        if not self.gpu_tried:
            self.gpu_tried = True
            try:
                sys.path.insert(0, str(self.strata_dir))
                from serve import telemetry

                reader = telemetry.monitor_reader(0, True)
                self.gpu = reader if reader.ok() else None
            except Exception as e:                  # датчики не должны ронять интерфейс
                print(f"Датчики видеокарты недоступны: {e}", flush=True)
        return self.gpu

    def _cpu(self):
        """Загрузка процессора с прошлого замера, %. psutil.cpu_percent не годится: он помнит прошлый
        вызов отдельно для каждого потока, а каждый запрос обслуживает новый поток и получал бы 0."""
        t = psutil.cpu_times()
        busy, total = t.user + t.system, t.user + t.system + t.idle
        prev, self.cpu_prev = self.cpu_prev, (busy, total)
        if prev is None or total <= prev[1]:
            return None
        return 100 * (busy - prev[0]) / (total - prev[1])

    def _disk(self):
        """(чтение, запись) МБ/с с прошлого замера."""
        counters = psutil.disk_io_counters()
        if counters is None:
            return None, None
        now = time.monotonic()
        prev, self.disk_prev = self.disk_prev, (now, counters.read_bytes, counters.write_bytes)
        if prev is None or now <= prev[0]:
            return None, None
        dt = now - prev[0]
        return (counters.read_bytes - prev[1]) / dt / 2**20, (counters.write_bytes - prev[2]) / dt / 2**20

    def _engine_ram(self):
        """Память процессов движка — сколько RAM занимает сама модель."""
        total = 0
        for p in psutil.process_iter(["name", "memory_info"]):
            if (p.info["name"] or "").lower() in ENGINE_NAMES and p.info["memory_info"]:
                total += p.info["memory_info"].rss
        return total or None

    def sample(self) -> dict:
        with self.lock:
            if time.monotonic() - self.at < 0.8:    # несколько вкладок — один замер
                return self.last
            out: dict = {}
            gpu = self._gpu_reader()
            if gpu:
                try:
                    r = gpu.read()
                    out.update(gpu_name=gpu.name(), gpu=r.get("util"), temp=r.get("temp"), power=r.get("power"),
                               vram_used=r.get("mem_used"), vram_total=r.get("mem_total"))
                except Exception:
                    pass
            if psutil:
                try:
                    memory = psutil.virtual_memory()
                    out.update(cpu=self._cpu(), threads=psutil.cpu_count(),
                               ram_used=memory.total - memory.available, ram_total=memory.total,
                               model_ram=self._engine_ram())
                    out["disk_read"], out["disk_write"] = self._disk()
                except (OSError, RuntimeError, psutil.Error):
                    pass
            self.last, self.at = out, time.monotonic()
            return out
