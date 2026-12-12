"""Beton UI: запуск и выгрузка модели Strata из браузера, плюс простой чат.

Только стандартная библиотека. Код Strata не меняется: serve/server.py запускается
отдельным процессом, интерфейс общается с ним по его HTTP API.

    python beton_ui.py --open          # http://127.0.0.1:8770
    STRATA_DIR     папка terminal проекта Strata (по умолчанию ../terminal или ../strata/terminal)
    STRATA_UI_MOCK 1 добавляет профиль с тестовым движком без GPU
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from sysmon import SystemMonitor

ROOT = Path(__file__).resolve().parent
# In the beton repository terminal/ is next to this folder; a standalone copy looks for ../strata/terminal.
_NEAR = ROOT.parent / "terminal"
STRATA = Path(os.environ.get("STRATA_DIR") or (_NEAR if (_NEAR / "serve").is_dir() else ROOT.parent / "strata" / "terminal"))
SERVER_PY = STRATA / "serve" / "server.py"
VENV_PY = STRATA / ".venv" / "Scripts" / "python.exe"
SERVER_LOG = ROOT / "logs" / "server.log"
DEFAULT_PROFILE = "strata-iq2_xs.json"
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/logo.svg": ("logo.svg", "image/svg+xml"),
}
# системный прокси не должен перехватывать запросы к 127.0.0.1
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class Refused(Exception):
    def __init__(self, code: int, message: str, **extra):
        super().__init__(message)
        self.code, self.extra = code, extra


# ---------------------------------------------------------------- профили запуска

def _arg(args: list, name: str):
    try:
        return args[args.index(name) + 1]
    except (ValueError, IndexError):
        return None


def load_profiles() -> dict:
    """Каждый strata*.json с "exe" и "args" в папке Strata — профиль запуска."""
    profiles = {}
    for path in sorted(STRATA.glob("strata*.json"), key=lambda p: (p.name != DEFAULT_PROFILE, p.name)):
        try:
            cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(cfg, dict) or not cfg.get("exe") or not isinstance(cfg.get("args"), list):
            continue
        args = cfg["args"]
        needed = [cfg["exe"]] + [_arg(args, n) for n in ("--pack", "--native", "--ple-gguf")]
        profiles[path.name] = {
            "id": path.name,
            "model": cfg.get("model_name") or path.stem,
            "port": int(cfg.get("port") or 8080),
            "context": _arg(args, "--max-context"),
            "kv": _arg(args, "--kv"),
            "weights": _arg(args, "--native") or _arg(args, "--pack"),
            "missing": [p for p in needed if p and not (STRATA / p).exists()],
            "log": cfg.get("log"),
            "command": ["--engine", "strata", "--config", str(path)],
        }
    if os.environ.get("STRATA_UI_MOCK") == "1":
        profiles["mock"] = {"id": "mock", "model": "тестовый движок (без GPU)", "port": 8771, "context": None,
                            "kv": None, "weights": None, "missing": [], "log": None,
                            "command": ["--engine", "mock"]}
    return profiles


# ---------------------------------------------------------------- связь с сервером Strata

def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def call(port: int, path: str, body: dict | None = None, timeout: float = 5.0):
    """(код, JSON) или None, если ответа нет. body не None -> POST."""
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        try:
            with OPENER.open(req, timeout=timeout) as r:
                code, raw = r.status, r.read()
        except urllib.error.HTTPError as e:
            code, raw = e.code, e.read()
    except OSError:
        return None
    try:
        data = json.loads(raw or b"{}")
    except ValueError:
        data = {}
    return code, data if isinstance(data, dict) else {}


def probe(port: int):
    """None — порт свободен; {"foreign": True} — чужая программа; иначе ответ /health сервера Strata."""
    if not port_open(port):
        return None
    r = call(port, "/health")
    if r and r[1].get("service") == "strata":
        return r[1]
    return {"foreign": True}


def tail(path: Path, lines: int = 120) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 64 * 1024))
            data = f.read()
    except OSError:
        return ""
    return "\n".join(data.decode("utf-8", "replace").splitlines()[-lines:])


def kill_tree(proc: subprocess.Popen) -> None:
    """Останавливает запущенный нами сервер вместе с его strata.exe."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        proc.terminate()
    proc.wait(timeout=60)


# ---------------------------------------------------------------- управление моделью

class Manager:
    def __init__(self):
        self.lock = threading.Lock()         # запуск и выгрузка по одному
        self.proc: subprocess.Popen | None = None
        self.profile: dict | None = None     # с чем запущен self.proc
        self.started_at = 0.0
        self.loading = False                 # наш POST /load ещё выполняется
        self.stopping = False
        self.error: str | None = None

    def owned(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def target(self, selected: str | None) -> dict:
        """Профиль, о котором идёт речь: запущенный нами, иначе выбранный в интерфейсе."""
        if self.owned():
            return self.profile
        profiles = load_profiles()
        if not profiles:
            raise Refused(500, f"В {STRATA} нет ни одного профиля strata*.json")
        return profiles.get(selected) or next(iter(profiles.values()))

    def status(self, selected: str | None) -> dict:
        profile = self.target(selected)
        owned = self.owned()
        health = probe(profile["port"])
        out = {"profile": profile["id"], "port": profile["port"], "model": profile["model"], "owned": owned,
               "context": None, "busy": False, "tps": None, "queued": 0, "phase": None,
               "elapsed": None, "error": self.error}
        if health and health.get("foreign"):
            state = "port_busy"
        elif health:
            out.update(model=health.get("model"), context=health.get("max_context"))
            if health.get("loaded"):
                state = "ready"
                r = call(profile["port"], "/status")
                if r and r[0] == 200:
                    out.update(busy=bool(r[1].get("busy")), tps=r[1].get("tokens_per_s"),
                               queued=r[1].get("queued") or 0, phase=r[1].get("phase"))
            else:
                state = "loading" if self.loading else "unloaded"
        elif owned:
            state = "starting"
        elif self.proc is not None and self.proc.returncode != 0:
            state = "error"
            out["error"] = self.error or f"Сервер завершился с кодом {self.proc.returncode}. Подробности в журнале."
        else:
            state = "stopped"
        if state in ("starting", "loading"):
            out["elapsed"] = int(time.time() - self.started_at)
        out["state"] = "stopping" if self.stopping else state
        return out

    def start(self, selected: str) -> dict:
        profile = load_profiles().get(selected)
        if not profile:
            raise Refused(404, "Такого профиля нет")
        with self.lock:
            if self.owned() and self.profile["id"] != profile["id"]:
                raise Refused(409, "Сначала выгрузите запущенную модель")
            health = probe(profile["port"])
            if health is not None:
                if health.get("foreign"):
                    raise Refused(409, f"Порт {profile['port']} занят другой программой")
                if health.get("loaded") or self.loading:
                    raise Refused(409, "Модель уже запущена")
                self._load_in_background(profile["port"])
                return {"message": "Загружаю модель в уже работающий сервер"}
            if self.owned():
                raise Refused(409, "Модель уже загружается")
            if profile["missing"]:
                raise Refused(409, "Не найдены файлы: " + ", ".join(profile["missing"]))
            python = str(VENV_PY) if VENV_PY.exists() else sys.executable
            SERVER_LOG.parent.mkdir(exist_ok=True)
            with open(SERVER_LOG, "wb") as log:
                self.proc = subprocess.Popen(
                    [python, str(SERVER_PY), *profile["command"],
                     "--port", str(profile["port"]), "--host", "127.0.0.1"],
                    cwd=STRATA, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
                )
            self.profile, self.started_at, self.error = profile, time.time(), None
        return {"message": "Запускаю модель"}

    def _load_in_background(self, port: int) -> None:
        self.loading, self.started_at, self.error = True, time.time(), None

        def run():
            try:
                r = call(port, "/load", {}, timeout=1800)
                if not r or r[0] != 200:
                    detail = r[1].get("error", {}).get("message") if r else "нет ответа"
                    self.error = f"Не удалось загрузить модель: {detail}"
            finally:
                self.loading = False

        threading.Thread(target=run, daemon=True).start()

    def stop(self, selected: str | None, force: bool = False) -> dict:
        with self.lock:
            profile = self.target(selected)
            owned = self.owned()
            health = probe(profile["port"])
            strata = bool(health) and not health.get("foreign")
            if not owned and not strata:
                raise Refused(409, "Выгружать нечего: модель не запущена")
            self.stopping = True
            try:
                if strata and health.get("loaded"):
                    # сначала просим движок выйти штатно, потом останавливаем процесс сервера
                    r = call(profile["port"], "/unload", {}, timeout=120)
                    busy = bool(r) and r[1].get("status") == "busy"
                    if busy and not (force and owned):
                        raise Refused(409, "Модель сейчас отвечает на запрос", busy=True, can_force=owned)
                    if not owned and (not r or r[1].get("status") not in ("unloaded", "not loaded")):
                        detail = (r[1].get("error", {}).get("message") or r[1].get("status")) if r else "нет ответа"
                        raise Refused(502, f"Сервер не выгрузил модель: {detail}")
                if owned:
                    kill_tree(self.proc)
                    self.proc, self.profile, self.error = None, None, None
                    return {"message": "Модель выгружена, сервер остановлен"}
                return {"message": "Модель выгружена. Сервер запущен не отсюда: он продолжает работать "
                                   "и загрузит модель снова при следующем запросе."}
            finally:
                self.stopping = False

    def logs(self, selected: str | None) -> dict:
        profile = self.target(selected)
        engine = profile.get("log")
        return {"server": tail(SERVER_LOG) if self.proc is not None else "",
                "engine": tail(STRATA / engine) if engine else ""}

    def shutdown(self) -> None:
        if self.owned():
            print("Останавливаю модель...", flush=True)
            kill_tree(self.proc)


MANAGER = Manager()
MONITOR = SystemMonitor(STRATA)


# ---------------------------------------------------------------- HTTP интерфейса

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, data: dict) -> None:
        self._send(code, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _local_only(self) -> bool:
        """Чужие сайты не должны управлять моделью (CSRF, DNS rebinding)."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in hosts and (not origin or origin in {f"http://{h}" for h in hosts}):
            return True
        self._json(403, {"error": "Запрос разрешён только со своей страницы"})
        return False

    def do_GET(self):
        if not self._local_only():
            return
        url = urlsplit(self.path)
        selected = parse_qs(url.query).get("profile", [None])[0]
        try:
            if url.path in STATIC:
                name, content_type = STATIC[url.path]
                self._send(200, (ROOT / "static" / name).read_bytes(), content_type)
            elif url.path == "/api/profiles":
                keys = ("id", "model", "port", "context", "kv", "weights", "missing")
                self._json(200, {"profiles": [{k: p[k] for k in keys} for p in load_profiles().values()]})
            elif url.path == "/api/status":
                self._json(200, MANAGER.status(selected))
            elif url.path == "/api/system":
                self._json(200, MONITOR.sample())
            elif url.path == "/api/logs":
                self._json(200, MANAGER.logs(selected))
            else:
                self._json(404, {"error": "Не найдено"})
        except Refused as e:
            self._json(e.code, {"error": str(e), **e.extra})

    def do_POST(self):
        if not self._local_only():
            return
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            self._json(415, {"error": "Нужен application/json"})
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.path == "/api/start":
                self._json(200, MANAGER.start(body.get("profile")))
            elif self.path == "/api/stop":
                self._json(200, MANAGER.stop(body.get("profile"), force=body.get("force") is True))
            elif self.path == "/api/chat":
                self._chat(body)
            else:
                self._json(404, {"error": "Не найдено"})
        except Refused as e:
            self._json(e.code, {"error": str(e), **e.extra})
        except ValueError:
            self._json(400, {"error": "Неверный JSON"})

    def _chat(self, body: dict) -> None:
        """Пересылает поток /v1/chat/completions. Обрыв со стороны браузера отменяет генерацию."""
        profile = MANAGER.target(body.get("profile"))
        payload = {"messages": body.get("messages"), "stream": True, "stream_options": {"include_usage": True}}
        if body.get("think") is False:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(f"http://127.0.0.1:{profile['port']}/v1/chat/completions",
                                     data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        try:
            upstream = OPENER.open(req, timeout=3600)
        except urllib.error.HTTPError as e:
            self._send(e.code, e.read(), "application/json; charset=utf-8")
            return
        except OSError:
            raise Refused(503, "Модель не запущена") from None
        with upstream:
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                while chunk := upstream.read1(65536):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except OSError:
                pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # на Windows SO_REUSEADDR позволил бы запустить второй интерфейс на том же порту
    allow_reuse_address = os.name != "nt"


def main() -> int:
    ap = argparse.ArgumentParser(description="Beton UI")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--open", action="store_true", help="открыть страницу в браузере")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}/"
    if not SERVER_PY.exists():
        print(f"Не найден {SERVER_PY}. Укажите папку Strata в переменной STRATA_DIR.")
        return 1
    try:
        httpd = Server(("127.0.0.1", a.port), Handler)
    except OSError:
        print(f"Порт {a.port} занят — интерфейс, вероятно, уже запущен: {url}")
        if a.open:
            webbrowser.open(url)
        return 1
    print(f"Интерфейс: {url}\nЗакрытие этого окна остановит модель, запущенную из интерфейса.", flush=True)
    if a.open:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        MANAGER.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
