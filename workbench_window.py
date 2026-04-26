from __future__ import annotations

import argparse
import atexit
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

try:
    import webview
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "缺少 pywebview，无法打开独立窗口。请先安装 process_exr/requirements.txt。"
    ) from exc


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch process_exr workbench in a native window")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--python", dest="python_exe", default=sys.executable)
    return parser.parse_args()


def show_error(message: str) -> None:
    try:
        import tkinter
        from tkinter import messagebox

        root = tkinter.Tk()
        root.withdraw()
        messagebox.showerror("process_exr Workbench", message)
        root.destroy()
    except Exception:
        print(message, file=sys.stderr)


def wait_for_server(base_url: str, timeout_seconds: float = 20.0) -> None:
    deadline = time.time() + timeout_seconds
    health_url = f"{base_url}/api/health"
    last_error = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as response:
                if 200 <= response.status < 300:
                    return
        except urllib.error.URLError as exc:
            last_error = str(exc)
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
        time.sleep(0.5)
    raise RuntimeError(f"Workbench 服务启动超时：{last_error or health_url}")


def create_server_process(python_exe: str, host: str, port: int) -> subprocess.Popen[str]:
    creation_flags = 0
    if sys.platform.startswith("win"):
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    return subprocess.Popen(
        [
            python_exe,
            "-m",
            "uvicorn",
            "process_exr.workbench.api:app",
            "--host",
            host,
            "--port",
            str(port),
        ],
        cwd=str(WORKSPACE_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
        creationflags=creation_flags,
    )


def stop_process(process: Optional[subprocess.Popen[str]]) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()


def main() -> int:
    args = parse_args()
    base_url = f"http://{args.host}:{args.port}"
    server_process: Optional[subprocess.Popen[str]] = None

    try:
        server_process = create_server_process(args.python_exe, args.host, args.port)
        atexit.register(stop_process, server_process)
        wait_for_server(base_url)

        window = webview.create_window(
            "process_exr Workbench",
            base_url,
            width=1600,
            height=960,
            min_size=(1200, 760),
        )

        def on_closed() -> None:
            stop_process(server_process)

        window.events.closed += on_closed
        webview.start()
        return 0
    except Exception as exc:  # noqa: BLE001
        stop_process(server_process)
        show_error(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())