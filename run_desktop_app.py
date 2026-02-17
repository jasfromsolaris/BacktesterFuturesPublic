#!/usr/bin/env python3
"""
BananaAlgo Backtester — Standalone Desktop App
Runs the web app in a native window (no browser).
"""
import os
import sys
import threading
import time
import urllib.request

# Start server before importing app (to avoid loading heavy deps in main thread)
PORT = int(os.environ.get("PORT", "8000"))
HOST = "127.0.0.1"
URL = f"http://{HOST}:{PORT}"


def _run_server():
    import uvicorn
    uvicorn.run("app:app", host=HOST, port=PORT, log_level="warning")


def _wait_for_server(timeout=30):
    for _ in range(timeout * 10):
        try:
            urllib.request.urlopen(URL, timeout=1)
            return True
        except OSError:
            time.sleep(0.1)
    return False


def main():
    # Start server in background
    server = threading.Thread(target=_run_server, daemon=True)
    server.start()

    # Wait for server to be ready
    if not _wait_for_server():
        print("Failed to start server", file=sys.stderr)
        sys.exit(1)

    # Open desktop window
    import webview

    window = webview.create_window(
        title="BananaAlgo Backtester",
        url=URL,
        width=1400,
        height=900,
        min_size=(900, 600),
        resizable=True,
    )

    webview.start()
    # Window closed — server thread exits when process ends


if __name__ == "__main__":
    main()
