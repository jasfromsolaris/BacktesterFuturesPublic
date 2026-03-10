#!/usr/bin/env python3
"""
BananaAlgo — Standalone Desktop App (Qt / PySide6)
Runs the web app in a native frameless window with native resize.
"""
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

# Load .env from this script's directory so SUPABASE_JWT_SECRET etc. are set before app runs
try:
    from dotenv import load_dotenv
    _script_dir = Path(__file__).resolve().parent
    load_dotenv(_script_dir / ".env")
except Exception:
    pass


def _webview_storage_path():
    """Persistent folder for webview storage (theme, API keys, chat history). Survives app updates."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "webview_data"
    return Path(__file__).resolve().parent / "webview_data"


# Fix path for PyInstaller bundles and for any launch from a different cwd
_script_dir = Path(__file__).resolve().parent
if hasattr(sys, "_MEIPASS"):
    sys.path.insert(0, sys._MEIPASS)
    if hasattr(sys, "frozen"):
        exe_dir = Path(sys.executable).resolve().parent
        sys.path.insert(0, str(exe_dir))
        # Always use exe directory as cwd so the app works regardless of launch folder (e.g. after update)
        try:
            os.chdir(exe_dir)
        except OSError:
            pass
else:
    # Non-frozen: ensure app can be imported even when cwd is not the project root
    if str(_script_dir) not in sys.path:
        sys.path.insert(0, str(_script_dir))

# Import app at module level so the frozen exe always has it (PyInstaller traces and bundles it)
import app

PORT = int(os.environ.get("PORT", "8000"))
HOST = "127.0.0.1"
URL = f"http://{HOST}:{PORT}"


def _run_server():
    import uvicorn
    os.environ["ENVIRONMENT"] = "production"
    os.environ["SUPABASE_URL"] = "https://gvxjvbxrblhmheewweqk.supabase.co"
    os.environ["SUPABASE_ANON_KEY"] = "sb_publishable_MGAChMAH7l_2zC-XsYHnuA_2lUXgBhO"
    app_instance = app.app
    config = uvicorn.Config(app_instance, host=HOST, port=PORT, log_level="error", reload=False)
    server = uvicorn.Server(config)
    server.run()


def _wait_for_server(timeout=60):
    for i in range(timeout * 10):
        try:
            urllib.request.urlopen(URL, timeout=1)
            return True
        except (OSError, urllib.error.URLError):
            time.sleep(0.1)
    return False


def _wait_for_data_ready(timeout=120, progress_callback=None):
    import json
    for i in range(timeout * 10):
        try:
            response = urllib.request.urlopen(f"{URL}/api/loading-status", timeout=1)
            data = json.loads(response.read().decode())
            if data.get("ready"):
                if progress_callback:
                    progress_callback(100, "Ready!")
                return True
            if progress_callback:
                if data.get("loading"):
                    progress = 10 + min(80, (i / (timeout * 10)) * 80)
                    status = "Loading data..."
                    if i > 50:
                        status = "Converting data to arrays..."
                    if i > 150:
                        status = "Compiling JIT kernels..."
                    if i > 250:
                        status = "Initializing..."
                    progress_callback(int(progress), status)
                else:
                    progress_callback(95, "Finalizing...")
        except (OSError, urllib.error.URLError, json.JSONDecodeError):
            pass
        time.sleep(0.1)
    return False


def _check_and_apply_updates():
    try:
        from updater import (
            check_for_updates,
            apply_updates,
            apply_bundled_update,
            get_latest_release_from_github,
            IS_BUNDLED,
        )
        time.sleep(2)
        print("[UPDATE CHECK] Starting update check...")
        has_update, local, remote, error = check_for_updates()
        if error:
            print(f"[UPDATE CHECK] Update check failed: {error}")
            return False
        if has_update:
            print(f"[UPDATE CHECK] Update available: {local} -> {remote}")
            if IS_BUNDLED:
                _tag, download_url, _ = get_latest_release_from_github()
                if download_url:
                    print("[UPDATE CHECK] Downloading and applying update...")
                    success, message = apply_bundled_update(download_url)
                    if success:
                        print(f"[UPDATE CHECK] ✓ {message}")
                        os._exit(0)
                    else:
                        print(f"[UPDATE CHECK] ✗ Auto-update failed: {message}")
                return False
            success, message, new_commit = apply_updates()
            if success:
                print(f"[UPDATE CHECK] ✓ {message}")
            else:
                print(f"[UPDATE CHECK] ✗ {message}")
            return success
        print(f"[UPDATE CHECK] Already up to date (version: {local})")
    except ImportError:
        pass
    except Exception as e:
        print(f"[UPDATE CHECK] Error: {e}")
    return False


# ---------------------------------------------------------------------------
# Qt desktop window and bridge
# ---------------------------------------------------------------------------

def _inject_bridge_script():
    """JS that defines window.pywebview.api so existing injected UI (title bar, etc.) works."""
    return r"""
    (function() {
        function nav(u) { window.location = u; }
        window.pywebview = {
            api: {
                minimize: function() { nav('bananaalgo://minimize'); },
                close: function() { nav('bananaalgo://close'); },
                get_size: function() {
                    return new Promise(function(resolve) {
                        window.__bananaalgo_size_resolve__ = resolve;
                        nav('bananaalgo://get_size');
                    });
                },
                resize: function(w, h) { nav('bananaalgo://resize?w=' + w + '&h=' + h); },
                startSystemMove: function() { nav('bananaalgo://start_move'); }
            }
        };
    })();
    """


def _inject_frameless_ui():
    """Frameless title bar (drag + minimize/close). No resize handles – Qt handles resize natively."""
    return r"""
    (function() {
        var style = document.createElement('style');
        style.textContent = `
            .plotly-chart, .plotly-chart *, #trade-chart, #trade-chart *, .js-plotly-plot, .js-plotly-plot *,
            .plotly .modebar, button, input, select, textarea, [role="button"], [onclick],
            .cursor-pointer, .cursor-grab, .cursor-grabbing, table, tr, td, th, a, .nav-link {
                -webkit-app-region: no-drag !important;
            }
            header { -webkit-app-region: drag; }
            .window-controls { -webkit-app-region: no-drag !important; display: flex; gap: 0; align-items: center; }
            .window-btn { width: 46px; height: 32px; display: flex; align-items: center; justify-content: center;
                cursor: pointer; border: none; background: transparent; color: #94a3b8; transition: all 0.2s;
                -webkit-app-region: no-drag !important; }
            .window-btn:hover { background: rgba(255,255,255,0.1); color: #e2e8f0; }
            .window-btn.close:hover { background: #ef4444; color: white; }
            .window-btn svg { width: 12px; height: 12px; }
        `;
        document.head.appendChild(style);
        function addControls() {
            document.querySelectorAll('header').forEach(function(header) {
                if (header.querySelector('.window-controls')) return;
                var c = document.createElement('div');
                c.className = 'window-controls';
                c.innerHTML = '<button class="window-btn minimize" title="Minimize"><svg viewBox="0 0 12 12" fill="currentColor"><rect x="0" y="5" width="12" height="1"/></svg></button>' +
                    '<button class="window-btn close" title="Close"><svg viewBox="0 0 12 12" fill="currentColor"><path d="M1 1 L11 11 M11 1 L1 11" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg></button>';
                c.querySelector('.minimize').onclick = function() { try { window.pywebview.api.minimize(); } catch(e) {} };
                c.querySelector('.close').onclick = function() { try { window.pywebview.api.close(); } catch(e) {} };
                header.appendChild(c);
            });
        }
        function setupDrag() {
            document.querySelectorAll('header').forEach(function(header) {
                header.addEventListener('mousedown', function(e) {
                    if (e.target.closest('.window-controls')) return;
                    try { window.pywebview.api.startSystemMove(); } catch(err) {}
                });
            });
        }
        addControls();
        setupDrag();
        setInterval(addControls, 1000);
    })();
    """


def _handle_bananaalgo_url(main_window, url):
    """Handle bananaalgo:// URLs; return True if handled."""
    import webbrowser
    from urllib.parse import parse_qs, unquote
    s = url.toString() if hasattr(url, "toString") else str(url)
    if not s.startswith("bananaalgo://"):
        return False
    if "minimize" in s:
        main_window.showMinimized()
    elif "close" in s:
        main_window.close()
    elif "get_size" in s:
        w = max(320, main_window.width())
        h = max(240, main_window.height())
        main_window.run_js_callback("__bananaalgo_size_resolve__", w, h)
    elif "resize" in s:
        try:
            qs = url.query() if hasattr(url, "query") else ""
            q = parse_qs(str(qs) if qs else "")
            w = max(320, int(q.get("w", [800])[0]))
            h = max(240, int(q.get("h", [600])[0]))
            main_window.resize(w, h)
        except (ValueError, IndexError, TypeError, AttributeError):
            pass
    elif "start_move" in s:
        main_window.start_system_move()
    elif "open_external" in s:
        try:
            qs = url.query() if hasattr(url, "query") else ""
            q = parse_qs(str(qs) if qs else "")
            raw = (q.get("url") or [""])[0]
            if raw:
                webbrowser.open(unquote(raw))
        except Exception:
            pass
        return True
    return True


def _create_web_page(profile, main_window_ref, parent=None):
    from PySide6.QtWebEngineCore import QWebEnginePage

    class _Page(QWebEnginePage):
        def __init__(self, profile, mw, parent=None):
            super().__init__(profile, parent)
            self._main_window = mw

        def acceptNavigationRequest(self, url, request_type, is_main_frame):
            if is_main_frame:
                s = url.toString()
                if s.startswith("bananaalgo://"):
                    if _handle_bananaalgo_url(self._main_window, url):
                        return False
            return super().acceptNavigationRequest(url, request_type, is_main_frame)

    return _Page(profile, main_window_ref, parent)


class MainWindow:
    """Frameless window with QWebEngineView; native resize via edges + size grip."""

    def __init__(self, app, storage_path):
        from PySide6.QtWidgets import QMainWindow, QWidget, QSizeGrip
        from PySide6.QtCore import Qt, QRect
        from PySide6.QtWebEngineCore import QWebEngineProfile
        from PySide6.QtWebEngineWidgets import QWebEngineView

        self._app = app
        self._storage_path = Path(storage_path)
        self._storage_path.mkdir(parents=True, exist_ok=True)

        self._win = QMainWindow()
        self._win.setWindowTitle("BananaAlgo")
        self._win.setWindowFlags(
            Qt.Window
            | Qt.FramelessWindowHint
        )
        self._win.setMinimumSize(320, 240)
        self._win.resize(1400, 900)

        profile = QWebEngineProfile("BananaAlgo", self._win)
        profile.setPersistentStoragePath(str(self._storage_path))
        # No HTTP cache so HTML/CSS/JS updates are always visible (avoids stale Settings, etc.)
        profile.setHttpCacheType(QWebEngineProfile.HttpCacheType.NoCache)

        self._page = _create_web_page(profile, self, self._win)
        self._view = QWebEngineView()
        self._view.setPage(self._page)
        self._grip = QSizeGrip(self._win)

        class CentralWithGrip(QWidget):
            def __init__(inner_self, view, grip):
                super().__init__()
                inner_self._view = view
                inner_self._grip = grip
                view.setParent(inner_self)
                grip.setParent(inner_self)

            def resizeEvent(inner_self, event):
                super().resizeEvent(event)
                w, h = inner_self.width(), inner_self.height()
                inner_self._view.setGeometry(0, 0, w, h)
                inner_self._grip.setGeometry(w - 16, h - 16, 16, 16)

        central = CentralWithGrip(self._view, self._grip)
        self._win.setCentralWidget(central)

    def run_js_callback(self, name, *args):
        from PySide6.QtCore import QUrl
        arg_str = ",".join(str(a) for a in args)
        self._page.runJavaScript(
            f"if (typeof window.{name} === 'function') window.{name}({arg_str});"
        )

    def start_system_move(self):
        win = self._win.windowHandle()
        if win and hasattr(win, "startSystemMove"):
            win.startSystemMove()

    def showMinimized(self):
        self._win.showMinimized()

    def close(self):
        self._win.close()

    def resize(self, w, h):
        self._win.resize(int(w), int(h))

    def width(self):
        return self._win.width()

    def height(self):
        return self._win.height()

    def load(self, url):
        from PySide6.QtCore import QUrl
        self._view.setUrl(QUrl(url))

    def runJavaScript(self, script):
        self._page.runJavaScript(script)

    def show(self):
        self._win.show()

    def set_title(self, title):
        self._win.setWindowTitle(title)


def main():
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QUrl, Qt, QTimer, QObject, Signal
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWebEngineCore import QWebEngineProfile

    threading.Thread(target=_check_and_apply_updates, daemon=True).start()
    server_thread = threading.Thread(target=_run_server, daemon=True)
    server_thread.start()

    if not _wait_for_server(timeout=10):
        print("Failed to start server")
        sys.exit(1)

    app = QApplication(sys.argv)
    app.setApplicationName("BananaAlgo")

    storage = _webview_storage_path()
    storage.mkdir(parents=True, exist_ok=True)

    # Splash: show immediately so it can paint (event loop will run)
    splash_view = None
    splash_win = None
    try:
        from PySide6.QtWidgets import QMainWindow
        splash_view = QWebEngineView()
        splash_view.setUrl(QUrl(f"{URL}/static/splash.html"))
        splash_win = QMainWindow()
        splash_win.setWindowTitle("Loading...")
        splash_win.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        splash_win.setFixedSize(800, 213)
        splash_win.setCentralWidget(splash_view)
        splash_win.show()
        app.processEvents()
    except Exception:
        splash_win = None
        splash_view = None

    data_ready = {"ok": False}
    main_win_ref = {"ref": None}

    # Bridges so worker thread can trigger main-thread work (QTimer.singleShot from worker doesn't run on main thread)
    class DataReadyBridge(QObject):
        ready = Signal()

    class ProgressBridge(QObject):
        progress_updated = Signal(int, str)
        failed = Signal()

    bridge = DataReadyBridge()
    progress_bridge = ProgressBridge()

    def update_splash_ui(pct, msg):
        if splash_view and splash_win:
            try:
                safe = msg.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n")
                splash_view.page().runJavaScript(
                    f"if (typeof window.updateLoaderStatus === 'function') window.updateLoaderStatus('{safe}', {pct}, '');"
                )
            except Exception:
                pass

    def on_progress(pct, msg):
        progress_bridge.progress_updated.emit(pct, msg)

    def on_load_failed():
        update_splash_ui(0, "Failed to load data")
        QTimer.singleShot(3000, app.quit)

    def on_data_ready():
        if not data_ready["ok"]:
            return
        data_ready["ok"] = False  # run only once
        try:
            main_win = MainWindow(app, storage)
            main_win_ref["ref"] = main_win
            main_win.set_title("BananaAlgo")

            def _on_close_event(event):
                event.accept()
                os._exit(0)
            main_win._win.closeEvent = lambda e: _on_close_event(e)

            # Show main window first so it's visible before we close splash
            main_win.show()
            main_win._win.raise_()
            main_win._win.activateWindow()
            app.processEvents()

            if splash_win:
                splash_win.close()
            app.processEvents()

            cache_bust = int(time.time() * 1000)
            main_url = f"{URL}/?t={cache_bust}&nocache=1"
            main_win.load(main_url)

            def inject_after_load(ok):
                if not ok:
                    return
                main_win.runJavaScript(_inject_bridge_script())
                main_win.runJavaScript(_inject_frameless_ui())

            main_win._page.loadFinished.connect(inject_after_load)

            if sys.platform == "win32":
                try:
                    import ctypes
                    ctypes.windll.user32.ShowWindow(
                        ctypes.windll.kernel32.GetConsoleWindow(), 0
                    )
                except Exception:
                    pass
        except Exception as e:
            import traceback
            print("Failed to open main window:", e)
            traceback.print_exc()
            if splash_win:
                splash_win.close()
            app.quit()

    # QueuedConnection so signals emitted from worker thread run slots on main thread
    bridge.ready.connect(on_data_ready, Qt.ConnectionType.QueuedConnection)
    progress_bridge.progress_updated.connect(update_splash_ui, Qt.ConnectionType.QueuedConnection)
    progress_bridge.failed.connect(on_load_failed, Qt.ConnectionType.QueuedConnection)

    def wait_in_thread():
        ok = _wait_for_data_ready(progress_callback=on_progress)
        data_ready["ok"] = ok
        if not ok:
            progress_bridge.failed.emit()
            return
        bridge.ready.emit()

    # Start waiting for data in background so event loop keeps running and splash can load
    def start_wait():
        threading.Thread(target=wait_in_thread, daemon=True).start()

    QTimer.singleShot(300, start_wait)

    sys.exit(app.exec())


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        err = f"Error starting BananaAlgo:\n\n{str(e)}\n\n{traceback.format_exc()}"
        if sys.platform == "win32":
            try:
                import ctypes
                ctypes.windll.user32.MessageBoxW(0, err, "BananaAlgo Error", 0x10)
            except Exception:
                print(err)
        else:
            print(err)
        sys.exit(1)
