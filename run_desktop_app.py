#!/usr/bin/env python3
"""
BananaAlgo — Standalone Desktop App
Runs the web app in a native window (no browser).
"""
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

# Don't hide console immediately - wait until app is running successfully
# This allows us to see errors if startup fails

# Fix path for PyInstaller bundles
if hasattr(sys, '_MEIPASS'):
    # Running from PyInstaller bundle - add bundle path to sys.path
    sys.path.insert(0, sys._MEIPASS)
    # Also add the directory containing the executable (for data files, etc.)
    if hasattr(sys, 'frozen'):
        # Add the directory where the executable is located
        exe_dir = Path(sys.executable).parent
        sys.path.insert(0, str(exe_dir))


def _setup_cuda_dll_path_for_frozen():
    """
    When running as a frozen exe, Windows does not search the user's CUDA
    installation for nvvm.dll. Add the CUDA bin directory to the DLL search
    path so Numba can load nvvm.dll (required for GPU). Must run before any
    numba/cuda import.
    """
    if not getattr(sys, "frozen", False):
        return
    if sys.platform != "win32":
        return
    if not hasattr(os, "add_dll_directory"):  # Python < 3.8
        return
    candidates = []
    # CUDA_PATH may be root (e.g. .../CUDA) or versioned (e.g. .../CUDA/v12.6)
    cuda_path_env = os.environ.get("CUDA_PATH", "").strip()
    cuda_root = Path(cuda_path_env) if cuda_path_env else Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA")
    if cuda_root.exists():
        bin_dir = cuda_root / "bin"
        if (bin_dir / "nvvm.dll").exists():
            candidates.append(bin_dir)
        else:
            # CUDA_PATH is root: scan version subdirs (v11.8, v12.6, ...)
            for v in sorted(cuda_root.iterdir(), reverse=True):
                if v.is_dir():
                    b = v / "bin"
                    if (b / "nvvm.dll").exists():
                        candidates.append(b)
                        break
    # Also check PATH in case CUDA is only there
    for part in os.environ.get("PATH", "").split(os.pathsep):
        p = Path(part).resolve()
        if p.is_dir() and (p / "nvvm.dll").exists():
            candidates.append(p)
            break
    for d in candidates:
        try:
            os.add_dll_directory(str(d))
        except OSError:
            pass


# When frozen, add user's CUDA bin to DLL search path before app (and numba) load
if getattr(sys, "frozen", False):
    _setup_cuda_dll_path_for_frozen()

# Start server before importing app (to avoid loading heavy deps in main thread)
PORT = int(os.environ.get("PORT", "8000"))
HOST = "127.0.0.1"
URL = f"http://{HOST}:{PORT}"


def _run_server():
    import uvicorn
    # Set production environment
    os.environ["ENVIRONMENT"] = "production"
    # Set Supabase credentials
    os.environ["SUPABASE_URL"] = "https://gvxjvbxrblhmheewweqk.supabase.co"
    os.environ["SUPABASE_ANON_KEY"] = "sb_publishable_MGAChMAH7l_2zC-XsYHnuA_2lUXgBhO"
    
    # Try to import app directly first (works better with PyInstaller bundles)
    try:
        import app
        app_instance = app.app
        # Use app instance directly
        config = uvicorn.Config(app_instance, host=HOST, port=PORT, log_level="error", reload=False)
        server = uvicorn.Server(config)
        server.run()
    except ImportError as e:
        # Fallback to string import if direct import fails
        print(f"Warning: Could not import app directly ({e}), trying string import...")
        uvicorn.run("app:app", host=HOST, port=PORT, log_level="error", reload=False)


def _wait_for_server(timeout=60):
    """Wait for server to be ready (just HTTP response, not data loading)."""
    # Just wait for server to respond - data loads in background
    for i in range(timeout * 10):
        try:
            urllib.request.urlopen(URL, timeout=1)
            return True
        except (OSError, urllib.error.URLError):
            time.sleep(0.1)
    
    return False


def _wait_for_data_ready(timeout=120, progress_callback=None):
    """Wait for data to finish loading in background."""
    import json
    
    for i in range(timeout * 10):
        try:
            response = urllib.request.urlopen(f"{URL}/api/loading-status", timeout=1)
            data = json.loads(response.read().decode())
            
            if data.get("ready"):
                if progress_callback:
                    progress_callback(100, "Ready!")
                return True
            
            # Update progress based on loading state
            if progress_callback:
                if data.get("loading"):
                    # Estimate progress (data loading takes ~20-40 seconds)
                    # Show progress from 10% to 90%
                    progress = 10 + min(80, (i / (timeout * 10)) * 80)
                    status = "Loading data..."
                    if i > 50:  # After 5 seconds
                        status = "Converting data to arrays..."
                    if i > 150:  # After 15 seconds
                        status = "Compiling JIT kernels..."
                    if i > 250:  # After 25 seconds
                        status = "Detecting GPU..."
                    progress_callback(int(progress), status)
                else:
                    progress_callback(95, "Finalizing...")
            
        except (OSError, urllib.error.URLError, json.JSONDecodeError):
            pass
        
        time.sleep(0.1)
    
    return False


def _update_splash_progress(window, progress, message):
    """Update splash screen with progress."""
    if window:
        try:
            safe_message = message.replace("'", "\\'").replace("\n", "\\n")
            window.evaluate_js(f"""
                if (typeof window.updateLoaderStatus === 'function') {{
                    window.updateLoaderStatus('{safe_message}', {progress}, '');
                }}
            """)
        except:
            pass


def _check_and_apply_updates():
    """Check for updates and apply them automatically in background."""
    try:
        from updater import check_for_updates, apply_updates, apply_bundled_update, get_latest_release_from_github, IS_BUNDLED
        
        # Wait a moment for server to be ready
        time.sleep(2)
        
        print("[UPDATE CHECK] Starting update check...")
        
        # Check for updates
        has_update, local, remote, error = check_for_updates()
        
        if error:
            print(f"[UPDATE CHECK] Update check failed: {error}")
            return False
        
        if has_update:
            print(f"[UPDATE CHECK] Update available: {local} -> {remote}")
            
            # For bundled exe: download zip and apply (exit so batch script can replace exe)
            if IS_BUNDLED:
                _tag, download_url, _ = get_latest_release_from_github()
                if download_url:
                    print("[UPDATE CHECK] Downloading and applying update...")
                    success, message = apply_bundled_update(download_url)
                    if success:
                        print(f"[UPDATE CHECK] ✓ {message}")
                        os._exit(0)  # exit process so post-exit script can replace exe and restart
                    else:
                        print(f"[UPDATE CHECK] ✗ Auto-update failed: {message}. Check Settings for manual download.")
                else:
                    print("[UPDATE CHECK] No download URL for release. Check Settings for manual download.")
                return False
            
            # For dev mode, auto-apply via git
            print("[UPDATE CHECK] Applying updates...")
            success, message, new_commit = apply_updates()
            
            if success:
                print(f"[UPDATE CHECK] ✓ Updates applied successfully! New version: {new_commit}")
                print("[UPDATE CHECK] Please restart the application to use the new version.")
                return True
            else:
                print(f"[UPDATE CHECK] ✗ Failed to apply updates: {message}")
                return False
        else:
            print(f"[UPDATE CHECK] Already up to date (version: {local})")
            return False
            
    except ImportError:
        print("[UPDATE CHECK] Updater module not available")
        return False
    except Exception as e:
        print(f"[UPDATE CHECK] Error during update check: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    import webview
    
    # Check for updates in background (non-blocking)
    update_thread = threading.Thread(target=_check_and_apply_updates, daemon=True)
    update_thread.start()
    
    # Start server in background first
    server = threading.Thread(target=_run_server, daemon=True)
    server.start()
    
    # Wait for server to be ready (quick check)
    if not _wait_for_server(timeout=10):
        print("Failed to start server")
        sys.exit(1)
    
    # Create splash screen window (half size of cover image: 800x213)
    splash_url = f"{URL}/static/splash.html"
    
    # Create simple window control API (using closure to avoid circular reference)
    # We'll create this before the window, then update it after
    class WindowControlAPI:
        def __init__(self):
            self._window_ref = None
        
        def set_window(self, window):
            """Set the window reference after window is created."""
            self._window_ref = window
        
        def minimize(self):
            """Minimize the window."""
            try:
                if self._window_ref:
                    self._window_ref.minimize()
            except:
                pass
        
        def close(self):
            """Close the window."""
            try:
                if self._window_ref:
                    self._window_ref.destroy()
            except:
                pass
    
    # Create API instance (will be updated with window reference)
    window_control_api = WindowControlAPI()
    
    splash_window = webview.create_window(
        title="Loading...",
        url=splash_url,
        width=800,
        height=213,
        resizable=True,  # Allow resizing (will be resized to main window size)
        frameless=True,  # Frameless window - CSS handles drag regions
        on_top=True,
        js_api=window_control_api,  # Expose API to JavaScript
    )
    
    # Update API with window reference now that window is created
    window_control_api.set_window(splash_window)
    
    # When window is closed (X button, Alt+F4, taskbar, etc.), exit the whole process so app and console shut down
    def _on_window_closing():
        os._exit(0)
    try:
        splash_window.events.closing += _on_window_closing
    except Exception:
        pass
    
    # Center the window on screen after creation (disabled for now to ensure window appears)
    # TODO: Re-enable centering once window creation is stable
    # def center_window():
    #     time.sleep(1.0)
    #     if sys.platform == 'win32':
    #         try:
    #             import ctypes
    #             user32 = ctypes.windll.user32
    #             x = (user32.GetSystemMetrics(0) - 800) // 2
    #             y = (user32.GetSystemMetrics(1) - 213) // 2
    #             # Find and move window logic here
    #         except:
    #             pass
    # threading.Thread(target=center_window, daemon=True).start()
    
    # Function to wait for data and switch to main app
    def wait_and_switch():
        time.sleep(0.5)  # Give splash time to render
        
        # Update splash with initial status
        _update_splash_progress(splash_window, 5, "Starting server...")
        
        # Wait for data to be ready
        if not _wait_for_data_ready(progress_callback=lambda p, m: _update_splash_progress(splash_window, p, m)):
            _update_splash_progress(splash_window, 0, "Failed to load data")
            time.sleep(3)
            sys.exit(1)
        
        # Wait a moment
        time.sleep(0.3)
        
        # Resize window and navigate to main app
        try:
            splash_window.resize(1400, 900)
            splash_window.title = "BananaAlgo"
            splash_window.on_top = False  # Stop always-on-top so other windows can go in front
            # Navigate to main app using JavaScript
            safe_url = URL.replace("'", "\\'")
            splash_window.evaluate_js(f"window.location.href = '{safe_url}';")
            
            # After navigation, inject CSS and window controls
            time.sleep(0.5)  # Wait for page to load
            splash_window.evaluate_js("""
                (function() {
                    // Prevent window dragging on chart and interactive elements
                    const style = document.createElement('style');
                    style.textContent = `
                        .plotly-chart, .plotly-chart *, 
                        #trade-chart, #trade-chart *,
                        .js-plotly-plot, .js-plotly-plot *,
                        .plotly .modebar,
                        button, input, select, textarea,
                        [role="button"], [onclick],
                        .cursor-pointer, .cursor-grab, .cursor-grabbing,
                        table, tr, td, th,
                        a, .nav-link {
                            -webkit-app-region: no-drag !important;
                        }
                        /* Allow dragging on header only (except buttons) */
                        header {
                            -webkit-app-region: drag;
                        }
                        /* Window control buttons */
                        .window-controls {
                            -webkit-app-region: no-drag !important;
                            display: flex;
                            gap: 0;
                            align-items: center;
                        }
                        .window-btn {
                            width: 46px;
                            height: 32px;
                            display: flex;
                            align-items: center;
                            justify-content: center;
                            cursor: pointer;
                            border: none;
                            background: transparent;
                            color: #94a3b8;
                            transition: all 0.2s;
                            -webkit-app-region: no-drag !important;
                        }
                        .window-btn:hover {
                            background: rgba(255, 255, 255, 0.1);
                            color: #e2e8f0;
                        }
                        .window-btn.close:hover {
                            background: #ef4444;
                            color: white;
                        }
                        .window-btn svg {
                            width: 12px;
                            height: 12px;
                        }
                    `;
                    document.head.appendChild(style);
                    
                    // Add window control buttons to headers
                    function addWindowControls() {
                        const headers = document.querySelectorAll('header');
                        headers.forEach(header => {
                            // Check if controls already exist
                            if (header.querySelector('.window-controls')) return;
                            
                            const controls = document.createElement('div');
                            controls.className = 'window-controls';
                            controls.innerHTML = `
                                <button class="window-btn minimize" title="Minimize">
                                    <svg viewBox="0 0 12 12" fill="currentColor">
                                        <rect x="0" y="5" width="12" height="1"/>
                                    </svg>
                                </button>
                                <button class="window-btn close" title="Close">
                                    <svg viewBox="0 0 12 12" fill="currentColor">
                                        <path d="M1 1 L11 11 M11 1 L1 11" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
                                    </svg>
                                </button>
                            `;
                            
                            // Add event listeners - call window control functions via pywebview API
                            controls.querySelector('.minimize').addEventListener('click', () => {
                                try {
                                    if (window.pywebview && window.pywebview.api) {
                                        window.pywebview.api.minimize();
                                    }
                                } catch(e) {
                                    console.error('Failed to minimize:', e);
                                }
                            });
                            controls.querySelector('.close').addEventListener('click', () => {
                                try {
                                    if (window.pywebview && window.pywebview.api) {
                                        window.pywebview.api.close();
                                    }
                                } catch(e) {
                                    console.error('Failed to close:', e);
                                }
                            });
                            
                            // Insert controls at the end of header
                            header.appendChild(controls);
                        });
                    }
                    
                    // Add controls immediately and on navigation
                    addWindowControls();
                    setInterval(addWindowControls, 1000); // Re-add if page changes
                })();
            """)
        except Exception as e:
            # Fallback: if navigation fails, try load_url
            print(f"Navigation failed: {e}")
            try:
                splash_window.load_url(URL)
            except:
                pass
    
    # Start waiting/switching in background
    switch_thread = threading.Thread(target=wait_and_switch, daemon=True)
    switch_thread.start()
    
    # Hide console window AFTER data is loaded (delay to see any startup errors)
    def hide_console_after_data():
        # Wait for data to be ready before hiding console
        if _wait_for_data_ready(timeout=120):
            # Data loaded successfully, hide console
            if sys.platform == 'win32':
                import ctypes
                try:
                    ctypes.windll.user32.ShowWindow(ctypes.windll.kernel32.GetConsoleWindow(), 0)
                except:
                    pass
        else:
            # Data failed to load, keep console visible
            print("ERROR: Data failed to load. Keeping console visible for debugging.")
    
    hide_thread = threading.Thread(target=hide_console_after_data, daemon=True)
    hide_thread.start()
    
    # Start webview (this will block until window is closed)
    # Shows splash first, then main window when data is ready
    webview.start(debug=False)
    
    # Window closed — force process exit so app and console (if any) fully shut down
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # Show error message before closing
        if sys.platform == 'win32':
            import ctypes
            import traceback
            error_msg = f"Error starting BananaAlgo:\n\n{str(e)}\n\n{traceback.format_exc()}"
            ctypes.windll.user32.MessageBoxW(0, error_msg, "BananaAlgo Error", 0x10)  # MB_ICONERROR
        else:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
        sys.exit(1)
