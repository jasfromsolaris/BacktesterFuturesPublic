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

# Hide console window on Windows
if sys.platform == 'win32':
    import ctypes
    # Hide the console window
    ctypes.windll.user32.ShowWindow(ctypes.windll.kernel32.GetConsoleWindow(), 0)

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
    # Redirect stdout/stderr to reduce console output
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
        from updater import check_for_updates, apply_updates
        
        # Wait a moment for server to be ready
        time.sleep(2)
        
        # Check for updates
        has_update, local, remote, error = check_for_updates()
        
        if error:
            print(f"Update check failed: {error}")
            return False
        
        if has_update:
            print(f"Update available: {local} -> {remote}")
            print("Applying updates...")
            
            # Apply updates
            success, message, new_commit = apply_updates()
            
            if success:
                print(f"✓ Updates applied successfully! New version: {new_commit}")
                print("Please restart the application to use the new version.")
                return True
            else:
                print(f"✗ Failed to apply updates: {message}")
                return False
        else:
            print(f"Already up to date (version: {local})")
            return False
            
    except ImportError:
        print("Updater module not available")
        return False
    except Exception as e:
        print(f"Error during update check: {e}")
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
    
    splash_window = webview.create_window(
        title="Loading...",
        url=splash_url,
        width=800,
        height=213,
        resizable=True,  # Allow resizing (will be resized to main window size)
        frameless=True,  # Frameless window for cleaner look
        on_top=True,
    )
    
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
            # Navigate to main app using JavaScript
            safe_url = URL.replace("'", "\\'")
            splash_window.evaluate_js(f"window.location.href = '{safe_url}';")
            
            # After navigation, inject CSS to prevent window dragging on interactive elements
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
                        /* Allow dragging on header only */
                        header {
                            -webkit-app-region: drag;
                        }
                    `;
                    document.head.appendChild(style);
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
    
    # Start webview (this will block until window is closed)
    # Shows splash first, then main window when data is ready
    webview.start(debug=False)
    
    # Window closed — server thread exits when process ends


if __name__ == "__main__":
    main()
