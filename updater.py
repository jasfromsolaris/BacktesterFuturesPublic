#!/usr/bin/env python3
"""
Auto-update system for BananaAlgo
Checks GitHub for updates and applies them automatically.
For development mode: Uses git to pull updates
For exe mode: Checks GitHub API and provides download link
"""
import os
import sys
import subprocess
import json
import time
import shutil
import urllib.request
import urllib.error
import zipfile
import tempfile
from pathlib import Path
from datetime import datetime

# Handle PyInstaller bundle paths
if hasattr(sys, '_MEIPASS'):
    # Running from PyInstaller bundle
    BASE_DIR = Path(sys.executable).parent  # Directory where executable is located
    IS_BUNDLED = True
else:
    # Running from source
    BASE_DIR = Path(__file__).parent
    IS_BUNDLED = False

VERSION_FILE = BASE_DIR / "VERSION.txt"
# Private repo (source); used for git pull in development only
GITHUB_REPO = "https://github.com/jasfromsolaris/BacktesterFutures.git"
GITHUB_API_BASE = "https://api.github.com/repos/jasfromsolaris/BacktesterFutures"

# Public repo for compiled releases only (used by bundled exe for update check + download)
# Publish GitHub Releases with zip assets on this repo
GITHUB_RELEASES_REPO = "jasfromsolaris/BacktesterFuturesPublic"
GITHUB_RELEASES_API_BASE = f"https://api.github.com/repos/{GITHUB_RELEASES_REPO}"


def get_current_version():
    """Get current version (commit hash) from VERSION.txt."""
    try:
        if VERSION_FILE.exists():
            with open(VERSION_FILE, 'r') as f:
                version = f.read().strip()
                return version if version else None
    except Exception as e:
        print(f"Error reading version file: {e}")
    return None


def get_local_commit_hash():
    """Get current local git commit hash."""
    try:
        git_path = shutil.which("git")
        if not git_path:
            return None
        
        # Check if we're in a git repo
        git_dir = BASE_DIR / ".git"
        if not git_dir.exists():
            return None
        
        result = subprocess.run(
            [git_path, "rev-parse", "--short", "HEAD"],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception as e:
        print(f"Error getting local commit: {e}")
    return None


def get_latest_commit_from_github():
    """Get the latest commit hash from GitHub API (dev / non-bundled only)."""
    try:
        url = f"{GITHUB_API_BASE}/commits/main"
        req = urllib.request.Request(url)
        req.add_header('Accept', 'application/vnd.github.v3+json')
        req.add_header('User-Agent', 'BananaAlgo-Updater')
        
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read())
            commit_sha = data.get('sha', '')
            # Return short hash (first 7 characters)
            return commit_sha[:7] if commit_sha else None
    except urllib.error.URLError as e:
        print(f"Error fetching from GitHub API: {e}")
        return None
    except Exception as e:
        print(f"Error parsing GitHub API response: {e}")
        return None


def get_latest_release_from_github():
    """
    Get latest release from the public releases repo (for bundled exe).
    Returns: (tag_name, download_url, release_info_dict) or (None, None, None) on error.
    """
    try:
        url = f"{GITHUB_RELEASES_API_BASE}/releases/latest"
        req = urllib.request.Request(url)
        req.add_header('Accept', 'application/vnd.github.v3+json')
        req.add_header('User-Agent', 'BananaAlgo-Updater')
        
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read())
        tag_name = data.get('tag_name', '').strip() or None
        assets = data.get('assets', [])
        zip_assets = [a for a in assets if (a.get('name') or '').lower().endswith('.zip')]
        # Prefer platform-specific asset: -mac.zip on macOS, otherwise zip without -mac on Windows
        if sys.platform == 'darwin':
            zip_asset = next((a for a in zip_assets if '-mac' in (a.get('name') or '')), next(iter(zip_assets), None))
        else:
            zip_asset = next((a for a in zip_assets if '-mac' not in (a.get('name') or '')), next(iter(zip_assets), None))
        download_url = zip_asset.get('browser_download_url') if zip_asset else None
        release_info = {
            'tag': tag_name,
            'name': data.get('name'),
            'published_at': data.get('published_at'),
        }
        return (tag_name, download_url, release_info)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            print("[UPDATER] No latest release found on releases repo (create a release with a .zip asset)")
        else:
            print(f"Error fetching releases: {e}")
        return (None, None, None)
    except urllib.error.URLError as e:
        print(f"Error fetching from GitHub releases API: {e}")
        return (None, None, None)
    except Exception as e:
        print(f"Error parsing GitHub releases response: {e}")
        return (None, None, None)


def check_for_updates():
    """
    Check if there are updates available on GitHub.
    Returns: (has_update, local_commit, remote_commit, error_message)
    """
    # For bundled executables, use public releases repo (GitHub Releases API)
    if IS_BUNDLED:
        try:
            current_version = get_current_version()
            if not current_version:
                return (False, None, None, "Could not determine current version")
            
            print(f"[UPDATER] Checking releases repo for latest version (current: {current_version})")
            remote_tag, _download_url, _release_info = get_latest_release_from_github()
            
            if not remote_tag:
                return (False, current_version, None, "Could not fetch latest release from GitHub")
            
            print(f"[UPDATER] Latest release on GitHub: {remote_tag}")
            
            # Normalize for comparison (e.g. v1.0.0 vs 1.0.0)
            cur = (current_version or "").strip().lstrip("v")
            rem = (remote_tag or "").strip().lstrip("v")
            if cur != rem:
                return (True, current_version, remote_tag, None)
            return (False, current_version, remote_tag, None)
                
        except Exception as e:
            return (False, None, None, f"Error checking for updates: {str(e)}")
    
    # For development mode, use git
    try:
        # Check if git is available
        git_path = shutil.which("git")
        if not git_path:
            return (False, None, None, "Git is not installed or not in PATH")
        
        # Check if we're in a git repo
        git_dir = BASE_DIR / ".git"
        if not git_dir.exists():
            # Not a git repository - fallback to GitHub API
            print("[UPDATER] No git repo, using GitHub API")
            current_version = get_current_version()
            remote_commit = get_latest_commit_from_github()
            if not remote_commit:
                return (False, current_version, None, "Could not fetch latest version from GitHub")
            if current_version and current_version != remote_commit:
                return (True, current_version, remote_commit, None)
            return (False, current_version, remote_commit, None)
        
        git_check = subprocess.run(
            [git_path, "rev-parse", "--git-dir"],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=5
        )
        if git_check.returncode != 0:
            return (False, None, None, "Not a git repository")
        
        # Fetch latest from remote (without merging)
        # Use GIT_TERMINAL_PROMPT=0 to prevent interactive prompts
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        
        fetch_result = subprocess.run(
            [git_path, "fetch", "origin"],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=30,
            env=env
        )
        
        if fetch_result.returncode != 0:
            error_msg = fetch_result.stderr.strip()
            # Check for authentication errors
            if "authentication" in error_msg.lower() or "permission denied" in error_msg.lower():
                return (False, None, None, "Authentication failed. Please configure git credentials for private repo.")
            elif "could not read" in error_msg.lower() or "repository not found" in error_msg.lower():
                return (False, None, None, "Repository not accessible. Check your git credentials.")
            else:
                return (False, None, None, f"Failed to fetch from remote: {error_msg}")
        
        # Get local commit
        local_commit = get_local_commit_hash()
        if not local_commit:
            return (False, None, None, "Could not determine local commit")
        
        # Get remote commit (origin/main or origin/master)
        remote_result = subprocess.run(
            [git_path, "rev-parse", "--short", "origin/main"],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if remote_result.returncode != 0:
            # Try origin/master instead
            remote_result = subprocess.run(
                [git_path, "rev-parse", "--short", "origin/master"],
                cwd=BASE_DIR,
                capture_output=True,
                text=True,
                timeout=5
            )
        
        if remote_result.returncode != 0:
            return (False, local_commit, None, "Could not determine remote commit")
        
        remote_commit = remote_result.stdout.strip()
        
        # Check if remote is ahead
        if local_commit != remote_commit:
            # Verify remote is actually ahead
            merge_base_result = subprocess.run(
                [git_path, "merge-base", local_commit, remote_commit],
                cwd=BASE_DIR,
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if merge_base_result.returncode == 0:
                merge_base = merge_base_result.stdout.strip()
                # If merge base is local commit, remote is ahead
                ahead_result = subprocess.run(
                    [git_path, "rev-list", "--count", f"{local_commit}..{remote_commit}"],
                    cwd=BASE_DIR,
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                
                if ahead_result.returncode == 0:
                    commits_ahead = int(ahead_result.stdout.strip())
                    if commits_ahead > 0:
                        return (True, local_commit, remote_commit, None)
        
        return (False, local_commit, remote_commit, None)
        
    except subprocess.TimeoutExpired:
        return (False, None, None, "Update check timed out")
    except Exception as e:
        return (False, None, None, f"Error checking for updates: {str(e)}")


def apply_updates():
    """
    Pull latest changes from GitHub.
    Returns: (success, message, new_commit)
    """
    try:
        # Check if git is available
        git_path = shutil.which("git")
        if not git_path:
            return (False, "Git is not installed or not in PATH", None)
        
        # Check if we're in a git repo
        git_dir = BASE_DIR / ".git"
        if not git_dir.exists():
            return (False, "Not a git repository (updates only work in development mode)", None)
        
        # Set environment to prevent interactive prompts
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        
        # Stash any local changes (if any)
        stash_result = subprocess.run(
            [git_path, "stash"],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=10,
            env=env
        )
        # Don't fail if stash fails (might be nothing to stash)
        
        # Get current branch name
        branch_result = subprocess.run(
            [git_path, "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=5,
            env=env
        )
        current_branch = "main"  # default
        if branch_result.returncode == 0:
            current_branch = branch_result.stdout.strip() or "main"
        
        # Pull latest changes
        pull_result = subprocess.run(
            [git_path, "pull", "origin", current_branch],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=60,
            env=env
        )
        
        if pull_result.returncode != 0:
            # Try main branch if current branch failed
            if current_branch != "main":
                pull_result = subprocess.run(
                    [git_path, "pull", "origin", "main"],
                    cwd=BASE_DIR,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    env=env
                )
            
            # Try master branch if main failed
            if pull_result.returncode != 0:
                pull_result = subprocess.run(
                    [git_path, "pull", "origin", "master"],
                    cwd=BASE_DIR,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    env=env
                )
        
        if pull_result.returncode != 0:
            error_msg = pull_result.stderr.strip()
            # Check for authentication errors
            if "authentication" in error_msg.lower() or "permission denied" in error_msg.lower():
                return (False, "Authentication failed. Please configure git credentials for private repo.", None)
            elif "could not read" in error_msg.lower() or "repository not found" in error_msg.lower():
                return (False, "Repository not accessible. Check your git credentials.", None)
            else:
                return (False, f"Failed to pull updates: {error_msg}", None)
        
        # Get new commit hash
        new_commit = get_local_commit_hash()
        
        # Update VERSION.txt
        if new_commit:
            try:
                with open(VERSION_FILE, 'w') as f:
                    f.write(new_commit + '\n')
            except Exception as e:
                print(f"Warning: Could not update VERSION.txt: {e}")
        
        return (True, "Updates applied successfully", new_commit)
        
    except subprocess.TimeoutExpired:
        return (False, "Update operation timed out", None)
    except Exception as e:
        return (False, f"Error applying updates: {str(e)}", None)


def apply_bundled_update(download_url: str):
    """
    For bundled exe: download release zip, extract, and schedule copy of exe + VERSION.txt
    after this process exits. Data/saved_backtests/optimizer_templates are left unchanged.
    Returns (success: bool, message: str).
    """
    if not IS_BUNDLED:
        return (False, "Only available in the installed app (not in development).")
    if not download_url or not download_url.strip():
        return (False, "No download URL provided.")
    exe_dir = Path(sys.executable).parent.resolve()
    exe_name = Path(sys.executable).name
    # Use a persistent temp dir so the post-exit script can still read extracted files
    tmpdir = Path(tempfile.mkdtemp(prefix="BananaAlgo_update_"))
    try:
        zip_path = tmpdir / "update.zip"
        # Download zip
        req = urllib.request.Request(download_url)
        req.add_header("User-Agent", "BananaAlgo-Updater")
        with urllib.request.urlopen(req, timeout=120) as resp:
            with open(zip_path, "wb") as f:
                shutil.copyfileobj(resp, f)
        # Extract
        extract_dir = tmpdir / "extract"
        extract_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        # Find executable and VERSION.txt (may be in root or in BananaAlgo_vX.Y.Z/)
        # Windows: BananaAlgo.exe; macOS: BananaAlgo (binary) or BananaAlgo.app (bundle)
        new_exe = None
        new_version = None
        new_app_bundle = None  # macOS .app directory
        for root, dirs, files in os.walk(extract_dir):
            for f in files:
                if f == "BananaAlgo.exe":
                    new_exe = Path(root) / f
                if f == "BananaAlgo" and (Path(root) / f).is_file():
                    # macOS binary (no extension)
                    new_exe = Path(root) / f
                if f == "VERSION.txt":
                    new_version = Path(root) / f
            for d in dirs:
                if d == "BananaAlgo.app":
                    new_app_bundle = Path(root) / d
                    break
        if not new_version:
            shutil.rmtree(tmpdir, ignore_errors=True)
            return (False, "Update zip missing VERSION.txt.")
        if sys.platform == "win32" and not new_exe:
            shutil.rmtree(tmpdir, ignore_errors=True)
            return (False, "Update zip missing BananaAlgo.exe or VERSION.txt.")
        if sys.platform == "darwin" and not new_exe and not new_app_bundle:
            shutil.rmtree(tmpdir, ignore_errors=True)
            return (False, "Update zip missing BananaAlgo or BananaAlgo.app or VERSION.txt.")
        # Create a script that runs after we exit: wait for process to end, copy files, start new app, delete temp dir
        if sys.platform == "win32":
            script = tmpdir / "apply_update.bat"
            # Use quoted set so paths with spaces work
            script.write_text(
                f"@echo off\n"
                f'set "TARGET_DIR={exe_dir}"\n'
                f'set "NEW_EXE={new_exe}"\n'
                f'set "NEW_VER={new_version}"\n'
                f'set "TMPDIR={tmpdir}"\n'
                f":wait\n"
                f"tasklist /FI \"IMAGENAME eq {exe_name}\" 2>NUL | find /I \"{exe_name}\" >NUL && (timeout /t 1 /nobreak >NUL & goto wait)\n"
                f'copy /Y "%NEW_EXE%" "%TARGET_DIR%\\{exe_name}"\n'
                f'copy /Y "%NEW_VER%" "%TARGET_DIR%\\VERSION.txt"\n'
                f'if not exist "%TARGET_DIR%\\webview_data" mkdir "%TARGET_DIR%\\webview_data"\n'
                f'if not exist "%TARGET_DIR%\\saved_backtests" mkdir "%TARGET_DIR%\\saved_backtests"\n'
                f'if not exist "%TARGET_DIR%\\optimizer_templates" mkdir "%TARGET_DIR%\\optimizer_templates"\n'
                f'start "" /D "%TARGET_DIR%" "%TARGET_DIR%\\{exe_name}"\n'
                f"timeout /t 2 /nobreak >NUL\n"
                f'rmdir /s /q "%TMPDIR%"\n',
                encoding="utf-8",
            )
            subprocess.Popen(
                ["cmd", "/c", str(script)],
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS,
                cwd=str(tmpdir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif sys.platform == "darwin":
            # macOS: shell script waits for us to exit, copies binary or .app + VERSION, re-launches, cleans up
            if not new_exe and not new_app_bundle:
                shutil.rmtree(tmpdir, ignore_errors=True)
                return (False, "Update zip missing BananaAlgo or BananaAlgo.app.")
            script = tmpdir / "apply_update.sh"
            target_binary = exe_dir / "BananaAlgo"
            target_version = exe_dir / "VERSION.txt"
            if new_app_bundle:
                # Copy .app to same directory as current app (exe_dir is .../MacOS when running from .app)
                app_parent = exe_dir.parent.parent.parent  # e.g. /Applications when running from /Applications/BananaAlgo.app
                target_app = app_parent / "BananaAlgo.app"
                macos_dir = target_app / "Contents" / "MacOS"
                script_content = (
                    "#!/bin/bash\n"
                    f'sleep 2\n'
                    f'cp -R "{new_app_bundle}" "{app_parent}/"\n'
                    f'cp "{new_version}" "{target_version}"\n'
                    f'mkdir -p "{macos_dir}/webview_data"\n'
                    f'mkdir -p "{exe_dir}/saved_backtests" "{exe_dir}/optimizer_templates"\n'
                    f'rm -rf "{tmpdir}"\n'
                    f'open -a "BananaAlgo"\n'
                )
            else:
                script_content = (
                    "#!/bin/bash\n"
                    f'sleep 2\n'
                    f'cp "{new_exe}" "{target_binary}"\n'
                    f'cp "{new_version}" "{target_version}"\n'
                    f'chmod +x "{target_binary}"\n'
                    f'mkdir -p "$(dirname "{target_binary}")/webview_data"\n'
                    f'mkdir -p "$(dirname "{target_binary}")/saved_backtests" "$(dirname "{target_binary}")/optimizer_templates"\n'
                    f'rm -rf "{tmpdir}"\n'
                    f'nohup "{target_binary}" > /dev/null 2>&1 &\n'
                )
            script.write_text(script_content, encoding="utf-8")
            script.chmod(0o755)
            subprocess.Popen(
                ["/bin/bash", str(script)],
                start_new_session=True,
                cwd=str(tmpdir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            shutil.rmtree(tmpdir, ignore_errors=True)
            return (False, "Auto-update is only supported on Windows and macOS.")
    except urllib.error.URLError as e:
        shutil.rmtree(tmpdir, ignore_errors=True)
        return (False, f"Download failed: {e}")
    except zipfile.BadZipFile:
        shutil.rmtree(tmpdir, ignore_errors=True)
        return (False, "Update file is not a valid zip.")
    except Exception as e:
        shutil.rmtree(tmpdir, ignore_errors=True)
        return (False, f"Update failed: {e}")
    return (True, "App will close. The update will apply and the app will restart automatically.")


def get_update_info():
    """Get update information for API endpoint."""
    current_version = get_current_version()
    local_commit = get_local_commit_hash()
    
    # Use local commit if version file is missing or outdated (for dev mode)
    if not current_version and local_commit and not IS_BUNDLED:
        current_version = local_commit
        try:
            with open(VERSION_FILE, 'w') as f:
                f.write(local_commit + '\n')
        except:
            pass
    
    has_update, local, remote, error = check_for_updates()
    
    # For bundled exe, provide download link from public releases repo
    download_url = None
    release_info = None
    if IS_BUNDLED and has_update:
        _tag, download_url, release_info = get_latest_release_from_github()
        # No fallback to source zip; releases repo must have a release with .zip asset
    
    return {
        "current_version": current_version or local_commit or "unknown",
        "local_commit": local_commit or "unknown",
        "has_update": has_update,
        "remote_commit": remote,
        "error": error,
        "last_check": datetime.now().isoformat(),
        "is_bundled": IS_BUNDLED,
        "download_url": download_url,
        "release_info": release_info
    }


if __name__ == "__main__":
    # CLI testing
    print("Checking for updates...")
    has_update, local, remote, error = check_for_updates()
    
    if error:
        print(f"Error: {error}")
        sys.exit(1)
    
    if has_update:
        print(f"Update available!")
        print(f"  Local:  {local}")
        print(f"  Remote: {remote}")
        print("\nApplying updates...")
        success, message, new_commit = apply_updates()
        if success:
            print(f"✓ {message}")
            print(f"  New version: {new_commit}")
        else:
            print(f"✗ {message}")
            sys.exit(1)
    else:
        print(f"Already up to date!")
        print(f"  Version: {local}")
