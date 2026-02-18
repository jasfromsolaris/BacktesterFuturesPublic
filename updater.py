#!/usr/bin/env python3
"""
Auto-update system for BananaAlgo
Checks GitHub for updates and applies them automatically.
"""
import os
import sys
import subprocess
import json
import time
import shutil
from pathlib import Path
from datetime import datetime

# Handle PyInstaller bundle paths
if hasattr(sys, '_MEIPASS'):
    # Running from PyInstaller bundle
    BASE_DIR = Path(sys.executable).parent  # Directory where executable is located
else:
    # Running from source
    BASE_DIR = Path(__file__).parent

VERSION_FILE = BASE_DIR / "VERSION.txt"
GITHUB_REPO = "https://github.com/jasfromsolaris/BacktesterFutures.git"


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


def check_for_updates():
    """
    Check if there are updates available on GitHub.
    Returns: (has_update, local_commit, remote_commit, error_message)
    """
    try:
        # Check if git is available
        git_path = shutil.which("git")
        if not git_path:
            return (False, None, None, "Git is not installed or not in PATH")
        
        # Check if we're in a git repo
        git_dir = BASE_DIR / ".git"
        if not git_dir.exists():
            # Not a git repository (likely bundled executable)
            return (False, None, None, "Not a git repository (update checks only work in development mode)")
        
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


def get_update_info():
    """Get update information for API endpoint."""
    current_version = get_current_version()
    local_commit = get_local_commit_hash()
    
    # Use local commit if version file is missing or outdated
    if not current_version and local_commit:
        current_version = local_commit
        try:
            with open(VERSION_FILE, 'w') as f:
                f.write(local_commit + '\n')
        except:
            pass
    
    has_update, local, remote, error = check_for_updates()
    
    return {
        "current_version": current_version or local_commit or "unknown",
        "local_commit": local_commit or "unknown",
        "has_update": has_update,
        "remote_commit": remote,
        "error": error,
        "last_check": datetime.now().isoformat()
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
