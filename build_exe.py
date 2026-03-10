#!/usr/bin/env python3
"""
Build script to create a standalone executable for BananaAlgo.
"""
import os
import sys
import shutil
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).parent
BUILD_DIR = BASE_DIR / "build"
BUILD_RELEASE_DIR = BASE_DIR / "build_release"  # alternate workpath to avoid locked build/
DIST_DIR = BASE_DIR / "dist"
SPEC_FILE = BASE_DIR / "backtester.spec"

def clean_build():
    """Clean previous build artifacts."""
    print("Cleaning previous build...")
    for dir_path in [BUILD_DIR, BUILD_RELEASE_DIR, DIST_DIR]:
        if dir_path.exists():
            try:
                shutil.rmtree(dir_path)
                print(f"  Removed {dir_path}")
            except PermissionError as e:
                print(f"  Warning: could not remove {dir_path} (in use): {e}")
                if dir_path == BUILD_DIR:
                    print("  Will use build_release/ for this run.")
                else:
                    print("  Build will continue; PyInstaller may overwrite files.")
    
    if SPEC_FILE.exists():
        # Keep spec file, just clean build artifacts
        pass

def get_git_commit_hash():
    """Get current git commit hash."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except:
        pass
    return None

def write_version_file(version_override=None):
    """Write VERSION.txt. Use version_override (e.g. 'v1.3.5') for releases, else git commit hash."""
    version_file = BASE_DIR / "VERSION.txt"
    version = version_override
    if not version:
        version = get_git_commit_hash()
    if version:
        try:
            with open(version_file, 'w') as f:
                f.write(version.strip() + '\n')
            print(f"  Version file written: {version.strip()}")
            return True
        except Exception as e:
            print(f"  Warning: Could not write VERSION.txt: {e}")
    else:
        print("  Warning: Could not determine version (use --version or ensure git)")
    return False

def build_tailwind_css():
    """Build static/tailwind.css so the bundled app has Tailwind styles. Skip if npm not available."""
    tailwind_out = BASE_DIR / "static" / "tailwind.css"
    if tailwind_out.exists():
        print("  static/tailwind.css already exists.")
    try:
        result = subprocess.run(
            ["npm", "run", "build:css"],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode == 0:
            print("  Tailwind CSS built successfully.")
        else:
            print("  Warning: npm run build:css failed (stderr: %s). Bundle may lack Tailwind." % (result.stderr or result.stdout or "?"))
    except FileNotFoundError:
        print("  Warning: npm not found. Run 'npm install' and 'npm run build:css' to add static/tailwind.css before packaging.")
    except Exception as e:
        print("  Warning: Could not build Tailwind: %s" % e)

def build_executable(version_override=None):
    """Build the executable using PyInstaller."""
    print("\nBuilding executable...")
    print("This may take several minutes...")
    
    # Build Tailwind CSS so /static/tailwind.css exists in the bundle (required for UI styles)
    print("Building Tailwind CSS...")
    build_tailwind_css()
    
    # Write version file before building
    print("Writing version file...")
    write_version_file(version_override)
    
    # Run PyInstaller (use build_release if build/ still exists, i.e. was locked)
    workpath = BUILD_RELEASE_DIR if BUILD_DIR.exists() else BUILD_DIR
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--clean",
        "--noconfirm",
        "--workpath", str(workpath),
        "--distpath", str(DIST_DIR),
        str(SPEC_FILE)
    ]
    
    result = subprocess.run(cmd, cwd=BASE_DIR)
    
    if result.returncode != 0:
        print("ERROR: Build failed!")
        return False
    
    print("\n[OK] Build completed successfully!")
    return True

def verify_build():
    """Verify the build output."""
    exe_name = "BananaAlgo.exe" if sys.platform == 'win32' else "BananaAlgo"
    exe_path = DIST_DIR / exe_name
    
    if not exe_path.exists():
        print(f"ERROR: Executable not found at {exe_path}")
        return False
    
    print(f"\n[OK] Executable created: {exe_path}")
    print(f"  Size: {exe_path.stat().st_size / (1024*1024):.1f} MB")
    return True


def populate_dist():
    """Copy data/, VERSION.txt, and create empty folders in dist/ so the exe can run from dist for testing."""
    print("\nPopulating dist with data and folders...")
    exclude_txt = {"readme.txt", "requirements.txt"}
    data_src = BASE_DIR / "data"
    data_dst = DIST_DIR / "data"
    if data_src.exists():
        data_dst.mkdir(parents=True, exist_ok=True)
        for f in data_src.glob("*.txt"):
            if f.name.lower() not in exclude_txt:
                shutil.copy2(f, data_dst / f.name)
                print(f"  Copied data/{f.name}")
    version_src = BASE_DIR / "VERSION.txt"
    if version_src.exists():
        shutil.copy2(version_src, DIST_DIR / "VERSION.txt")
        print("  Copied VERSION.txt")
    for folder in ("optimizer_templates", "saved_backtests"):
        path = DIST_DIR / folder
        path.mkdir(parents=True, exist_ok=True)
        print(f"  Created {folder}/")
    print("  dist/ is ready to run (exe + data + VERSION + folders).")

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", "-v", help="Version string for release (e.g. v1.3.5). Omit to use git commit hash.")
    args = parser.parse_args()
    
    print("=" * 60)
    print("BananaAlgo - Build Script")
    print("=" * 60)
    
    # Check if PyInstaller is installed
    try:
        import PyInstaller
    except ImportError:
        print("ERROR: PyInstaller not installed!")
        print("Install it with: pip install pyinstaller")
        sys.exit(1)
    
    # Clean previous builds
    clean_build()
    
    # Build executable
    if not build_executable(args.version):
        sys.exit(1)
    
    # Verify build
    if not verify_build():
        sys.exit(1)
    
    # Populate dist with data, VERSION.txt, and empty folders so exe can run from dist for testing
    populate_dist()
    
    print("\n" + "=" * 60)
    print("Build complete! Run dist\\BananaAlgo.exe from the dist folder.")
    print("=" * 60)

if __name__ == "__main__":
    main()
