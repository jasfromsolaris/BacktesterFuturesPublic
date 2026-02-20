#!/bin/bash
# Build BananaAlgo for macOS and create a distribution zip.
# Run on a Mac with Python 3 and dependencies installed.
#
# Usage:
#   ./build_mac.sh              # use VERSION.txt or default v1.3.0
#   ./build_mac.sh v1.3.1       # set version for package name and VERSION.txt in zip

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VERSION="${1:-}"
if [ -n "$VERSION" ]; then
  PACKAGE_NAME="BananaAlgo_${VERSION}"
  ZIP_BASENAME="BananaAlgo_${VERSION}-mac"
else
  if [ -f "VERSION.txt" ]; then
    VERSION="$(cat VERSION.txt | tr -d '\n\r')"
    PACKAGE_NAME="BananaAlgo_${VERSION}"
    ZIP_BASENAME="BananaAlgo_${VERSION}-mac"
  else
    PACKAGE_NAME="BananaAlgo_v1.3.0"
    ZIP_BASENAME="BananaAlgo_v1.3.0-mac"
    VERSION="v1.3.0"
  fi
fi

echo "=============================================="
echo "BananaAlgo - macOS Build"
echo "=============================================="
echo "Package name: $PACKAGE_NAME"
echo ""

# Clean previous build (optional; remove if you want incremental)
if [ -d "build" ] || [ -d "dist" ]; then
  echo "Cleaning build and dist..."
  rm -rf build dist
fi

# Build executable with PyInstaller
echo "Building executable (this may take several minutes)..."
python3 build_exe.py
if [ $? -ne 0 ]; then
  echo "Build failed."
  exit 1
fi

# Create package directory
DIST_DIR="dist"
PKG_DIR="$DIST_DIR/$PACKAGE_NAME"
BINARY="$DIST_DIR/BananaAlgo"

if [ ! -f "$BINARY" ]; then
  echo "ERROR: Binary not found at $BINARY"
  exit 1
fi

echo "Creating distribution package..."
rm -rf "$PKG_DIR"
mkdir -p "$PKG_DIR"

# Copy binary and version
cp "$BINARY" "$PKG_DIR/"
echo -n "$VERSION" > "$PKG_DIR/VERSION.txt"

# Copy data folder (.txt bar exports only)
mkdir -p "$PKG_DIR/data"
if [ -d "data" ]; then
  for f in data/*.txt; do
    [ -f "$f" ] || continue
    base=$(basename "$f")
    if [ "$(echo "$base" | tr '[:upper:]' '[:lower:]')" != "readme.txt" ] && [ "$(echo "$base" | tr '[:upper:]' '[:lower:]')" != "requirements.txt" ]; then
      cp "$f" "$PKG_DIR/data/"
      echo "  Copied: $base"
    fi
  done
fi

# Empty folders for user data
mkdir -p "$PKG_DIR/optimizer_templates" "$PKG_DIR/saved_backtests"
touch "$PKG_DIR/optimizer_templates/.gitkeep"
touch "$PKG_DIR/saved_backtests/.gitkeep"

# README for Mac users
cat > "$PKG_DIR/README.txt" << EOF
BananaAlgo - macOS Application
===============================================

INSTALLATION:
1. Extract this ZIP to a folder (e.g. Applications or your home folder).
2. In Terminal: open "$PACKAGE_NAME/BananaAlgo"
   Or double-click BananaAlgo in Finder (you may need to allow it in Security & Privacy the first time).

SYSTEM REQUIREMENTS:
- macOS 10.14+ (64-bit)
- 4 GB RAM minimum
- 500 MB free disk space

USAGE:
- Run BananaAlgo; the app opens in a native window.
- First launch may take 30–60 seconds (loading data).

DATA FILES:
- Place bar-export .txt files in the 'data' folder next to BananaAlgo.
- The app loads the first available .txt in that folder.

UPDATING:
- When the app notifies you of an update, use the in-app update, or download the new ZIP and replace the BananaAlgo binary and VERSION.txt in this folder.

Version: $VERSION
EOF

# Create zip (use -mac suffix so same release can have Windows and Mac zips)
ZIP_PATH="$DIST_DIR/${ZIP_BASENAME}.zip"
rm -f "$ZIP_PATH"
cd "$DIST_DIR"
zip -r "${ZIP_BASENAME}.zip" "$PACKAGE_NAME"
cd "$SCRIPT_DIR"

echo ""
echo "=============================================="
echo "Build complete!"
echo "=============================================="
echo "  Binary:  $BINARY"
echo "  Package: $ZIP_PATH"
echo ""
echo "Upload to GitHub: ./upload_mac_release.sh $VERSION"
echo ""
