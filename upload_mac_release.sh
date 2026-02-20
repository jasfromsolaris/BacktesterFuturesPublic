#!/bin/bash
# Upload the Mac build zip to an existing GitHub release on BacktesterFuturesPublic.
# Run on a Mac after: ./build_mac.sh v1.3.1
#
# Usage:
#   ./upload_mac_release.sh v1.3.1

set -e
VERSION="${1:?Usage: $0 <version> e.g. v1.3.1}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ZIP_NAME="BananaAlgo_${VERSION}-mac.zip"
ZIP_PATH="${SCRIPT_DIR}/dist/${ZIP_NAME}"
REPO="jasfromsolaris/BacktesterFuturesPublic"

if [ ! -f "$ZIP_PATH" ]; then
  echo "ERROR: Mac zip not found: $ZIP_PATH"
  echo "Run on Mac first: ./build_mac.sh $VERSION"
  exit 1
fi

if ! command -v gh &>/dev/null; then
  echo "ERROR: GitHub CLI (gh) not found. Install: https://cli.github.com/"
  exit 1
fi

echo "Uploading $ZIP_NAME to release $VERSION on $REPO..."
gh release upload "$VERSION" "$ZIP_PATH" --repo "$REPO" --clobber
echo "Done. Release: https://github.com/$REPO/releases/tag/$VERSION"
