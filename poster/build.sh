#!/usr/bin/env bash
# Render the poster (48 x 36 in) to PDF and a preview PNG with headless Chrome.
#   bash poster/build.sh
set -eu
cd "$(dirname "$0")"
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --allow-file-access-from-files \
  --print-to-pdf="$PWD/gridbid_poster.pdf" "file://$PWD/poster.html" 2>/dev/null
# preview at 40 px per inch (1920 x 1440)
"$CHROME" --headless=new --disable-gpu --hide-scrollbars --allow-file-access-from-files \
  --force-device-scale-factor=0.4167 --window-size=4608,3456 \
  --screenshot="$PWD/preview.png" "file://$PWD/poster.html" 2>/dev/null
ls -la gridbid_poster.pdf preview.png
