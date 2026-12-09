#!/bin/bash
# Download exact files from a finished Kaggle notebook's output, using the token for <key> in api_tokens (read-only).
# Usage: scripts/kaggle_fetch.sh <key> <owner/notebook-slug> '<regex on file path>' [dest-folder]
#   e.g. scripts/kaggle_fetch.sh ansh anshrkashyap/icra19-yolo8 'results/.*\.csv$'
#        scripts/kaggle_fetch.sh namrata namratasrinivasa/icra19-yolo9 'weights/best\.pt$' results/kaggle_fetch/yolo9
# Needs the newer CLI in .venv-kaggle (pip install kaggle==2.2.5 six python-dateutil). Takes 2-3 min per notebook:
# the output has thousands of dataset files and the CLI pages through them all to find the matches.
set -e
cd "$(dirname "$0")/.."
key="$1"; slug="$2"; pat="$3"; dest="${4:-results/kaggle_fetch/$(basename "$slug")}"
tok=$(grep "^$key *=" api_tokens | sed -E "s/^$key *= *([A-Za-z0-9_]+).*/\1/")
[ -n "$tok" ] || { echo "no token for '$key' in api_tokens"; exit 1; }
mkdir -p "$dest"
KAGGLE_API_TOKEN="$tok" ./.venv-kaggle/bin/kaggle kernels output "$slug" -p "$dest" --page-size 200 --file-pattern "$pat" 2>&1 | grep -v "outdated" | grep -v "^ *[0-9]*%" | grep -i "downloaded\|error"
echo "files in $dest:"; find "$dest" -type f | sed 's/^/  /'
