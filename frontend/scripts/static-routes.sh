#!/usr/bin/env bash
# Copy index.html to each public route, so links work on hosts without rewrite rules (GitHub Pages).
set -euo pipefail
cd "${1:-dist}"
cp index.html 404.html
for route in results about showcase showcase/*/; do
  mkdir -p "$route"
  cp index.html "${route%/}/index.html"
done
