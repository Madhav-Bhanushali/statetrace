#!/usr/bin/env bash
# Usage: scripts/set_doi.sh 10.5281/zenodo.1234567
# Replaces the DOI placeholder in every citation file with the real Zenodo DOI.
set -euo pipefail
doi="${1:?usage: $0 10.5281/zenodo.NNNNNNN}"
[[ "$doi" =~ ^10\.5281/zenodo\.[0-9]+$ ]] || { echo "not a Zenodo DOI: $doi" >&2; exit 1; }
cd "$(dirname "$0")/.."
files=(README.md MODEL_CARD.md MODEL_CARD_2B.md CITATION.cff .zenodo.json paper/main.tex)
sed -i "s#10\.5281/zenodo\.XXXXXXX#${doi}#g" "${files[@]}"
grep -n "$doi" "${files[@]}"
