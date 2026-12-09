#!/usr/bin/env bash
# Download every pending Civitai LoRA listed in a TSV onto this machine.
#
# TSV columns: versionId<TAB>filename<TAB>civitaiModelId<TAB>note
# Lines starting with '#' are ignored.
#
# Usage:
#   CIVITAI_TOKEN=xxxx ./fetch_civitai_batch.sh data/loras/pending-downloads.tsv /root/autodl-fs/h3-loras
set -euo pipefail

LIST=${1:?usage: fetch_civitai_batch.sh <list.tsv> <outDir>}
OUT=${2:?usage: fetch_civitai_batch.sh <list.tsv> <outDir>}
HERE=$(cd "$(dirname "$0")" && pwd)

: "${CIVITAI_TOKEN:?set CIVITAI_TOKEN to a Civitai API key (anonymous cookie exports do not authorise protected models)}"

ok=0; fail=0
while IFS=$'\t' read -r vid name model note; do
  case "$vid" in ''|\#*) continue ;; esac
  echo "--- $name ($model) version=$vid"
  if [ -f "$OUT/$name" ]; then
    echo "    already present, skip"
    ok=$((ok+1)); continue
  fi
  if CIVITAI_TOKEN="$CIVITAI_TOKEN" "$HERE/fetch_civitai.sh" "$vid" "$OUT" "$name"; then
    ok=$((ok+1))
  else
    echo "    FAILED: $name"; fail=$((fail+1))
  fi
done < "$LIST"

echo
echo "done: ok=$ok failed=$fail  -> $OUT"
[ "$fail" -eq 0 ]
