#!/usr/bin/env bash
# Fetch a Civitai model file onto the machine that runs this script.
#
# Auth, either one (public models need neither):
#   CIVITAI_TOKEN   API key from the Civitai account settings -> appended as ?token=
#   CIVITAI_COOKIE  path to a Netscape cookie file            -> passed as -b
#
# Models flagged "login required" answer 307 to /login?reason=download-auth
# for every anonymous request, and a browser cookie export that only carries
# __Host-civ-token (identity token, no session) does not help either:
# /api/auth/session returns {} and /api/v1/me returns 401. In that case an API
# key is the only thing that works.
#
# Usage:
#   CIVITAI_TOKEN=xxxx ./fetch_civitai.sh <versionId> <outDir> [filename]
#   CIVITAI_TOKEN=xxxx ./fetch_civitai.sh 3354340 /root/autodl-fs/h3-loras resqor_lora_v1_500.safetensors
set -euo pipefail

VID=${1:?usage: fetch_civitai.sh <versionId> <outDir> [filename]}
OUT=${2:?usage: fetch_civitai.sh <versionId> <outDir> [filename]}
NAME=${3:-"civitai_${VID}.safetensors"}
BASE=${CIVITAI_BASE:-https://civitai.red}
PY=${H3_PYTHON:-python3}

mkdir -p "$OUT"
URL="$BASE/api/download/models/$VID"
if [ -n "${CIVITAI_TOKEN:-}" ]; then
  URL="$URL?token=$CIVITAI_TOKEN"
fi

args=(-L --fail -A 'Mozilla/5.0' -e "$BASE/models")
if [ -n "${CIVITAI_COOKIE:-}" ]; then
  args+=(-b "$CIVITAI_COOKIE")
fi

echo "GET $BASE/api/download/models/$VID -> $OUT/$NAME"
curl "${args[@]}" -o "$OUT/$NAME.part" \
  -w 'http %{http_code} size %{size_download} time %{time_total}s\n' "$URL"

SIZE=$(stat -c %s "$OUT/$NAME.part")
if [ "$SIZE" -lt 1000000 ]; then
  echo "too small ($SIZE bytes), probably an error page:"; head -c 300 "$OUT/$NAME.part"; echo
  exit 2
fi

HEADER=$("$PY" -c 'import struct,sys;print(struct.unpack("<Q",open(sys.argv[1],"rb").read(8))[0])' "$OUT/$NAME.part")
if [ "$HEADER" -le 0 ] || [ "$HEADER" -gt 100000000 ]; then
  echo "bad safetensors header length: $HEADER (file is not a safetensors?)"
  exit 3
fi

mv "$OUT/$NAME.part" "$OUT/$NAME"
echo "ok: $OUT/$NAME size=$SIZE header=${HEADER}B"
