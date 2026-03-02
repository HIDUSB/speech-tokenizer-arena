#!/usr/bin/env bash
# Fetch a tiny subset of LibriSpeech test-clean for quick benchmarking.
# Downloads ~50MB and drops .flac files under data/librispeech_samples/.
set -euo pipefail

OUT="${1:-data/librispeech_samples}"
TMP="$(mktemp -d)"
TARBALL="test-clean.tar.gz"
URL="https://www.openslr.org/resources/12/${TARBALL}"

mkdir -p "$OUT"

echo "[fetch] downloading LibriSpeech test-clean (~330MB tarball)..."
curl -L --progress-bar -o "${TMP}/${TARBALL}" "${URL}"

echo "[fetch] extracting first 50 files..."
tar -xzf "${TMP}/${TARBALL}" -C "${TMP}"

i=0
# shellcheck disable=SC2044
for f in $(find "${TMP}/LibriSpeech/test-clean" -name "*.flac" | sort); do
    i=$((i + 1))
    cp "$f" "$OUT/$(basename "$f" .flac).flac"
    if [ "$i" -ge 50 ]; then break; fi
done

rm -rf "${TMP}"
echo "[fetch] wrote ${i} clips -> ${OUT}"
