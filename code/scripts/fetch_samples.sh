#!/usr/bin/env bash
# Download the NCT-CRC-HE CRC-VAL-HE-7K tiles (Kather et al., Zenodo 1214456, CC BY 4.0; 942 MB of parquet) that the
# gate and held-out cases of tests/test_e2e_device.py read. Public but too large to ship, so they are fetched from
# the Hugging Face mirror 1aurent/NCT-CRC-HE at a pinned revision and sha256-checked into
# ${MIDNIGHT_DATA:-./data}/nct/data. The shipped samples in code/tt_midnight/samples need no download.
set -euo pipefail
DEST="${MIDNIGHT_DATA:-./data}/nct/data"
REPO="https://huggingface.co/datasets/1aurent/NCT-CRC-HE/resolve/97765ecb14bf11ce7bb8779a1097d187844a67cb"
mkdir -p "$DEST"

sha256() { if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

fetch() {  # fetch <path in the dataset repo> <sha256>
  local rel="$1" sum="$2" name
  name="$(basename "$rel")"
  if [ -f "$DEST/$name" ] && [ "$(sha256 "$DEST/$name")" = "$sum" ]; then
    echo "ok      $name"; return
  fi
  curl -fL --retry 3 -o "$DEST/$name.part" "$REPO/$rel"
  [ "$(sha256 "$DEST/$name.part")" = "$sum" ] || { echo "sha256 mismatch: $name" >&2; rm -f "$DEST/$name.part"; exit 1; }
  mv "$DEST/$name.part" "$DEST/$name"; echo "fetched $name"
}

fetch data/CRC_VAL_HE_7K-00000-of-00003-cce1097526b69125.parquet fc4aa78c380802f27e59a70b2f2877dc3d2b82ddc2b800d2ae76a3af39dd3a13
fetch data/CRC_VAL_HE_7K-00001-of-00003-fbb5de8b1164f4ea.parquet d607ebd6b861e3aec2ae2d457993f42222393abb9bdd994bd2ba7ff7cc68274a
fetch data/CRC_VAL_HE_7K-00002-of-00003-2009e87e0c48fccf.parquet d733e143f0c984d24262d7b98d30669a885e7a6e3fcb468105199b8ab64b86f3

echo "tiles in $DEST"
