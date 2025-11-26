### `scripts/get_vg_images.sh`
```bash
#!/usr/bin/env bash
# Usage: bash scripts/get_vg_images.sh /path/to/datasets
set -euo pipefail
ROOT="${1:-$PWD}"
OUT="${ROOT}/VG"
mkdir -p "$OUT"
cd "$OUT"

urls=(
  "https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip"
  "https://cs.stanford.edu/people/rak248/VG_100K_2/images2.zip"
)

for u in "${urls[@]}"; do
  f="$(basename "$u")"
  if [ ! -f "$f" ]; then
    wget -q --show-progress -c "$u"
  else
    echo "Found $f, skipping download."
  fi
done

[ -d "VG_100K" ] || mkdir -p VG_100K
if [ -f images.zip ];   then unzip -q images.zip;   fi
if [ -f images2.zip ];  then unzip -q images2.zip;  fi
if [ -d VG_100K_2 ];    then mv -n VG_100K_2/* VG_100K/ 2>/dev/null || true; fi

echo "✅ VG images ready at: $OUT/VG_100K"
