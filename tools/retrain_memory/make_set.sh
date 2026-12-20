#!/usr/bin/env bash
# The synthetic set the retrain is measured on, built with the repo's own tools:
#   <out>/set       a vectorless base and a delta on its quantizer, installed
#   <out>/release   a retrain release of new centroids for both
# Usage: make_set.sh <retrain-memory binary> <python> <out> [slots [delta slots]]
set -euo pipefail
bin=$1 python=$2 out=$3
sizes=("${@:4}")
ivf="$(cd "$(dirname "$0")/../ivf" && pwd)"
work="$out/work"
rm -rf "$out"
mkdir -p "$work"

"$bin" gen "$work" ${sizes[@]+"${sizes[@]}"}
"$python" -I "$ivf/build_ivf.py" --segment "$work/base.oxv" --decode --no-residual
"$python" -I "$ivf/build_ivf.py" --segment "$work/delta.oxv" --decode \
    --base-index "$work/base.ivf.faiss"
vectorless=$("$bin" vlbase "$out/set" "$work/base.oxv" "$work/base.json" "$work/stripped")
"$bin" delta "$out/set" "$work/delta.oxv" "$work/delta.json" "$work/delta.ivf.faiss"
"$python" -I "$ivf/retrain_ivf.py" release \
    --segments "$work/base.oxv" "$work/delta.oxv" \
    --published "$vectorless" "$work/delta.oxv" \
    --index "$work/base.ivf.faiss" --decode --out-dir "$out/release" \
    --created-at 2026-12-20T00:00:00Z
rm -f "$out"/release/*.quantizer.ivf.*
rm -rf "$work" "$out/set/.lock"
du -sh "$out/set" "$out/release"
