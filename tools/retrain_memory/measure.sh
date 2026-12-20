#!/usr/bin/env bash
# The retrain installed into a copy of the synthetic set, its peak memory measured — on
# Linux under a 4 GB / 2-CPU cgroup, cold cache — and written as JSON to <out>.json and to
# the job summary. With a limit in MB, fails when the peak resident set passes it or the
# kernel killed it; with 0, reports only and never fails.
# Usage: measure.sh <retrain-memory binary> <data dir> <label> <limit MB> <out>
set -uo pipefail
bin=$1 data=$2 label=$3 limit=$4 out=$5
set_dir="$data/run-set"
rm -rf "$set_dir"
cp -R "$data/set" "$set_dir"
manifest=$(ls "$data"/release/*.retrain.json)
df -h "$data" | tail -1

status=0
case "$(uname -s)" in
  Linux)
    sync
    echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
    # The result is written as the runner's user, on purpose.
    # shellcheck disable=SC2024
    sudo systemd-run --scope --quiet -p MemoryMax=4G -p AllowedCPUs=0,1 \
      --uid="$(id -u)" --gid="$(id -g)" -- "$bin" retrain "$set_dir" "$manifest" \
      > "$out.json" || status=$?
    ;;
  *)
    "$bin" retrain "$set_dir" "$manifest" > "$out.json" || status=$?
    ;;
esac
rm -rf "$set_dir"

summary=${GITHUB_STEP_SUMMARY:-/dev/stdout}
if [ "$status" -ne 0 ] || [ ! -s "$out.json" ]; then
  echo "{\"label\": \"$label\", \"failed\": $status}" > "$out.json"
  echo "**$label**: the retrain did not finish (exit $status; 137 is a kill — out of memory)" >> "$summary"
  [ "$limit" = 0 ] && exit 0
  exit 1
fi
"$(command -v python3 || command -v python)" - "$out.json" "$label" "$limit" "$summary" <<'EOF'
import json, sys
path, label, limit, summary = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
m = json.load(open(path))
m["label"] = label
json.dump(m, open(path, "w"))
row = (f"**{label}**: peak RSS {m['peak_rss_mb']:.0f} MB"
       f", RssAnon {m['rss_anon_peak_mb']:.0f} MB, RssFile {m['rss_file_peak_mb']:.0f} MB"
       f", cgroup memory.peak {m['cgroup_peak_mb'] and round(m['cgroup_peak_mb'])} MB"
       f", {m['elapsed_s']} s, events: {m['cgroup_events']}")
print(row)
open(summary, "a").write(row + "\n\n")
events = dict(zip(*[iter((m["cgroup_events"] or "").split())] * 2))
killed = int(events.get("oom_kill", 0)) > 0
if limit and (m["peak_rss_mb"] > limit or killed):
    print(f"FAILED: over the {limit:.0f} MB budget or killed", file=sys.stderr)
    sys.exit(1)
EOF
