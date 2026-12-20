# Retrain memory check

Requirement 9 of [docs/REQUIREMENTS.md](../../docs/REQUIREMENTS.md): installing the retrain
update on a device uses at most a few hundred MB of real peak memory. This tool builds a
synthetic set at the real library's scale and measures the install on it; peak memory depends
on the set's scale (slots, lists, code size), not on what its vectors say, so the codes are
random bytes of the library's codec (`rot192-i8i4`).

```sh
cargo build --release --manifest-path tools/retrain_memory/Cargo.toml   # needs OTZARIA_FAISS_DIR
tools/retrain_memory/make_set.sh <binary> <python with tools/ivf/requirements.txt> <out>
tools/retrain_memory/measure.sh <binary> <out> <label> <limit MB, 0 to report> <result>
```

`make_set.sh` writes 11,532,847 base slots and a 337,665-slot delta, indexes them with
`tools/ivf/build_ivf.py` (4096 lists, non-residual SQ8; the delta on the base's quantizer),
installs the base vectorless and the delta, and makes a release with
`tools/ivf/retrain_ivf.py release`. `measure.sh` installs the release into a copy of the set —
on Linux under a 4 GB / 2-CPU cgroup with the page cache dropped — and records the peak
resident set (Linux `VmHWM`, macOS `ru_maxrss`, Windows `PeakWorkingSetSize`), the sampled
`RssAnon` and `RssFile` peaks, and the cgroup's `memory.peak` and `memory.events`.
[`.github/workflows/retrain-memory.yml`](../../.github/workflows/retrain-memory.yml) runs it on
every push to `ivf-nonresidual`, the set cached on the generator's hash, and fails above
256 MB or on any kill; the code before the bounded install is measured beside it for the
report.
