#!/usr/bin/env bash
# PROBE-ONLY: stub sanity at 1/4/8 cams: base (6bbddf0 worktree, no probe) vs head (--other-probe), outputs compare + summary.
# usage: otherprobe_sanity.sh HEAD_WT BASE_WT LOGDIR [TICKS]
set -u
HEAD=$1; BASE=$2; L=$3; N=${4:-150}
PY="env PYTHONNOUSERSITE=1 /workspace/skeptic/venv312/bin/python"
mkdir -p "$L"
for c in 1 4 8; do
  $PY "$HEAD/scripts/otherprobe_stub.py" "$BASE" "$L/s_${c}c_base" $c $N 2>&1 | head -1
  $PY "$HEAD/scripts/otherprobe_stub.py" "$HEAD" "$L/s_${c}c_head" $c $N --probe 2>&1 | head -1
  echo "== compare ${c} cams: base vs head"
  $PY "$HEAD/scripts/otherprobe_compare.py" "$L/s_${c}c_base" "$L/s_${c}c_head"
done
$PY "$HEAD/scripts/otherprobe_summary.py" --json "$L/stub_summary.json" 1cam="$L/s_1c_head/ticks.jsonl" 4cam="$L/s_4c_head/ticks.jsonl" 8cam="$L/s_8c_head/ticks.jsonl"
# strict drop-free compare: short runs (30 ticks) so the writer queue never fills (a full queue drops rows, load dependent, on base too)
for c in 1 4 8; do
  $PY "$HEAD/scripts/otherprobe_stub.py" "$BASE" "$L/strict_${c}c_base" $c 30 2>&1 | head -1
  $PY "$HEAD/scripts/otherprobe_stub.py" "$HEAD" "$L/strict_${c}c_head" $c 30 --probe 2>&1 | head -1
  echo "== STRICT compare ${c} cams (30 ticks): base vs head"
  $PY "$HEAD/scripts/otherprobe_compare.py" "$L/strict_${c}c_base" "$L/strict_${c}c_head"
done
