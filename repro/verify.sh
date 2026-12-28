#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for part in closed/audit closed/pro_sensitivity closed/fresh_sensitivity closed/robustness closed/correction history/check diagnosis/audit diagnosis/fresh_trace paired/paired paired/exposure paired/tasks paired/diagnostics paired/accounting paired/timing_split decisions/score decisions/strata; do
  out="$part.json"
  case "$part" in
    decisions/score) out=decisions/reference.json ;;
    history/check) out=history/audit.json ;;
    diagnosis/audit) out=diagnosis/report.json ;;
  esac
  if [[ "$part" == decisions/score ]]; then
    python3 -IB "$part.py" --reference >"$tmp/recomputed.json"
  else
    python3 -IB "$part.py" >"$tmp/recomputed.json"
  fi
  cmp "$tmp/recomputed.json" "$out"
  printf 'Verified %s\n' "$part"
done
python3 -IB paired/independent.py
