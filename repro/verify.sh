#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for part in closed/audit closed/pro_sensitivity closed/fresh_sensitivity closed/robustness closed/correction history/check history/six_cells history/paired_failures history/request_groups history/placements replication/replication diagnosis/audit diagnosis/fresh_trace diagnosis/remaining paired/paired paired/exposure paired/tasks paired/diagnostics paired/accounting paired/timing_split paired/conditions decisions/score decisions/strata; do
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

python3 -IB ablation/recompute_independent.py > "$tmp/ablation.json"
cmp "$tmp/ablation.json" ablation/independently_checked.json
printf 'Verified paired ablation and Qwen reuse\n'

python3 -IB ablation/sensitivity.py > "$tmp/abl-extra.json"
cmp "$tmp/abl-extra.json" ablation/sensitivity.json
python3 -IB ablation/components.py

python3 -IB ablation/policies.py > "$tmp/abl-policies.json"
cmp "$tmp/abl-policies.json" ablation/policies.json
printf 'Verified exploratory policy differences\n'
python3 -IB history/free_rua.py > "$tmp/free.json"
cmp "$tmp/free.json" history/free_rua.json
printf 'Verified the historical Object comparison\n'
python3 -IB external/transfer/smoke.py
python3 -IB external/transfer/test_neutral.py
python3 -IB external/transfer/compare_outlines.py
python3 -IB external/transfer/test_terminal.py
python3 -IB external/test_statistics.py
python3 -IB external/replay.py
python3 -IB external/test_extra.py
python3 -IB external/test_joint.py
for analysis in independent descriptive extra neutral_verify program_verify joint costs program_tasks;do
  python3 -IB "external/$analysis.py" > "$tmp/$analysis.json"
  cmp "$tmp/$analysis.json" "external/reference/$analysis.json"
  printf 'Verified external %s\n' "$analysis"
done
python3 -IB external/role_counts.py > "$tmp/roles.json"
cmp "$tmp/roles.json" external/reference/role_counts.json
python3 -IB external/pixels.py > "$tmp/pixels.json"
cmp "$tmp/pixels.json" external/reference/pixels.json
printf 'Checked role annotation counts and renderer measurements\n'
python3 -IB scale/check_scale.py
python3 -IB scale/coverage_scale.py > "$tmp/coverage.json"
cmp "$tmp/coverage.json" scale/coverage.json
python3 -IB scale/references_scale.py > "$tmp/reference_scale.json"
cmp "$tmp/reference_scale.json" scale/references.json
printf 'Verified LIBERO and LIBERO-PRO task coverage and published aggregate comparisons\n'
python3 -IB release_check.py
python3 -IB scale/environment_inputs.py
python3 -IB external/transfer/smoke.py
python3 -IB benchmarks/controllers/test_policy.py
python3 -IB benchmarks/robotwin/test_route.py --synthetic
python3 -IB benchmarks/check.py
python3 -IB benchmarks/check.py --csv > "$tmp/benchmarks.csv"
cmp "$tmp/benchmarks.csv" benchmarks/results.csv
python3 -IB lean/replay.py
python3 -IB lean/test.py
printf 'All offline checks passed.\n'
