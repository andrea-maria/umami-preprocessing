#!/usr/bin/env bash
# The UPP steps of the MOTH initial-training preprocessing (README, MOTH section 5), run here in
# one go, after initial_prep.sh has written the pair and jet files. On condor,
# scripts/moth/initial_dag.sh runs the same steps split into parallel jobs instead.
#
# Usage: initial_run.sh <step> [pairs.yaml] [jets.yaml]
#   pairs   UPP batch A (MOTH): estimate_object_counts, then preprocess --split all
#   jets    UPP batch B (b-tagger): estimate_object_counts, then preprocess --split all
#   check   test split: the jets of MOTH's test pairs == the b-tagger test jets (HH: a subset)
#   all     the three in turn (pairs and jets are independent of each other)
# Defaults: upp/configs/moth/initial/{pairs,jets}.yaml of this checkout.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../.." && pwd)"
STEP="${1:-}"
PAIRS_CFG="$(realpath "${2:-${REPO}/upp/configs/moth/initial/pairs.yaml}")"
JETS_CFG="$(realpath "${3:-${REPO}/upp/configs/moth/initial/jets.yaml}")"
UPP_VENV="${UPP_VENV-/project/atlas/Users/amaria/umami-preprocessing/.venv}"

usage() { sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }
[[ -n "${STEP}" ]] || usage

# shellcheck disable=SC1091
source "${UPP_VENV}/bin/activate"
# the venv has the main checkout installed (editable): use this checkout's upp
export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"

cfg_path() {  # cfg_path <config> <key under global>: absolute path (relative to base_dir)
    python - "$1" "$2" <<'EOF'
import sys
from pathlib import Path
import yaml

class Loader(yaml.SafeLoader):
    pass

Loader.add_constructor("!include", lambda loader, node: None)
cfg = yaml.load(open(sys.argv[1]), Loader=Loader)["global"]
base = Path(cfg["base_dir"])
value = Path(cfg[sys.argv[2]]) if sys.argv[2] != "base_dir" else base
print(value if value.is_absolute() else base / value)
EOF
}

outputs() {  # outputs <out_dir> <split>: the merged UPP output files of a split (no VDS)
    find "$1" -maxdepth 1 -name "pp_output_$2*" ! -name "*vds*" -type f | sort
}

run_pairs() {
    estimate_object_counts --config "${PAIRS_CFG}"
    preprocess --config "${PAIRS_CFG}" --split all
}

run_jets() {
    estimate_object_counts --config "${JETS_CFG}"
    preprocess --config "${JETS_CFG}" --split all
}

run_check() {
    local m j
    mapfile -t m < <(outputs "$(cfg_path "${PAIRS_CFG}" out_dir)" test)
    mapfile -t j < <(outputs "$(cfg_path "${JETS_CFG}" out_dir)" test)
    echo "== check test: ${#m[@]} MOTH file(s), ${#j[@]} b-tagger file(s)"
    [[ ${#m[@]} -gt 0 && ${#j[@]} -gt 0 ]] || { echo "ERROR: test outputs missing" >&2; exit 1; }
    python "${SCRIPT_DIR}/derive_jets.py" --check --pairs "${m[@]}" --jets "${j[@]}" \
        --superset-dsid 603404
}

case "${STEP}" in
    pairs) run_pairs ;;
    jets) run_jets ;;
    check) run_check ;;
    all) run_pairs; run_jets; run_check ;;
    *) usage ;;
esac
