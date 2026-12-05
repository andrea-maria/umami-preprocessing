#!/usr/bin/env bash
# Steps 2-5 of the MOTH initial-training preprocessing (README, MOTH section 5), after
# initial_prep.sh has written the pair files.
#
# Usage: initial_run.sh <step> [pairs.yaml] [jets.yaml]
#   pairs   UPP batch A (MOTH): estimate_object_counts, then preprocess --split all
#   derive  b-tagger jets = the jets of the MOTH pairs, per split and test sample:
#           <jets ntuple_dir>/jets-derived/<MOTH output name> (weight_kin; none for test)
#   jets    UPP batch B (b-tagger) on the derived jets: preprocess --split all
#   check   per split: the jets of the MOTH output pairs == the b-tagger output jets
#   all     the four in turn
# Defaults: upp/configs/moth/initial/{pairs,jets}.yaml of this checkout. Each step needs the
# previous one; the condor version (to be provided) runs them as DAG nodes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../.." && pwd)"
STEP="${1:-}"
PAIRS_CFG="$(realpath "${2:-${REPO}/upp/configs/moth/initial/pairs.yaml}")"
JETS_CFG="$(realpath "${3:-${REPO}/upp/configs/moth/initial/jets.yaml}")"
UPP_VENV="${UPP_VENV-/project/atlas/Users/amaria/umami-preprocessing/.venv}"

usage() { sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }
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

run_derive() {
    local moth_out jets_base split f weights
    moth_out="$(cfg_path "${PAIRS_CFG}" out_dir)"
    jets_base="$(cfg_path "${JETS_CFG}" ntuple_dir)/jets-derived"
    for split in train val test; do
        weights=()
        [[ "${split}" == test ]] && weights=(--no-weights)
        # one directory for all splits (UPP builds a VDS over it); the names carry the split
        mkdir -p "${jets_base}"
        local found=0
        while read -r f; do
            [[ -n "${f}" ]] || continue
            found=1
            echo "== derive ${split}: $(basename "${f}")"
            python "${SCRIPT_DIR}/derive_jets.py" --moth "${f}" \
                --jets "${jets_base}/$(basename "${f}")" "${weights[@]}"
        done < <(outputs "${moth_out}" "${split}")
        [[ "${found}" == 1 ]] || { echo "ERROR: no MOTH ${split} output in ${moth_out}" >&2; exit 1; }
    done
}

run_jets() {
    preprocess --config "${JETS_CFG}" --split all
}

run_check() {
    local moth_out jets_out split
    moth_out="$(cfg_path "${PAIRS_CFG}" out_dir)"
    jets_out="$(cfg_path "${JETS_CFG}" out_dir)"
    for split in train val test; do
        mapfile -t m < <(outputs "${moth_out}" "${split}")
        mapfile -t j < <(outputs "${jets_out}" "${split}")
        echo "== check ${split}: ${#m[@]} MOTH file(s), ${#j[@]} b-tagger file(s)"
        python "${SCRIPT_DIR}/derive_jets.py" --check --moth "${m[@]}" --jets "${j[@]}"
    done
}

case "${STEP}" in
    pairs) run_pairs ;;
    derive) run_derive ;;
    jets) run_jets ;;
    check) run_check ;;
    all) run_pairs; run_derive; run_jets; run_check ;;
    *) usage ;;
esac
