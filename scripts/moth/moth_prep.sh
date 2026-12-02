#!/usr/bin/env bash
# Prepare the MOTH (dump-pairs) files for UPP, one job per input file:
#   pairs: pairing.py flavour [--mass-window LOW HIGH] -> <base>/ntuples/pairs/<container>/<file>
#   jets:  pairing.py split                           -> <base>/ntuples/jets/<container>/<file>
#
# Usage:
#   moth_prep.sh args   <input_dir> <base_dir> [--force]  # write <base_dir>/prep.args, copy the class yaml
#   moth_prep.sh local  <base_dir>                          # run every line of prep.args here, in turn
#   moth_prep.sh submit <base_dir> [--dry-run]              # one HTCondor job per line of prep.args
#   moth_prep.sh job    <pairing.py args...>                # what each job runs
#
# <input_dir> holds the grid containers user.*.<DSID>.*_output.h5/ (directories of files).
# Outputs are written atomically (temporary file, then rename), so `args` after a partial run
# lists only the files still missing. Settings (environment, defaults in brackets):
#   PAIR_DSIDS [603404 801166 801167 801168 801169 601589]  samples for the pair tagger
#   JET_DSIDS  [801166 801167 801168 801169 601589]         samples for the per-jet b-tagger
#   MASS_WINDOW [empty]  optional pair_mass window "LOW HIGH" [MeV] applied already here; by
#                        default the window is only applied in UPP (global_cuts of pairs.yaml)
#   UPP_VENV   [/project/atlas/Users/amaria/umami-preprocessing/.venv]
#   MOTH_PAIRING [/project/atlas/Users/amaria/TDD/training-dataset-dumper/FTagDumper/python/pairing.py]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_DIR="$(cd "${SCRIPT_DIR}/../../upp/configs/moth" && pwd)"
PAIR_DSIDS="${PAIR_DSIDS:-603404 801166 801167 801168 801169 601589}"
JET_DSIDS="${JET_DSIDS:-801166 801167 801168 801169 601589}"
MASS_WINDOW="${MASS_WINDOW:-}"
UPP_VENV="${UPP_VENV:-/project/atlas/Users/amaria/umami-preprocessing/.venv}"
MOTH_PAIRING="${MOTH_PAIRING:-/project/atlas/Users/amaria/TDD/training-dataset-dumper/FTagDumper/python/pairing.py}"

usage() { sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }

write_args() {
    local input_dir="$1" base_dir="$2" force="${3:-}"
    local args_file="${base_dir}/prep.args" n_new=0 n_done=0
    mkdir -p "${base_dir}"
    cp "${CONFIG_DIR}/pair-classes.yaml" "${base_dir}/pair-classes.yaml"
    : > "${args_file}"
    add() {  # add <mode> <dsid list> <out subdir> [extra args]
        local mode="$1" dsids="$2" sub="$3" extra="${4:-}" dsid container file out
        for dsid in ${dsids}; do
            local found=0
            for container in "${input_dir}"/user.*."${dsid}".*_output.h5; do
                [[ -d "${container}" ]] || continue
                for file in "${container}"/*.h5; do
                    found=1
                    out="${base_dir}/ntuples/${sub}/$(basename "${container}")/$(basename "${file}")"
                    if [[ -e "${out}" && "${force}" != "--force" ]]; then
                        n_done=$((n_done + 1))
                        continue
                    fi
                    echo "${mode} ${file} ${out}${extra:+ ${extra}}" >> "${args_file}"
                    n_new=$((n_new + 1))
                done
            done
            if [[ "${found}" == 0 ]]; then
                echo "ERROR: no files for DSID ${dsid} in ${input_dir}" >&2
                exit 1
            fi
        done
    }
    add flavour "${PAIR_DSIDS}" pairs "${MASS_WINDOW:+--mass-window ${MASS_WINDOW}}"
    add split "${JET_DSIDS}" jets
    echo "${args_file}: ${n_new} job(s), ${n_done} output(s) already there"
}

run_job() {
    # shellcheck disable=SC1091
    source "${UPP_VENV}/bin/activate"
    echo "==== $(date) on $(hostname): pairing.py $*"
    python "${MOTH_PAIRING}" "$@"
    echo "==== done $(date)"
}

[[ $# -ge 1 ]] || usage
mode="$1"
shift
case "${mode}" in
    args)
        [[ $# -ge 2 ]] || usage
        write_args "$1" "$2" "${3:-}"
        ;;
    local)
        [[ $# -ge 1 ]] || usage
        while read -r -a line; do
            [[ ${#line[@]} -gt 0 ]] && run_job "${line[@]}"
        done < "$1/prep.args"
        ;;
    submit)
        [[ $# -ge 1 ]] || usage
        base_dir="$(cd "$1" && pwd)"
        n_jobs=$(grep -c . "${base_dir}/prep.args" || true)
        if [[ "${n_jobs}" == 0 ]]; then
            echo "Nothing to submit: ${base_dir}/prep.args is empty"
            exit 0
        fi
        mkdir -p "${base_dir}/logs/prep"
        cmd=(condor_submit "script=${SCRIPT_DIR}/moth_prep.sh" "logdir=${base_dir}/logs/prep"
             "${SCRIPT_DIR}/moth_prep.sub" -queue "args from ${base_dir}/prep.args")
        echo "Submitting ${n_jobs} job(s)"
        if [[ "${2:-}" == "--dry-run" ]]; then
            printf 'DRY-RUN: '; printf '%q ' "${cmd[@]}"; printf '\n'
        else
            "${cmd[@]}"
        fi
        ;;
    job)
        run_job "$@"
        ;;
    *)
        usage
        ;;
esac
