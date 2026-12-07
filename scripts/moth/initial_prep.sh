#!/usr/bin/env bash
# Step 1 of the MOTH initial-training preprocessing (README, MOTH section 5): run
# initial_prep.py on every input pair file, one job per file.
#
# Usage:
#   initial_prep.sh args  <out_base> <upp_base> [--force]  # write <upp_base>/prep.args, copy the class yamls
#   initial_prep.sh local <upp_base> [N]                   # run the first N (default all) lines here
#   initial_prep.sh job   <input> <output>                 # one job (= one line of prep.args):
#                                                          # the pairs output and its jets
#
# Each line of prep.args is "<input> <output>", with output
# <out_base>/ntuples/pairs/<container>/<input file name>. A job also writes the jets of the
# selected pairs (derive_jets.py) to the same path under ntuples/jets/ (jets_path below).
# `args` lists only inputs whose two outputs are not both there yet, so rerunning it after a
# partial run gives the missing ones.
# On condor, scripts/moth/initial_dag.sh packs the lines of prep.args into groups and runs
# them as DAG nodes (at most a few reading dCache at once).
#
# A job copies its input to local scratch (${_CONDOR_SCRATCH_DIR:-${TMPDIR:-/tmp}}), runs
# there and copies the output to <out_base> (.part, size check, rename): dCache files cannot
# be modified in place.
#
# Settings (environment, defaults in brackets; set to "" to skip a production):
#   MOTH2_DIR  [/dcache/atlas/amaria/h5/moth]            moth2 grid containers user.*.<DSID>.*_output.h5/
#   MOTH3_DIR  [/dcache/atlas/amaria/EJNT/h5/moth3]      moth3 folders mc23_13p6TeV.<DSID>.*/
#   MOTH2_DSIDS [603404 801166 801167 801168 801169]   HH->4b, inclusive JZ1-4
#   MOTH3_DSIDS [802067 800285 800286 800287]          b-filtered JZ1-4
#   PREP_ARGS  [empty]  extra initial_prep.py options, e.g. "--mjj 80 140 --pt 40 450"
#   UPP_VENV   [/project/atlas/Users/amaria/umami-preprocessing/.venv]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_DIR="$(cd "${SCRIPT_DIR}/../../upp/configs/moth" && pwd)"
MOTH2_DIR="${MOTH2_DIR-/dcache/atlas/amaria/h5/moth}"
MOTH3_DIR="${MOTH3_DIR-/dcache/atlas/amaria/EJNT/h5/moth3}"
MOTH2_DSIDS="${MOTH2_DSIDS-603404 801166 801167 801168 801169}"
MOTH3_DSIDS="${MOTH3_DSIDS-802067 800285 800286 800287}"
PREP_ARGS="${PREP_ARGS-}"
UPP_VENV="${UPP_VENV-/project/atlas/Users/amaria/umami-preprocessing/.venv}"
SCRATCH=""

usage() { sed -n '2,27p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }

write_args() {
    local out_base="$1" upp_base="$2" force="${3:-}"
    local args_file="${upp_base}/prep.args" n_new=0 n_done=0
    mkdir -p "${upp_base}"
    cp "${CONFIG_DIR}/pair-classes.yaml" "${CONFIG_DIR}/initial/jet-classes.yaml" "${upp_base}/"
    : > "${args_file}"
    add_containers() {  # add_containers <container directories>...; fails if no file found
        local container file out found=0
        for container in "$@"; do
            [[ -d "${container}" ]] || continue
            for file in "${container}"/*.h5; do
                [[ -e "${file}" ]] || continue
                found=1
                out="${out_base}/ntuples/pairs/$(basename "${container}")/$(basename "${file}")"
                if [[ -e "${out}" && -e "$(jets_path "${out}")" && "${force}" != "--force" ]]; then
                    n_done=$((n_done + 1))
                    continue
                fi
                echo "${file} ${out}" >> "${args_file}"
                n_new=$((n_new + 1))
            done
        done
        [[ "${found}" == 1 ]]
    }
    local dsid
    for dsid in ${MOTH2_DSIDS}; do
        add_containers "${MOTH2_DIR}"/user.*."${dsid}".*_output.h5 \
            || { echo "ERROR: no moth2 files for DSID ${dsid} in ${MOTH2_DIR}" >&2; exit 1; }
    done
    for dsid in ${MOTH3_DSIDS}; do
        add_containers "${MOTH3_DIR}"/mc23_13p6TeV."${dsid}".* \
            || { echo "ERROR: no moth3 files for DSID ${dsid} in ${MOTH3_DIR}" >&2; exit 1; }
    done
    echo "${args_file}: ${n_new} job(s), ${n_done} input(s) already done"
}

jets_path() {  # jets_path <pairs output>: the jets output next to it (ntuples/jets/...)
    local jets="${1/\/ntuples\/pairs\//\/ntuples\/jets\/}"
    if [[ "${jets}" == "$1" ]]; then
        echo "ERROR: output $1 is not under .../ntuples/pairs/" >&2
        exit 1
    fi
    echo "${jets}"
}

copy_out() {  # copy_out <local file> <destination>: .part, size check, rename
    local src="$1" dst="$2"
    local part
    part="${dst}.part.$(hostname).$$"
    mkdir -p "$(dirname "${dst}")"
    rm -f "${dst}"
    cp "${src}" "${part}"
    if [[ "$(stat -c %s "${src}")" != "$(stat -c %s "${part}")" ]]; then
        rm -f "${part}"
        echo "ERROR: size mismatch copying ${src} to ${part}" >&2
        exit 1
    fi
    mv "${part}" "${dst}"
}

cleanup() { [[ -n "${SCRATCH}" ]] && rm -rf "${SCRATCH}"; }

run_job() {
    [[ $# -eq 2 ]] || usage
    local input="$1" output="$2" jets
    jets="$(jets_path "${output}")"
    SCRATCH="$(mktemp -d "${_CONDOR_SCRATCH_DIR:-${TMPDIR:-/tmp}}/moth_prep.XXXXXX")"
    trap cleanup EXIT
    # shellcheck disable=SC1091
    source "${UPP_VENV}/bin/activate"
    echo "==== $(date) on $(hostname): ${input}"
    # read the input once from dCache, sequentially, into scratch
    cp "${input}" "${SCRATCH}/in.h5"
    # shellcheck disable=SC2086
    python "${SCRIPT_DIR}/initial_prep.py" "${SCRATCH}/in.h5" "${SCRATCH}/out.h5" \
        --source "${input}" ${PREP_ARGS}
    python "${SCRIPT_DIR}/derive_jets.py" --pairs "${SCRATCH}/out.h5" --jets "${SCRATCH}/jets.h5"
    # jets first: the pairs output then marks a finished job (initial_node.sh checks both)
    copy_out "${SCRATCH}/jets.h5" "${jets}"
    copy_out "${SCRATCH}/out.h5" "${output}"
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
        n="${2:-0}"
        i=0
        while read -r -a line; do
            [[ ${#line[@]} -gt 0 ]] || continue
            ( run_job "${line[@]}" )
            i=$((i + 1))
            if [[ "${n}" -gt 0 && "${i}" -ge "${n}" ]]; then break; fi
        done < "$1/prep.args"
        ;;
    job)
        run_job "$@"
        ;;
    *)
        usage
        ;;
esac
