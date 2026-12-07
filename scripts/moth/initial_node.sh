#!/usr/bin/env bash
# One node of the MOTH initial-training DAG (scripts/moth/initial_dag.sh). Runs in the el9
# image on a worker; sets up nothing itself (the scripts it calls activate the venv).
#
# Usage:
#   initial_node.sh prep <group file>     initial_prep.sh job on every "<input> <output>" line
#                                         of the group whose output does not exist yet; the
#                                         other files go on after a failure, exit 1 if any failed
#   initial_node.sh upp <config> <mode> [args...]
#                                         one UPP stage: scripts/batch/run_stage.sh <config>
#                                         <mode> [args...] (estimate, prepare, fine_resampling,
#                                         merge, normalise, plotting), without a container
#   initial_node.sh check <pairs.yaml> <jets.yaml>
#                                         initial_run.sh check (test jets of the two taggers)
#
# A retry of a prep group redoes only its missing files: a job writes the jets output first
# and the pairs output last, each complete or not at all (.part, then rename), so an existing
# pairs output means a finished file. DAG_RETRY (set by the DAG) is printed so that the log
# of each attempt says which one it is.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
usage() { sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }
[[ $# -ge 1 ]] || usage

echo "==== $(date) on $(hostname): $*, attempt $(( ${DAG_RETRY:-0} + 1 ))"
mode="$1"
shift
case "${mode}" in
    prep)
        [[ $# -eq 1 && -f "$1" ]] || usage
        n_done=0 n_run=0 n_fail=0
        # fd 3: the jobs must not read the group file from stdin
        while read -r input output <&3; do
            [[ -n "${input}" ]] || continue
            if [[ -e "${output}" ]]; then
                n_done=$((n_done + 1))
                continue
            fi
            n_run=$((n_run + 1))
            if ! "${HERE}/initial_prep.sh" job "${input}" "${output}"; then
                echo "FAILED: ${input}" >&2
                n_fail=$((n_fail + 1))
            fi
        done 3<"$1"
        echo "==== $(date): ${n_run} run, ${n_fail} failed, ${n_done} already done"
        [[ "${n_fail}" -eq 0 ]] || exit 1
        ;;
    upp)
        [[ $# -ge 2 ]] || usage
        export UPP_IMAGE=none
        export UPP_VENV="${UPP_VENV:-/project/atlas/Users/amaria/umami-preprocessing/.venv}"
        # The qcd samples mix a few big inclusive JZ files with hundreds of small b-filtered
        # ones on purpose: UPP's input sample check (object counts within a factor 10 across
        # the patterns of a sample) does not apply and would stop every --prep job.
        export UPP_PREP_ARGS="--skip-sample-check"
        # condor_batch.sh activates the venv and puts this checkout's upp first on PYTHONPATH
        exec "${REPO}/scripts/batch/condor_batch.sh" "$@"
        ;;
    check)
        [[ $# -eq 2 ]] || usage
        exec "${HERE}/initial_run.sh" check "$1" "$2"
        ;;
    *)
        usage
        ;;
esac
