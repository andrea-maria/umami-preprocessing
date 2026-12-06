#!/usr/bin/env bash
# One node of the MOTH initial-training DAG (scripts/moth/initial_dag.sh). Runs in the el9
# image on a worker; sets up nothing itself (initial_prep.sh / initial_run.sh activate the venv).
#
# Usage:
#   initial_node.sh prep <group file>   initial_prep.sh job on every "<input> <output>" line of
#                                       the group whose output does not exist yet; the other
#                                       files go on after a failure, exit 1 if any failed
#   initial_node.sh <step>              initial_run.sh <step>: pairs, derive, jets or check
#
# A retry of a prep group therefore redoes only its missing files: an output appears only
# when complete (initial_prep.sh copies to .part and renames). DAG_RETRY (set by the DAG) is
# printed so that the log of each attempt says which one it is.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
usage() { sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }
[[ $# -ge 1 ]] || usage

echo "==== $(date) on $(hostname): $*, attempt $(( ${DAG_RETRY:-0} + 1 ))"
case "$1" in
    prep)
        [[ $# -eq 2 && -f "$2" ]] || usage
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
        done 3<"$2"
        echo "==== $(date): ${n_run} run, ${n_fail} failed, ${n_done} already done"
        [[ "${n_fail}" -eq 0 ]] || exit 1
        ;;
    pairs | derive | jets | check)
        [[ $# -eq 1 ]] || usage
        exec "${HERE}/initial_run.sh" "$1"
        ;;
    *)
        usage
        ;;
esac
