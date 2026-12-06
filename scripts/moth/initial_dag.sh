#!/usr/bin/env bash
# Write (and optionally submit) the HTCondor DAG of the MOTH initial-training preprocessing
# (README, MOTH sections 5-6) on NIKHEF:
#
#   prep_000 ... prep_N   initial_prep.sh on the lines of <upp_base>/prep.args, packed into
#                         groups of ~GROUP_GB of input; at most MAX_PREP at a time (dCache)
#     -> pairs            UPP batch A (MOTH)
#       -> derive         b-tagger jets from the MOTH pairs
#         -> jets         UPP batch B (b-tagger)
#           -> check      jet sets of the two taggers equal in every split
#
# The nanny is DAGMan itself:
#   - every node is retried up to RETRIES times (default 3) when its job fails;
#   - a held job is removed after 10 min (periodic_remove), which fails the node and
#     triggers the retry instead of leaving the DAG waiting for ever;
#   - each retry asks for more memory: base x (1 + retry number);
#   - a prep retry redoes only the files of its group whose output is missing;
#   - when a node has used all its retries, the nodes that do not depend on it go on; then
#     DAGMan stops and writes a rescue DAG: `condor_submit_dag <dag>` resumes from it.
#
# Usage: initial_dag.sh <upp_base> [--submit]
#   <upp_base>/prep.args must exist (scripts/moth/initial_prep.sh args <out_base> <upp_base>);
#   rerun that first after a partial production: it lists only the missing outputs. An empty
#   prep.args gives a DAG without prep nodes.
#   Writes <upp_base>/dag/initial/{initial.dag,node.sub,groups/,logs/}; refuses a directory
#   with DAGMan files of an earlier submission (resume that one, or remove the directory).
# Settings (environment, defaults in brackets): GROUP_GB [5], MAX_PREP [4], RETRIES [3],
#   memory in GB per first attempt: PREP_MEMORY [8], PAIRS_MEMORY [16], DERIVE_MEMORY [8],
#   JETS_MEMORY [16], CHECK_MEMORY [8].
set -euo pipefail

usage() { sed -n '2,31p' "$0" | sed 's/^# \{0,1\}//'; }
if [[ $# -lt 1 || "$1" == -h || "$1" == --help ]]; then
    usage
    exit 2
fi
UPP_BASE="$(realpath "$1")"
SUBMIT=0
[[ "${2:-}" == --submit ]] && SUBMIT=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EL9_IMAGE="/cvmfs/atlas.cern.ch/repo/containers/fs/singularity/x86_64-almalinux9"
GROUP_GB="${GROUP_GB:-5}"
MAX_PREP="${MAX_PREP:-4}"
RETRIES="${RETRIES:-3}"

ARGS_FILE="${UPP_BASE}/prep.args"
[[ -f "${ARGS_FILE}" ]] || {
    echo "ERROR: ${ARGS_FILE} not found: run scripts/moth/initial_prep.sh args first" >&2
    exit 2
}
DAG_DIR="${UPP_BASE}/dag/initial"
DAG="${DAG_DIR}/initial.dag"
if compgen -G "${DAG}.*" >/dev/null; then
    echo "ERROR: ${DAG_DIR} holds DAGMan files of an earlier submission." >&2
    echo "Resume it with: condor_submit_dag ${DAG}   (or remove ${DAG_DIR} to start over)" >&2
    exit 2
fi
rm -rf "${DAG_DIR}/groups"
mkdir -p "${DAG_DIR}/groups" "${DAG_DIR}/logs"

# ---- pack the prep.args lines into groups of ~GROUP_GB of input (in file order) ----
mapfile -t LINES < <(grep -v '^[[:space:]]*$' "${ARGS_FILE}" || true)
GROUPS_=()
if [[ ${#LINES[@]} -gt 0 ]]; then
    echo "Reading the sizes of ${#LINES[@]} input files ..."
    mapfile -t SIZES < <(printf '%s\n' "${LINES[@]}" | cut -d' ' -f1 | xargs -d '\n' stat -c %s)
    limit=$((GROUP_GB * 1024 * 1024 * 1024))
    g=-1 acc=${limit}
    for i in "${!LINES[@]}"; do
        if (( acc >= limit )); then
            g=$((g + 1)) acc=0
            GROUPS_+=("$(printf 'prep_%03d' "${g}")")
            : >"${DAG_DIR}/groups/${GROUPS_[-1]}.args"
        fi
        echo "${LINES[$i]}" >>"${DAG_DIR}/groups/${GROUPS_[-1]}.args"
        acc=$((acc + SIZES[i]))
    done
    # scratch holds the input file and its output: twice the largest input, plus margin
    largest=$(printf '%s\n' "${SIZES[@]}" | sort -n | tail -1)
    PREP_DISK_KB=$(( (2 * largest / 1024) + 2 * 1024 * 1024 ))
fi

# ---- one submit file for every node ----
cat >"${DAG_DIR}/node.sub" <<EOF
# One node of the MOTH initial-training DAG (written by scripts/moth/initial_dag.sh)
universe              = vanilla
executable            = ${HERE}/initial_node.sh
arguments             = \$(args)
environment           = "DAG_RETRY=\$(retry)"
initialdir            = ${DAG_DIR}
output                = ${DAG_DIR}/logs/\$(node).\$(ClusterId).out
error                 = ${DAG_DIR}/logs/\$(node).\$(ClusterId).err
log                   = ${DAG_DIR}/logs/initial.log
accounting_group      = atlas
+JobCategory          = "\$(category)"
request_cpus          = 1
# in MB; every retry asks for one more times the base
memory_total          = \$(memory_mb) * (1 + \$(retry))
request_memory        = \$INT(memory_total)M
request_disk          = \$(disk_kb)K
+SingularityImage     = "${EL9_IMAGE}"
+SingularityBindCVMFS = True
should_transfer_files = NO
# A held job never leaves the queue, so DAGMan would wait for ever. Remove it after 10 min
# held: the node then fails and DAGMan retries it (RETRY in the DAG). The hold reason stays
# in logs/initial.log.
periodic_remove       = (JobStatus == 5) && (time() - EnteredCurrentStatus > 600)
queue
EOF

node() {  # node <name> <category> <memory GB> <disk KB> <initial_node.sh args...>
    local name="$1" category="$2" memory="$3" disk="$4"
    shift 4
    printf 'JOB %s %s\n' "${name}" "${DAG_DIR}/node.sub"
    printf 'VARS %s node="%s" category="%s" memory_mb="%s" disk_kb="%s" retry="$(RETRY)" args="%s"\n' \
        "${name}" "${name}" "${category}" "$((memory * 1024))" "${disk}" "$*"
    printf 'RETRY %s %s\n' "${name}" "${RETRIES}"
}

{
    echo "# MOTH initial-training preprocessing, ${UPP_BASE} (scripts/moth/initial_dag.sh)"
    for g in "${GROUPS_[@]}"; do
        node "${g}" short "${PREP_MEMORY:-8}" "${PREP_DISK_KB}" prep "${DAG_DIR}/groups/${g}.args"
        echo "CATEGORY ${g} dcache"
    done
    node pairs long "${PAIRS_MEMORY:-16}" 2000000 pairs
    node derive medium "${DERIVE_MEMORY:-8}" 2000000 derive
    node jets medium "${JETS_MEMORY:-16}" 2000000 jets
    node check short "${CHECK_MEMORY:-8}" 2000000 check
    [[ ${#GROUPS_[@]} -gt 0 ]] && echo "PARENT ${GROUPS_[*]} CHILD pairs"
    echo "PARENT pairs CHILD derive"
    echo "PARENT derive CHILD jets"
    echo "PARENT jets CHILD check"
    echo "MAXJOBS dcache ${MAX_PREP}"
} >"${DAG}"

echo "Wrote ${DAG}: ${#GROUPS_[@]} prep node(s) for ${#LINES[@]} file(s), then pairs -> derive -> jets -> check"
CMD=(condor_submit_dag -batch-name moth-initial "${DAG}")
if [[ "${SUBMIT}" == 1 ]]; then
    "${CMD[@]}"
else
    echo "Submit with: ${CMD[*]}"
fi
