#!/usr/bin/env bash
# Write (and optionally submit) the HTCondor DAG of the MOTH initial-training preprocessing
# (README, MOTH sections 5-6) on NIKHEF:
#
#   prep_000 ... prep_N      initial_prep.sh on the lines of <upp_base>/prep.args (pairs and
#                            their jets), packed into groups of ~GROUP_GB of input
#     -> for each of the two independent chains, C = pairs (MOTH) and jets (b-tagger),
#        the stages of UPP's own batch mode (scripts/batch/run_stage.sh):
#        C_estimate                           estimate_object_counts
#          -> C_prep_<component>_<split>      --prep, one per component (class) and split
#            -> C_rs_<component>_<split>      --resample, after every C_prep_*_<split>
#              -> C_merge_<split>             --merge, after every C_rs_*_<split>
#                -> C_norm (after train), C_plot_<split>
#   pairs_merge_test, jets_merge_test -> check   test jets of the two taggers
#
# Nodes reading the dCache inputs are capped: at most MAX_PREP prep groups and MAX_READ
# estimate/prep/resampling nodes at a time.
#
# The nanny is DAGMan itself:
#   - every node is retried up to RETRIES times (default 3) when its job fails;
#   - a job held for 10 min is removed (periodic_remove), which fails the node and triggers
#     the retry instead of leaving the DAG waiting for ever;
#   - each retry asks for more memory: base x (1 + retry number);
#   - a prep retry redoes only the files of its group whose outputs are missing;
#   - when a node has used all its retries, the nodes that do not depend on it go on; then
#     DAGMan stops and writes a rescue DAG: `condor_submit_dag <dag>` resumes from it.
#
# Usage: initial_dag.sh <upp_base> [--submit]
#   <upp_base>/prep.args must exist (scripts/moth/initial_prep.sh args <out_base> <upp_base>);
#   rerun that first after a partial production: it lists only the missing outputs. An empty
#   prep.args gives a DAG without prep nodes.
#   Writes <upp_base>/dag/initial/{initial.dag,node.sub,groups/,logs/}; refuses a directory
#   with DAGMan files of an earlier submission (resume that one, or remove the directory).
# Settings (environment, defaults in brackets):
#   PAIRS_CFG, JETS_CFG [upp/configs/moth/initial/{pairs,jets}.yaml of this checkout]
#   GROUP_GB [5], MAX_PREP [4], MAX_READ [6], RETRIES [3]
#   memory in GB per first attempt: PREP_MEMORY [12], UPP_MEMORY [16]
set -euo pipefail

usage() { sed -n '2,36p' "$0" | sed 's/^# \{0,1\}//'; }
if [[ $# -lt 1 || "$1" == -h || "$1" == --help ]]; then
    usage
    exit 2
fi
UPP_BASE="$(realpath "$1")"
SUBMIT=0
[[ "${2:-}" == --submit ]] && SUBMIT=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
EL9_IMAGE="/cvmfs/atlas.cern.ch/repo/containers/fs/singularity/x86_64-almalinux9"
PAIRS_CFG="$(realpath "${PAIRS_CFG:-${REPO}/upp/configs/moth/initial/pairs.yaml}")"
JETS_CFG="$(realpath "${JETS_CFG:-${REPO}/upp/configs/moth/initial/jets.yaml}")"
GROUP_GB="${GROUP_GB:-5}"
MAX_PREP="${MAX_PREP:-4}"
MAX_READ="${MAX_READ:-6}"
RETRIES="${RETRIES:-3}"
PREP_MEMORY="${PREP_MEMORY:-12}"
UPP_MEMORY="${UPP_MEMORY:-16}"
UPP_VENV="${UPP_VENV:-/project/atlas/Users/amaria/umami-preprocessing/.venv}"
SPLITS=(train val test)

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

# ---- components (region, name) of a config, without the object-count estimate ----
components() {
    PYTHONPATH="${REPO}" "${UPP_VENV}/bin/python" - "$1" <<'EOF'
import sys
from pathlib import Path

from upp.classes.preprocessing_config import PreprocessingConfig as C

c = C.from_file(Path(sys.argv[1]), "train", skip_checks=True, skip_config_copy=True,
                skip_auto_counts=True)
for comp in c.components:
    print(comp.region.name, comp.name)
EOF
}

# ---- pack the prep.args lines into groups of ~GROUP_GB of input (in file order) ----
mapfile -t LINES < <(grep -v '^[[:space:]]*$' "${ARGS_FILE}" || true)
GROUPS_=()
PREP_DISK_KB=0
if [[ ${#LINES[@]} -gt 0 ]]; then
    echo "Reading the sizes of ${#LINES[@]} input files ..."
    mapfile -t SIZES < <(printf '%s\n' "${LINES[@]}" | cut -d' ' -f1 | xargs -d '\n' stat -c %s)
    limit=$((GROUP_GB * 1024 * 1024 * 1024))
    g=-1 acc=${limit}
    for i in "${!LINES[@]}"; do
        if ((acc >= limit)); then
            g=$((g + 1)) acc=0
            GROUPS_+=("$(printf 'prep_%03d' "${g}")")
            : >"${DAG_DIR}/groups/${GROUPS_[-1]}.args"
        fi
        echo "${LINES[$i]}" >>"${DAG_DIR}/groups/${GROUPS_[-1]}.args"
        acc=$((acc + SIZES[i]))
    done
    # scratch holds the input file and its two outputs: twice the largest input, plus margin
    largest=$(printf '%s\n' "${SIZES[@]}" | sort -n | tail -1)
    PREP_DISK_KB=$(((2 * largest / 1024) + 2 * 1024 * 1024))
fi

# ---- one submit file for every node ----
cat >"${DAG_DIR}/node.sub" <<EOF
# One node of the MOTH initial-training DAG (written by scripts/moth/initial_dag.sh)
universe              = vanilla
executable            = ${HERE}/initial_node.sh
arguments             = \$(args)
environment           = "DAG_RETRY=\$(retry) UPP_VENV=${UPP_VENV}"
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

chain() {  # chain <name> <config>: the UPP nodes of one config
    local c="$1" cfg="$2" region comp split cat i
    local -a comps=() regions=() preps rss train_preps=()
    while read -r region comp; do
        regions+=("${region}")
        comps+=("${comp}")
    done < <(components "${cfg}")
    [[ ${#comps[@]} -gt 0 ]] || { echo "ERROR: no components in ${cfg}" >&2; exit 2; }
    echo "# ---- ${c}: ${cfg} (${#comps[@]} components)"
    node "${c}_estimate" medium "${UPP_MEMORY}" 2000000 upp "${cfg}" estimate
    echo "CATEGORY ${c}_estimate read"
    if [[ ${#GROUPS_[@]} -gt 0 ]]; then
        echo "PARENT ${GROUPS_[*]} CHILD ${c}_estimate"
    fi
    for split in "${SPLITS[@]}"; do
        preps=() rss=()
        # test is never resampled but written in full: the longest jobs
        cat=medium
        [[ "${split}" == test ]] && cat=long
        for i in "${!comps[@]}"; do
            node "${c}_prep_${comps[$i]}_${split}" medium "${UPP_MEMORY}" 2000000 \
                upp "${cfg}" prepare "${comps[$i]}" "${split}"
            echo "CATEGORY ${c}_prep_${comps[$i]}_${split} read"
            preps+=("${c}_prep_${comps[$i]}_${split}")
            node "${c}_rs_${comps[$i]}_${split}" "${cat}" "${UPP_MEMORY}" 2000000 \
                upp "${cfg}" fine_resampling "${regions[$i]}" "${comps[$i]}" "${split}"
            echo "CATEGORY ${c}_rs_${comps[$i]}_${split} read"
            rss+=("${c}_rs_${comps[$i]}_${split}")
        done
        echo "PARENT ${c}_estimate CHILD ${preps[*]}"
        # the resampling of every split needs the histograms of the components, which only
        # the train --prep jobs write; and the prep of its own split
        [[ "${split}" == train ]] && train_preps=("${preps[@]}")
        if [[ "${split}" == train ]]; then
            echo "PARENT ${preps[*]} CHILD ${rss[*]}"
        else
            echo "PARENT ${train_preps[*]} ${preps[*]} CHILD ${rss[*]}"
        fi
        node "${c}_merge_${split}" "${cat}" "${UPP_MEMORY}" 2000000 upp "${cfg}" merge "${split}"
        echo "PARENT ${rss[*]} CHILD ${c}_merge_${split}"
        node "${c}_plot_${split}" medium "${UPP_MEMORY}" 2000000 upp "${cfg}" plotting "${split}"
        echo "PARENT ${c}_merge_${split} CHILD ${c}_plot_${split}"
    done
    node "${c}_norm" medium "${UPP_MEMORY}" 2000000 upp "${cfg}" normalise
    echo "PARENT ${c}_merge_train CHILD ${c}_norm"
}

{
    echo "# MOTH initial-training preprocessing, ${UPP_BASE} (scripts/moth/initial_dag.sh)"
    for g in "${GROUPS_[@]}"; do
        node "${g}" short "${PREP_MEMORY}" "${PREP_DISK_KB}" prep "${DAG_DIR}/groups/${g}.args"
        echo "CATEGORY ${g} dcache"
    done
    chain pairs "${PAIRS_CFG}"
    chain jets "${JETS_CFG}"
    node check short "${UPP_MEMORY}" 2000000 check "${PAIRS_CFG}" "${JETS_CFG}"
    echo "PARENT pairs_merge_test jets_merge_test CHILD check"
    echo "MAXJOBS dcache ${MAX_PREP}"
    echo "MAXJOBS read ${MAX_READ}"
} >"${DAG}"

n_nodes=$(grep -c '^JOB ' "${DAG}")
echo "Wrote ${DAG}: ${n_nodes} nodes (${#GROUPS_[@]} prep groups for ${#LINES[@]} file(s), then the pairs and jets chains, then check)"
CMD=(condor_submit_dag -batch-name moth-initial "${DAG}")
if [[ "${SUBMIT}" == 1 ]]; then
    "${CMD[@]}"
else
    echo "Submit with: ${CMD[*]}"
fi
