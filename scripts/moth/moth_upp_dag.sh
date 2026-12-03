#!/usr/bin/env bash
# Write (and optionally submit) the HTCondor DAG of a UPP reweighting production on NIKHEF:
#
#   split_<i> (one per input container, at most 2 at a time: inputs are dCache symlinks)
#     -> rw (organised-components.yaml + histograms.h5)
#       -> rwm_train, rwm_val, rwm_test
#            rwm_train -> norm (norm_dict.yaml, class_dict.yaml)
#            rwm_val   -> plot_val (<out_dir>/reweight_plots)
#
# Every node runs scripts/batch/condor_batch.sh -> run_stage.sh of this checkout (its upp
# comes first on PYTHONPATH) in the el9 image. A node deletes its partial outputs before it
# starts, so a failed DAG can be resumed with the rescue DAG: rerun the printed
# condor_submit_dag command.
#
# Usage: moth_upp_dag.sh <config.yaml> [--submit]
#   Writes <base_dir>/dag/<config-name>/{node.sub,upp.dag,logs/}; refuses to overwrite a
#   DAG directory that has DAGMan files (remove it, or resume it with condor_submit_dag).
# Resources (override via environment): SPLIT_MEMORY (8 GB), RW_MEMORY (16 GB),
#   RWM_MEMORY (16 GB per merge process), NORM_MEMORY (8 GB), PLOT_MEMORY (8 GB)
set -euo pipefail

usage() { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; }
if [ "$#" -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    usage
    exit 2
fi
CONFIG="$(realpath "$1")"
SUBMIT=0
if [ "${2:-}" = "--submit" ]; then
    SUBMIT=1
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${HERE}/../.." && pwd)"
set +u
# shellcheck disable=SC1091
source "${HERE}/nikhef.env"
set -u
EL9_IMAGE="/cvmfs/atlas.cern.ch/repo/containers/fs/singularity/x86_64-almalinux9"

read -r BASE_DIR NTUPLE_DIR MERGE_NUM_PROC < <(python -c "import sys; from pathlib import Path
from upp.classes.preprocessing_config import PreprocessingConfig as C
c = C.from_file(Path(sys.argv[1]), 'train', skip_checks=True, skip_config_copy=True,
                skip_auto_counts=True)
assert c.rw_config is not None, 'config has no reweighting block'
print(c.base_dir, c.ntuple_dir, c.rw_config.merge_num_proc)" "${CONFIG}")
mapfile -t CONTAINERS < <(list_components --config "${CONFIG}" --containers)
if [ "${#CONTAINERS[@]}" -eq 0 ]; then
    echo "ERROR: no input containers in ${CONFIG}" >&2
    exit 2
fi
for c in "${CONTAINERS[@]}"; do
    if [ ! -d "${NTUPLE_DIR}/${c}" ]; then
        echo "ERROR: input container directory ${NTUPLE_DIR}/${c} not found" >&2
        exit 2
    fi
    # pairing.py writes <file>.tmp and renames it when done: a .tmp means an unfinished prep
    if compgen -G "${NTUPLE_DIR}/${c}/*.tmp" >/dev/null; then
        echo "ERROR: ${NTUPLE_DIR}/${c} has unfinished *.tmp files (prep not done)" >&2
        exit 2
    fi
done

NAME="$(basename "${CONFIG%.*}")"
DAG_DIR="${BASE_DIR}/dag/${NAME}"
DAG="${DAG_DIR}/upp.dag"
if compgen -G "${DAG}.*" >/dev/null; then
    echo "ERROR: ${DAG_DIR} holds DAGMan files of an earlier submission." >&2
    echo "Resume it with: condor_submit_dag ${DAG}" >&2
    exit 2
fi
mkdir -p "${DAG_DIR}/logs"

cat >"${DAG_DIR}/node.sub" <<EOF
# One UPP stage (written by scripts/moth/moth_upp_dag.sh)
universe              = vanilla
executable            = ${REPO_DIR}/scripts/batch/condor_batch.sh
arguments             = \$(args)
environment           = "UPP_IMAGE=none UPP_VENV=${UPP_VENV}"
initialdir            = ${DAG_DIR}
output                = ${DAG_DIR}/logs/\$(node).\$(ClusterId).out
error                 = ${DAG_DIR}/logs/\$(node).\$(ClusterId).err
log                   = ${DAG_DIR}/logs/upp.log
accounting_group      = atlas
+JobCategory          = "\$(category)"
request_cpus          = \$(cpus)
request_memory        = \$(memory)
+SingularityImage     = "${EL9_IMAGE}"
+SingularityBindCVMFS = True
should_transfer_files = NO
queue
EOF

node() {
    # Usage: node <name> <category> <cpus> <memory> <run_stage args...>
    local name="$1" category="$2" cpus="$3" memory="$4"
    shift 4
    printf 'JOB %s %s\n' "${name}" "${DAG_DIR}/node.sub"
    printf 'VARS %s node="%s" category="%s" cpus="%s" memory="%s" args="%s %s"\n' \
        "${name}" "${name}" "${category}" "${cpus}" "${memory}" "${CONFIG}" "$*"
}

RWM_MEMORY_TOTAL="$(( ${RWM_MEMORY:-16} * MERGE_NUM_PROC )) GB"
{
    echo "# UPP reweighting DAG for ${CONFIG}"
    split_nodes=()
    for i in "${!CONTAINERS[@]}"; do
        node "split_${i}" medium 1 "${SPLIT_MEMORY:-8} GB" split_components "${CONTAINERS[$i]}"
        echo "CATEGORY split_${i} dcache"
        split_nodes+=("split_${i}")
    done
    node rw medium 1 "${RW_MEMORY:-16} GB" reweight
    for split in train val test; do
        node "rwm_${split}" medium "${MERGE_NUM_PROC}" "${RWM_MEMORY_TOTAL}" rw_merge "${split}"
    done
    node norm short 1 "${NORM_MEMORY:-8} GB" normalise
    node plot_val short 1 "${PLOT_MEMORY:-8} GB" rw_plots val
    echo "PARENT ${split_nodes[*]} CHILD rw"
    echo "PARENT rw CHILD rwm_train rwm_val rwm_test"
    echo "PARENT rwm_train CHILD norm"
    echo "PARENT rwm_val CHILD plot_val"
    echo "MAXJOBS dcache 2"
} >"${DAG}"

echo "Wrote ${DAG} (${#CONTAINERS[@]} split nodes) and ${DAG_DIR}/node.sub"
CMD=(condor_submit_dag -batch-name "upp-${NAME}" "${DAG}")
if [ "${SUBMIT}" = "1" ]; then
    "${CMD[@]}"
else
    echo "Submit with: ${CMD[*]}"
fi
