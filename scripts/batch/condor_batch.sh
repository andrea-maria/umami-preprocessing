#!/usr/bin/env bash
# HTCondor job executable: starts the container on the worker node.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Prefer the CVMFS-unpacked image when available, fall back to the registry
DEFAULT_IMAGE="/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/aft/training-images/upp-images/upp:latest"
if [[ ! -e "${DEFAULT_IMAGE}" ]]; then
    DEFAULT_IMAGE="docker://gitlab-registry.cern.ch/aft/training-images/upp-images/upp:latest"
fi
IMAGE="${UPP_IMAGE:-${DEFAULT_IMAGE}}"
BINDS="${UPP_BINDS:-/home,/tmp}"

# UPP_IMAGE=none: no container, run with a local installation (UPP_VENV, if set, is activated).
# The upp package of the checkout these scripts belong to comes first on PYTHONPATH, so a job
# runs the code of that checkout (e.g. a git worktree) whichever one the venv has installed.
if [[ "${IMAGE}" == "none" ]]; then
    if [[ -n "${UPP_VENV:-}" ]]; then
        # shellcheck disable=SC1091
        source "${UPP_VENV}/bin/activate"
    fi
    REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
    export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
    exec "${SCRIPT_DIR}/run_stage.sh" "$@"
fi

apptainer exec --contain --pwd "${PWD}" -B "${BINDS}" -B "${PWD}" -B "${SCRIPT_DIR}" \
    "${IMAGE}" "${SCRIPT_DIR}/run_stage.sh" "$@"
