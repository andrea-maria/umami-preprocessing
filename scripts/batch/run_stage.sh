#!/usr/bin/env bash
# Runs one preprocessing stage inside the container. Called by slurm_batch.sh / condor_batch.sh.
set -e

usage() {
    cat <<EOF
Usage:
  run_stage.sh <config>
    # full chain (prep+resample+merge+norm+plot) with split=all

  run_stage.sh <config> normalise|normalize
  run_stage.sh <config> estimate
    # estimate_object_counts (for num_global_objects: auto)
  run_stage.sh <config> merge <split>
  run_stage.sh <config> plotting <split>
  run_stage.sh <config> prepare <component> <split>
  run_stage.sh <config> resampling <region> <split>
  run_stage.sh <config> fine_resampling <region> <component> <split>

  Reweighting chain (instead of prepare/resampling/merge):
  run_stage.sh <config> split_components <container>
    # --split-components --grid for one container, run in
    # <base_dir>/split-components/<container>; partial outputs of an earlier
    # attempt there are deleted first (UPP skips files that exist)
  run_stage.sh <config> reweight
    # builds split-components/organised-components.yaml once, then --rw
  run_stage.sh <config> rw_merge <split>
    # --rwm for one split; then normalise as usual
  run_stage.sh <config> rw_plots <split>
    # validation plots of the weights: <out_dir>/reweight_plots
EOF
}

if [ "$#" -eq 0 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    usage
    exit 2
fi

CONFIG="$(realpath "$1")"
shift

# --split-components/--rw/--rwm do not count as stages: without these flags UPP would also
# switch on every resampling stage
NO_RESAMPLING_STAGES=(--no-prep --no-resample --no-merge --no-norm --no-plot)

run_preprocess() {
    preprocess --config "${CONFIG}" "$@"
}

config_attr() {
    # Usage: config_attr <attribute> (resolved path of base_dir, out_dir, ...)
    python -c "import sys; from pathlib import Path
from upp.classes.preprocessing_config import PreprocessingConfig as C
print(getattr(C.from_file(Path(sys.argv[1]), 'train', skip_checks=True, skip_config_copy=True,
                          skip_auto_counts=True), sys.argv[2]))" "${CONFIG}" "$1"
}

need_args() {
    # Usage: need_args <n_required> <mode> "$@"
    local n_required="$1"
    local mode="$2"
    shift 2
    if [ "$#" -lt "$n_required" ]; then
        echo "ERROR: '$mode' needs ${n_required} argument(s), got $#." >&2
        usage
        exit 2
    fi
}

if [ "$#" -eq 0 ]; then
    echo "No mode given. Processing full chain."
    run_preprocess --prep --split=all
    run_preprocess --resample --split=all
    run_preprocess --merge --split=all
    run_preprocess --norm
    run_preprocess --plot --split=all
    exit 0
fi

MODE="$1"
shift

case "${MODE}" in
    normalise|normalize)
        echo "Normalisation selected. Processing..."
        run_preprocess --norm
        ;;

    estimate)
        echo "Estimating the available object counts. Processing..."
        estimate_object_counts --config "${CONFIG}"
        ;;

    merge)
        need_args 1 "merge" "$@"
        echo "Start merging for $1. Processing..."
        run_preprocess --merge --split "$1"
        ;;

    plotting)
        need_args 1 "plotting" "$@"
        echo "Plotting selected ($1). Processing..."
        run_preprocess --plot --split "$1"
        ;;

    prepare)
        need_args 2 "prepare" "$@"
        echo "Start preparation for $1 ($2). Processing..."
        # UPP_PREP_ARGS: extra preprocess flags, e.g. --skip-sample-check
        # shellcheck disable=SC2086
        run_preprocess --prep --component "$1" --split "$2" ${UPP_PREP_ARGS:-}
        ;;

    resampling)
        need_args 2 "resampling" "$@"
        echo "Start resampling for $1 ($2). Processing..."
        run_preprocess --resample --region "$1" --split "$2"
        ;;

    fine_resampling)
        need_args 3 "fine_resampling" "$@"
        echo "Start resampling for $2 ($3). Processing..."
        run_preprocess --resample --region "$1" --component "$2" --split "$3"
        ;;

    split_components)
        need_args 1 "split_components" "$@"
        out_dir="$(config_attr base_dir)/split-components/$1"
        echo "Splitting container $1 into ${out_dir}. Processing..."
        mkdir -p "${out_dir}"
        find "${out_dir}" -maxdepth 1 -name 'output_*' -type f -delete
        cd "${out_dir}"
        run_preprocess --split-components --grid --container "$1" "${NO_RESAMPLING_STAGES[@]}"
        ;;

    reweight)
        echo "Collecting the split components and computing the weights. Processing..."
        python -c "import sys; from pathlib import Path
from upp.stages.split_containers import SplitContainers
SplitContainers(Path(sys.argv[1])).create_meta_data()" "${CONFIG}"
        run_preprocess --rw "${NO_RESAMPLING_STAGES[@]}"
        ;;

    rw_merge)
        need_args 1 "rw_merge" "$@"
        echo "Merging the reweighted components for $1. Processing..."
        # the split's VDS collects every file in <out_dir>/<split>: drop those of an earlier attempt
        merge_dir="$(config_attr out_dir)/$1"
        if [ -d "${merge_dir}" ]; then
            find "${merge_dir}" -maxdepth 1 -name "pp_output_$1-full_*" -type f -delete
        fi
        run_preprocess --rwm --split "$1" "${NO_RESAMPLING_STAGES[@]}"
        ;;

    rw_plots)
        need_args 1 "rw_plots" "$@"
        echo "Plotting the reweighting closure for $1. Processing..."
        python -m upp.utils.plot_reweighting --config "${CONFIG}" --split "$1"
        ;;

    *)
        echo "Step '${MODE}' not supported!" >&2
        usage
        exit 2
        ;;
esac

echo "Done!"
