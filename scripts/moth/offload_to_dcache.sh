#!/usr/bin/env bash
# Move finished input files of the MOTH preprocessing from /data to dCache, leaving a symlink.
#
# Usage: offload_to_dcache.sh <base_dir> <dcache_base> [--dry-run]
#   e.g. offload_to_dcache.sh /data/atlas/users/amaria/upp/moth /dcache/atlas/amaria/upp/moth
#
# Every regular *.h5 file under <base_dir>/ntuples (outputs of moth_prep.sh; *.tmp files are
# still being written and the vds/ files are UPP's) is copied to the same relative path under
# <dcache_base>, read back and compared byte by byte, and only then replaced by a symlink to the
# copy, so UPP's patterns (which follow symlinks) still find it. Files already offloaded are
# symlinks and are skipped, so the script can be rerun at any time.
# dCache rules (see the dcache-safe-io skill): one file at a time, one sequential stream, no
# file is ever rewritten in place; a copy that does not match is deleted and the original kept.
set -euo pipefail

[[ $# -ge 2 ]] || { sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }
BASE="$(cd "$1" && pwd)"
DCACHE="$2"
DRY_RUN="${3:-}"

n_moved=0
n_failed=0
while IFS= read -r -d '' file; do
    rel="${file#"${BASE}"/}"
    dst="${DCACHE}/${rel}"
    size="$(stat -c %s "${file}")"
    if [[ "${DRY_RUN}" == "--dry-run" ]]; then
        echo "would move ${rel} (${size} B)"
        continue
    fi
    mkdir -p "$(dirname "${dst}")"
    if [[ -e "${dst}" ]]; then
        # left over from an interrupted earlier pass: keep it only if it is complete
        if [[ "$(stat -c %s "${dst}")" == "${size}" ]] && cmp -s "${file}" "${dst}"; then
            echo "$(date +%T) found complete copy of ${rel}"
        else
            echo "$(date +%T) removing incomplete copy of ${rel}"
            rm -f "${dst}"
        fi
    fi
    if [[ ! -e "${dst}" ]]; then
        cp "${file}" "${dst}"
    fi
    if [[ "$(stat -c %s "${dst}")" == "${size}" ]] && cmp -s "${file}" "${dst}"; then
        ln -s "${dst}" "${file}.lnk"
        mv -T "${file}.lnk" "${file}"
        n_moved=$((n_moved + 1))
        echo "$(date +%T) moved ${rel} ($((size / 1024 / 1024)) MiB)"
    else
        rm -f "${dst}"
        n_failed=$((n_failed + 1))
        echo "$(date +%T) ERROR: copy of ${rel} does not match, original kept" >&2
    fi
done < <(find "${BASE}/ntuples" -type f -name '*.h5' ! -path '*/vds/*' -print0 | sort -z)

echo "$(date +%T) offload pass done: ${n_moved} moved, ${n_failed} failed"
[[ "${n_failed}" == 0 ]]
