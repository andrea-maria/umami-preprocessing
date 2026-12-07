"""Split a MOTH pairs file into the unique jets of its pairs (b-tagger inputs).

Run by scripts/moth/initial_prep.sh on every prepped pairs file (README, MOTH section 4):
the b-tagger jets are every jet that is in at least one pair passing the common selection,
written once. A jet is identified by (mcChannelNumber, eventNumber, jetPtRank);
``pairCount`` says in how many pairs of the file it appears. Both taggers are then resampled
independently by UPP (pairs.yaml, jets.yaml).

Output: ``jets`` (event fields of ``pairs`` and every ``<var>_0/_1`` as ``<var>``, plus
``pairCount``) and one dataset per ``pair_<name>`` (``<name>``: that jet's half of the
slots, without ``jet_slot``). The pair-level fields (pair_*, pairLabel, pairFlavour,
pairResonance*, class_label, ...) are dropped. Every jet must fall in one class of
upp/configs/moth/initial/jet-classes.yaml (resb = jetResonant 1; qcdb, qcdc, qcdl = truth b,
c, light with jetResonant 0); the class counts are printed.

``--check`` compares the jets of MOTH (UPP output) pairs with b-tagger (UPP output) jets, for
the test split (neither tagger resamples test): the sets must be equal, except for the
``--superset-dsid`` samples (HH), where the b-tagger may hold more jets. Its resb class is
every resonant jet of any selected pair, MOTH's signal only the label-3 (H->bb) pairs.

Usage:
  python derive_jets.py --pairs PAIRS_FILE --jets JETS_OUT
  python derive_jets.py --check --pairs MOTH_FILE... --jets JETS_FILE... [--superset-dsid D...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # UPP (ftag H5Writer) writes LZ4 through this plugin
import numpy as np
from initial_prep import Appender, write_atomic

# same compression as the UPP outputs
FILTERS = dict(hdf5plugin.LZ4())

KEY = ("mcChannelNumber", "eventNumber")
RANK = "jetPtRank"
PAIR_ONLY_PREFIXES = ("pair_", "pairLabel", "pairFlavour", "pairResonance", "pairCount")
PAIR_ONLY = {"class_label", "flavour_label"}
CLASSES = {"resb": 0, "qcdb": 1, "qcdc": 2, "qcdl": 3}


def jet_class(truth_label: np.ndarray, resonant: np.ndarray) -> np.ndarray:
    """Return the class index (CLASSES) of each jet, -1 if none applies."""
    cls = np.full(truth_label.shape, -1, dtype=np.int8)
    cls[(resonant == 0) & (truth_label == 0)] = CLASSES["qcdl"]
    cls[(resonant == 0) & (truth_label == 4)] = CLASSES["qcdc"]
    cls[(resonant == 0) & (truth_label == 5)] = CLASSES["qcdb"]
    cls[resonant == 1] = CLASSES["resb"]
    return cls


def jet_keys(pairs: h5py.Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (row, slot) of the first occurrence of each jet, and its pair count.

    Sorted by row, so that the jets can be read chunk by chunk.
    """
    cols = pairs.fields([*KEY, RANK + "_0", RANK + "_1"])[:]
    n = cols.shape[0]
    row = np.concatenate([np.arange(n), np.arange(n)])
    slot = np.repeat(np.array([0, 1], dtype=np.int8), n)
    keys = np.rec.fromarrays(
        [
            np.concatenate([cols[KEY[0]]] * 2).astype(np.int64),
            np.concatenate([cols[KEY[1]]] * 2).astype(np.int64),
            np.concatenate([cols[RANK + "_0"], cols[RANK + "_1"]]).astype(np.int64),
        ]
    )
    # stable sort by key, then the first entry of each key is its first (row, slot)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    first = np.ones(order.size, dtype=bool)
    first[1:] = sorted_keys[1:] != sorted_keys[:-1]
    group = np.cumsum(first) - 1
    count = np.bincount(group)
    pick = order[first]
    by_row = np.lexsort((slot[pick], row[pick]))
    return row[pick][by_row], slot[pick][by_row], count[by_row]


def derive(pairs_path: Path, out_path: Path, rows_per_chunk: int = 200_000) -> dict:
    """Write the unique jets of the pairs in `pairs_path` to `out_path`; return counts."""
    with h5py.File(pairs_path, "r") as src:
        pairs = src["pairs"]
        names = pairs.dtype.names
        stems = [n[:-2] for n in names if n.endswith("_0") and n[:-2] + "_1" in names]
        suffixed = {s + x for s in stems for x in ("_0", "_1")}
        event_fields = [
            n
            for n in names
            if n not in suffixed and n not in PAIR_ONLY and not n.startswith(PAIR_ONLY_PREFIXES)
        ]
        for need in ("HadronConeExclTruthLabelID", "jetResonant", RANK):
            if need not in stems:
                raise KeyError(f"{pairs_path}: no {need}_0/_1 in pairs")
        jet_dtype = np.dtype(
            [
                *((n, pairs.dtype[n]) for n in event_fields),
                *((s, pairs.dtype[s + "_0"]) for s in stems),
                ("pairCount", np.int32),
            ]
        )
        constituents = {}
        for name, obj in src.items():
            if name.startswith("pair_") and isinstance(obj, h5py.Dataset) and obj.ndim == 2:
                fields = [(n, obj.dtype[n]) for n in obj.dtype.names if n != "jet_slot"]
                constituents[name] = (name[len("pair_") :], np.dtype(fields), obj.shape[1] // 2)

        rows, slots, counts = jet_keys(pairs)

        # one pass for the jet variables
        jets = np.zeros(rows.size, dtype=jet_dtype)
        bounds = np.searchsorted(
            rows, np.arange(0, pairs.shape[0] + rows_per_chunk, rows_per_chunk)
        )
        for i, start in enumerate(range(0, pairs.shape[0], rows_per_chunk)):
            lo, hi = bounds[i], bounds[i + 1]
            chunk = pairs[start : start + rows_per_chunk]
            r, is_0 = rows[lo:hi] - start, slots[lo:hi] == 0
            for n in event_fields:
                jets[n][lo:hi] = chunk[n][r]
            for s in stems:
                jets[s][lo:hi] = np.where(is_0, chunk[s + "_0"][r], chunk[s + "_1"][r])
        jets["pairCount"] = counts
        cls = jet_class(jets["HadronConeExclTruthLabelID"], jets["jetResonant"])
        if (cls < 0).any():
            bad = np.unique(jets["HadronConeExclTruthLabelID"][cls < 0])
            raise ValueError(
                f"{pairs_path}: {int((cls < 0).sum())} jets in no class (labels {bad})"
            )
        summary: dict[str, Any] = {
            "pairs": int(pairs.shape[0]),
            "jets": int(rows.size),
            "classes": {k: int((cls == v).sum()) for k, v in CLASSES.items()},
        }

        def fill(out):
            out.attrs["derive_jets"] = json.dumps({"source": str(pairs_path), **summary})
            app = Appender(out, "jets", jet_dtype, (), pairs, FILTERS)
            app.append(jets)
            for name, (new, dtype, k) in constituents.items():
                capp = Appender(out, new, dtype, (k,), src[name], FILTERS)
                for i, start in enumerate(range(0, pairs.shape[0], rows_per_chunk)):
                    lo, hi = bounds[i], bounds[i + 1]
                    if lo == hi:
                        continue
                    cons = src[name][start : start + rows_per_chunk]
                    r, is_0 = rows[lo:hi] - start, slots[lo:hi] == 0
                    half = np.zeros((hi - lo, k), dtype=dtype)
                    for n in dtype.names:
                        half[n][is_0] = cons[n][r[is_0], :k]
                        half[n][~is_0] = cons[n][r[~is_0], k:]
                    capp.append(half)

        write_atomic(out_path, fill)
    return summary


def _keys(rows: np.ndarray, rank: str) -> np.ndarray:
    """Return the (mcChannelNumber, eventNumber, jetPtRank) records of `rows`."""
    return np.rec.fromarrays([rows[f].astype(np.int64) for f in (*KEY, rank)])


def check(
    moth_paths: list[Path], jets_paths: list[Path], superset_dsids: tuple[int, ...] = ()
) -> dict:
    """Compare the set of jets of the MOTH pairs with the set of b-tagger jets.

    Equal sets are required, except for the `superset_dsids` samples, where every jet of the
    MOTH pairs must be a b-tagger jet but the b-tagger may have more.
    """
    pair_keys, jet_keys_ = [], []
    for p in moth_paths:
        with h5py.File(p, "r") as f:
            c = f["pairs"].fields([*KEY, RANK + "_0", RANK + "_1"])[:]
            pair_keys += [_keys(c, RANK + s) for s in ("_0", "_1")]
    for p in jets_paths:
        with h5py.File(p, "r") as f:
            jet_keys_.append(_keys(f["jets"].fields([*KEY, RANK])[:], RANK))
    a = np.unique(np.concatenate(pair_keys))
    jk = np.concatenate(jet_keys_)
    b = np.unique(jk)
    extra = np.setdiff1d(b, a)
    in_superset = np.isin(extra["f0"], np.asarray(superset_dsids, dtype=np.int64))
    result = {
        "jets_of_pairs": int(a.size),
        "btag_jets": int(jk.size),
        "btag_duplicates": int(jk.size - b.size),
        "btag_not_in_pairs": int((~in_superset).sum()),
        "btag_not_in_pairs_allowed": int(in_superset.sum()),
        "pair_jets_not_in_btag": int(np.setdiff1d(a, b).size),
    }
    result["ok"] = (
        result["btag_duplicates"] == 0
        and result["btag_not_in_pairs"] == 0
        and result["pair_jets_not_in_btag"] == 0
    )
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--check", action="store_true", help="compare MOTH pairs file(s) and jets file(s)"
    )
    parser.add_argument("--pairs", type=Path, nargs="+", required=True, help="pairs file(s)")
    parser.add_argument(
        "--jets", type=Path, nargs="+", required=True, help="jets output / file(s) to check"
    )
    parser.add_argument(
        "--superset-dsid",
        type=int,
        nargs="*",
        default=[],
        help="--check: samples where the b-tagger may hold jets that are in no MOTH pair",
    )
    args = parser.parse_args(argv)
    if args.check:
        result = check(args.pairs, args.jets, tuple(args.superset_dsid))
        print(json.dumps(result))
        if not result["ok"]:
            raise SystemExit(1)
        return
    if len(args.pairs) != 1 or len(args.jets) != 1:
        parser.error("deriving takes one --pairs file and one --jets output")
    args.jets[0].parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(derive(args.pairs[0], args.jets[0])))


if __name__ == "__main__":
    main()
