"""Derive the b-tagger jets from the MOTH (pair) UPP output.

Both trainings then use the same jets (README, MOTH section 4). For one MOTH output file
(one split, e.g. pp_output_train.h5), write every jet of its pairs exactly once: a jet is
identified by (mcChannelNumber, eventNumber, jetPtRank). Hence
- every b-tagger jet belongs to at least one MOTH pair of the same split, and
- both jets of every MOTH pair are b-tagger jets of that split.
Pairs drawn several times by the importance sampling give their jets once; ``pairCount``
says in how many rows of the MOTH file the jet appears.

Output: ``jets`` (event fields of ``pairs`` and every ``<var>_0/_1`` as ``<var>``, plus
``pairCount`` and ``weight_kin``) and one dataset per ``pair_<name>`` (``<name>``: that
jet's half of the slots, without ``jet_slot``). The pair-level fields (pair_*, pairLabel,
pairFlavour, pairResonance*, class_label, ...) are dropped.

``weight_kin``: the b-tagger classes cannot be resampled without breaking the jet
correspondence, so their kinematics are equalised with weights instead. Classes
(as in upp/configs/moth/initial/jet-classes.yaml): resb = jetResonant 1, qcdb = truth b,
qcdc = truth c, qcdl = light, all with jetResonant 0. Each class is weighted to the resb
distribution in (pt_btagJes, absEta_btagJes, mass) with the bins below, and normalised so
that every class has the total weight of resb (resb itself has weight 1). Jets in a bin
where resb has none get weight 0.

Usage:
  python derive_jets.py --moth MOTH_FILE --jets JETS_OUT [--no-weights]
  python derive_jets.py --check --moth MOTH_FILE... --jets JETS_FILE...  # sets must be equal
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
# same bins as the old jets.yaml resampling; the first and last bins are open-ended
WEIGHT_BINS = {
    "pt_btagJes": np.concatenate(
        [[-np.inf], np.linspace(20e3, 200e3, 19), np.linspace(250e3, 500e3, 6), [np.inf]]
    ),
    "absEta_btagJes": np.concatenate([np.linspace(0, 2.5, 6), [np.inf]]),
    "mass": np.concatenate([[-np.inf], np.linspace(5e3, 60e3, 12), [100e3, np.inf]]),
}


def jet_class(truth_label: np.ndarray, resonant: np.ndarray) -> np.ndarray:
    """Return the class index (CLASSES) of each jet, -1 if none applies."""
    cls = np.full(truth_label.shape, -1, dtype=np.int8)
    cls[(resonant == 0) & (truth_label == 0)] = CLASSES["qcdl"]
    cls[(resonant == 0) & (truth_label == 4)] = CLASSES["qcdc"]
    cls[(resonant == 0) & (truth_label == 5)] = CLASSES["qcdb"]
    cls[resonant == 1] = CLASSES["resb"]
    return cls


def kinematic_weights(jets: np.ndarray, cls: np.ndarray) -> tuple[np.ndarray, dict]:
    """Return per-jet weights equalising each class to resb, and a summary."""
    idx = tuple(
        np.clip(np.digitize(jets[v].astype(np.float64), b) - 1, 0, len(b) - 2)
        for v, b in WEIGHT_BINS.items()
    )
    shape = tuple(len(b) - 1 for b in WEIGHT_BINS.values())
    flat = np.ravel_multi_index(idx, shape)
    n_bins = int(np.prod(shape))
    target = np.bincount(flat[cls == 0], minlength=n_bins).astype(np.float64)
    n_target = target.sum()
    weights = np.zeros(len(jets), dtype=np.float32)
    summary = {}
    for name, c in CLASSES.items():
        sel = cls == c
        if not sel.any():
            continue
        if c == 0:
            weights[sel] = 1.0
        else:
            hist = np.bincount(flat[sel], minlength=n_bins).astype(np.float64)
            ratio = np.divide(target, hist, out=np.zeros(n_bins), where=hist > 0)
            w = ratio[flat[sel]]
            if w.sum() > 0:
                w *= n_target / w.sum()
            weights[sel] = w
        w = weights[sel]
        summary[name] = {
            "jets": int(sel.sum()),
            "sum_w": float(w.sum()),
            "max_w": float(w.max()),
            "zero_w_frac": float((w == 0).mean()),
            "n_eff": float(w.sum() ** 2 / max((w.astype(np.float64) ** 2).sum(), 1e-30)),
        }
    return weights, summary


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


def derive(
    moth_path: Path, out_path: Path, weights: bool = True, rows_per_chunk: int = 200_000
) -> dict:
    with h5py.File(moth_path, "r") as src:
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
                raise KeyError(f"{moth_path}: no {need}_0/_1 in pairs (add it to the variables)")
        jet_dtype = np.dtype(
            [
                *((n, pairs.dtype[n]) for n in event_fields),
                *((s, pairs.dtype[s + "_0"]) for s in stems),
                ("pairCount", np.int32),
                ("weight_kin", np.float32),
            ]
        )
        constituents = {}
        for name, obj in src.items():
            if name.startswith("pair_") and isinstance(obj, h5py.Dataset) and obj.ndim == 2:
                fields = [(n, obj.dtype[n]) for n in obj.dtype.names if n != "jet_slot"]
                constituents[name] = (name[len("pair_") :], np.dtype(fields), obj.shape[1] // 2)

        rows, slots, counts = jet_keys(pairs)

        # one pass for the jet variables (needed in full for the weights)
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
            raise ValueError(f"{moth_path}: {int((cls < 0).sum())} jets in no class (labels {bad})")
        summary: dict[str, Any] = {"pairs": int(pairs.shape[0]), "jets": int(rows.size)}
        if weights:
            jets["weight_kin"], summary["weights"] = kinematic_weights(jets, cls)
        else:
            jets["weight_kin"] = 1.0
            summary["classes"] = {k: int((cls == v).sum()) for k, v in CLASSES.items()}

        def fill(out):
            out.attrs["derive_jets"] = json.dumps({"source": str(moth_path), **summary})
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


def check(moth_paths: list[Path], jets_paths: list[Path]) -> dict:
    """Compare the set of jets of the MOTH pairs with the set of b-tagger jets."""
    pair_keys, jet_keys_ = [], []
    for p in moth_paths:
        with h5py.File(p, "r") as f:
            c = f["pairs"].fields([*KEY, RANK + "_0", RANK + "_1"])[:]
            for s in ("_0", "_1"):
                pair_keys.append(
                    np.rec.fromarrays(
                        [
                            c[KEY[0]].astype(np.int64),
                            c[KEY[1]].astype(np.int64),
                            c[RANK + s].astype(np.int64),
                        ]
                    )
                )
    for p in jets_paths:
        with h5py.File(p, "r") as f:
            c = f["jets"].fields([*KEY, RANK])[:]
            jet_keys_.append(
                np.rec.fromarrays(
                    [
                        c[KEY[0]].astype(np.int64),
                        c[KEY[1]].astype(np.int64),
                        c[RANK].astype(np.int64),
                    ]
                )
            )
    a = np.unique(np.concatenate(pair_keys))
    jk = np.concatenate(jet_keys_)
    b = np.unique(jk)
    result = {
        "jets_of_pairs": int(a.size),
        "btag_jets": int(jk.size),
        "btag_duplicates": int(jk.size - b.size),
        "btag_not_in_pairs": int(np.setdiff1d(b, a).size),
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
        "--check", action="store_true", help="compare MOTH_FILE(s) and JETS_FILE(s)"
    )
    parser.add_argument("--no-weights", action="store_true", help="weight_kin = 1 (e.g. test)")
    parser.add_argument(
        "--moth", type=Path, nargs="+", required=True, help="MOTH UPP output file(s)"
    )
    parser.add_argument(
        "--jets", type=Path, nargs="+", required=True, help="jets output / file(s) to check"
    )
    args = parser.parse_args(argv)
    if args.check:
        result = check(args.moth, args.jets)
        print(json.dumps(result))
        if not result["ok"]:
            raise SystemExit(1)
        return
    if len(args.moth) != 1 or len(args.jets) != 1:
        parser.error("derive takes one --moth file and one --jets output")
    args.jets[0].parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(derive(args.moth[0], args.jets[0], weights=not args.no_weights)))


if __name__ == "__main__":
    main()
