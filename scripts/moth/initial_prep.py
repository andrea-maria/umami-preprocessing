"""Prepare one MOTH dump-pairs file for the initial MOTH training (README, MOTH section 5).

Keeps the pairs passing the common selection (README, MOTH section 2):
``MJJ_LOW <= pair_mass <= MJJ_HIGH``, ``PT_LOW <= pair_pt <= PT_HIGH`` and no tau-labelled
jet (``pairFlavour >= 0``), with every ``pair_*`` constituent dataset cut the same way.
Added to ``pairs``: ``pair_absEta`` (|eta| of the dijet system, from the calibrated
pt/eta/phi/mass of the two jets), ``jetResonant_0/_1`` (jet matched to a resonance B
hadron: resonanceBBIndex >= 0) and ``pairFlavour`` when
the input does not have it yet (moth2).

UPP applies the same cuts again in its ``global_cuts``; cutting here keeps the copies small
(~20 % of the QCD pairs pass). The b-tagger jets are not written here: they are split from
the MOTH UPP output by derive_jets.py, so that the two trainings use the same jets.

cutBookkeeper and the file attributes are copied; the attribute ``moth_initial_prep``
records the source and the cuts. The output is written to a temporary name and renamed,
so a killed job leaves nothing behind.

Usage: python initial_prep.py INPUT OUTPUT [--mjj LOW HIGH] [--pt LOW HIGH] (GeV)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np

TRUTH_LABEL = "HadronConeExclTruthLabelID"
DEFAULT_MJJ = (80.0, 140.0)  # GeV
DEFAULT_PT = (40.0, 450.0)  # GeV


def pair_flavour(label_0: np.ndarray, label_1: np.ndarray) -> np.ndarray:
    """Return 10 * max + min of the two jet labels (b 5, c 4, l 0), -1 if any other label.

    Same definition as ``pairFlavour`` written by the dumper's pairing.py:
    bb 55, bc 54, bl 50, cc 44, cl 40, ll 0.
    """
    a = np.asarray(label_0).astype(np.int16)
    b = np.asarray(label_1).astype(np.int16)
    code = 10 * np.maximum(a, b) + np.minimum(a, b)
    known = np.isin(a, (0, 4, 5)) & np.isin(b, (0, 4, 5))
    return np.where(known, code, -1).astype(np.int8)


def pair_abs_eta(pairs: np.ndarray) -> np.ndarray:
    """Return |eta| of the dijet system from pt/eta/phi of jets _0 and _1."""
    px = py = pz = 0.0
    for s in ("_0", "_1"):
        pt = pairs["pt" + s].astype(np.float64)
        eta = pairs["eta" + s].astype(np.float64)
        phi = pairs["phi" + s].astype(np.float64)
        px = px + pt * np.cos(phi)
        py = py + pt * np.sin(phi)
        pz = pz + pt * np.sinh(eta)
    return np.abs(np.arcsinh(pz / np.maximum(np.hypot(px, py), 1e-9))).astype(np.float32)


def jet_resonant(resonance_index: np.ndarray) -> np.ndarray:
    """Return 1 for a jet matched to a resonance B hadron (resonanceBBIndex >= 0), else 0.

    No truth-label requirement: both jets of every label-3 (signal) pair are then
    resonant, so the b-tagger signal is exactly the jets of the MOTH signal pairs
    (99.8 % of them are truth b-jets anyway).
    """
    return (np.asarray(resonance_index) >= 0).astype(np.int8)


def sorted_dtype(fields: list) -> np.dtype:
    """Return a structured dtype with the (name, type) fields sorted by name."""
    return np.dtype(sorted(fields, key=lambda f: f[0]))


def reorder(array: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Copy a structured array into `dtype` (same fields, another order)."""
    out = np.empty(array.shape, dtype=dtype)
    for n in dtype.names or ():
        out[n] = array[n]
    return out


class Appender:
    """Grow a dataset chunk by chunk.

    Its chunking follows the template dataset `like`; `filters` (create_dataset compression
    kwargs) default to the compression of `like`.
    """

    def __init__(
        self, out: h5py.File, name: str, dtype, tail: tuple, like: h5py.Dataset, filters=None
    ):
        rows = like.chunks[0] if like.chunks else 1000
        if filters is None:
            filters = {
                "compression": like.compression,
                "compression_opts": like.compression_opts,
                "shuffle": like.shuffle,
            }
        self.ds = out.create_dataset(
            name,
            shape=(0, *tail),
            maxshape=(None, *tail),
            dtype=dtype,
            chunks=(max(1, min(rows, 10_000)), *tail),
            **filters,
        )

    def append(self, rows: np.ndarray) -> None:
        if rows.shape[0] == 0:
            return
        n = self.ds.shape[0]
        self.ds.resize(n + rows.shape[0], axis=0)
        self.ds[n:] = rows


def copy_others(src: h5py.File, out: h5py.File, skip: set, attrs: dict) -> None:
    """Copy every object except `skip` and the file attributes, then add `attrs`."""
    for name in src:
        if name not in skip:
            src.copy(src[name], out, name=name)
    for key, value in src.attrs.items():
        out.attrs[key] = value
    out.attrs["moth_initial_prep"] = json.dumps(attrs)


def write_atomic(out_path: Path, fill) -> None:
    """Call fill(h5py.File) on a temporary file, then rename it to out_path."""
    tmp = out_path.with_name(out_path.name + ".tmp")
    try:
        with h5py.File(tmp, "w") as out:
            fill(out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, out_path)


def prepare(
    in_path: Path,
    out_path: Path,
    mjj: tuple[float, float] = DEFAULT_MJJ,
    pt: tuple[float, float] = DEFAULT_PT,
    rows_per_chunk: int = 200_000,
    source: str | None = None,
) -> dict:
    """Write the selected pairs of one input file; return counts."""
    mjj_mev = (mjj[0] * 1e3, mjj[1] * 1e3)
    pt_mev = (pt[0] * 1e3, pt[1] * 1e3)
    counts = {"pairs_in": 0, "pairs_out": 0, "label3_out": 0}

    with h5py.File(in_path, "r") as src:
        pairs = src["pairs"]
        names = pairs.dtype.names
        has_flavour = "pairFlavour" in names
        extra = [
            ("pair_absEta", np.float32),
            ("jetResonant_0", np.int8),
            ("jetResonant_1", np.int8),
        ]
        if not has_flavour:
            extra.append(("pairFlavour", np.int8))
        # fields in sorted order: moth2 (pairFlavour added here) and moth3 (pairFlavour from
        # the dumper) must have one layout, UPP concatenates the samples' arrays as read
        dtype = sorted_dtype([*((n, pairs.dtype[n]) for n in names), *extra])
        constituents = {
            name: obj
            for name, obj in src.items()
            if name.startswith("pair_")
            and isinstance(obj, h5py.Dataset)
            and obj.shape[:1] == pairs.shape
        }
        cons_dtype = {
            name: sorted_dtype([(n, obj.dtype[n]) for n in obj.dtype.names])
            for name, obj in constituents.items()
        }
        attrs = {
            "source": source or str(in_path),
            "pair_mass_GeV": list(mjj),
            "pair_pt_GeV": list(pt),
            "pairFlavour": ">= 0 (no tau jets)",
        }

        def fill(out):
            copy_others(src, out, skip={"pairs", *constituents}, attrs=attrs)
            pair_app = Appender(out, "pairs", dtype, (), pairs)
            cons_app = {
                name: Appender(out, name, cons_dtype[name], obj.shape[1:], obj)
                for name, obj in constituents.items()
            }
            for start in range(0, pairs.shape[0], rows_per_chunk):
                rows = pairs[start : start + rows_per_chunk]
                counts["pairs_in"] += rows.shape[0]
                flav = (
                    rows["pairFlavour"]
                    if has_flavour
                    else pair_flavour(rows[TRUTH_LABEL + "_0"], rows[TRUTH_LABEL + "_1"])
                )
                keep = np.flatnonzero(
                    (rows["pair_mass"] >= mjj_mev[0])
                    & (rows["pair_mass"] <= mjj_mev[1])
                    & (rows["pair_pt"] >= pt_mev[0])
                    & (rows["pair_pt"] <= pt_mev[1])
                    & (flav >= 0)
                )
                if keep.size == 0:
                    continue
                sel = rows[keep]
                new = np.zeros(sel.shape[0], dtype=dtype)
                for n in names:
                    new[n] = sel[n]
                new["pair_absEta"] = pair_abs_eta(sel)
                for s in ("_0", "_1"):
                    new["jetResonant" + s] = jet_resonant(sel["resonanceBBIndex" + s])
                if not has_flavour:
                    new["pairFlavour"] = flav[keep]
                pair_app.append(new)
                for name, app in cons_app.items():
                    app.append(
                        reorder(
                            constituents[name][start : start + rows_per_chunk][keep],
                            cons_dtype[name],
                        )
                    )
                counts["pairs_out"] += sel.shape[0]
                counts["label3_out"] += int((sel["pairLabel"] == 3).sum())
            out.attrs["moth_initial_prep_counts"] = json.dumps(counts)

        write_atomic(Path(out_path), fill)
    return counts


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mjj", nargs=2, type=float, default=DEFAULT_MJJ, metavar=("LOW", "HIGH"))
    parser.add_argument("--pt", nargs=2, type=float, default=DEFAULT_PT, metavar=("LOW", "HIGH"))
    parser.add_argument("--rows-per-chunk", type=int, default=200_000)
    parser.add_argument("--source", help="input path to record (default: INPUT)")
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = prepare(
        args.input, args.output, tuple(args.mjj), tuple(args.pt), args.rows_per_chunk, args.source
    )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
