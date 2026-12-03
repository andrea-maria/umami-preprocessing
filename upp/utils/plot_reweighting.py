"""Validation plots for a reweighted (`--rwm`) output.

For every `reweights` entry and each of its variables, plot the unit-area shape of every
class, without and with the weight column, with the ratio of each class to the target class
(the mean of all classes if the target is not a class), and print the closure per class: the
largest deviation of the weighted ratio from 1 in bins with enough entries.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # noqa: F401  (outputs may use plugin compression)
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ftag.cli_utils import HelpFormatter, valid_path

from upp.classes.preprocessing_config import PreprocessingConfig
from upp.utils.logger import setup_logger


def parse_args(args: Any) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("--config", required=True, type=valid_path, help="UPP config")
    parser.add_argument(
        "--split", default="val", choices=["train", "val", "test"], help="Split to plot"
    )
    parser.add_argument(
        "--max-objects", type=int, default=5_000_000, help="Read at most this many objects"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory, by default <out_dir>/reweight_plots",
    )
    parser.add_argument(
        "--min-entries",
        type=int,
        default=100,
        help="Minimum raw entries of a class in a bin to count it in the closure summary",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level. Overrides the UPP_LOG_LEVEL environment variable.",
    )
    return parser.parse_args(args)


def bin_edges(bins: list) -> np.ndarray:
    """Edges of a UPP binning [[start, stop, n], ...] without overflow bins."""
    parts = [np.linspace(start, stop, int(n) + 1) for start, stop, n in bins]
    return np.unique(np.concatenate(parts))


def read_columns(fname: Path, group: str, columns: list[str], max_objects: int) -> np.ndarray:
    """Read columns of the first objects; constituent groups are flattened to valid entries."""
    with h5py.File(fname, "r") as f:
        ds = f[group]
        missing = [c for c in columns if c not in ds.dtype.names]
        if missing:
            raise KeyError(f"{fname}:{group} has no column(s) {missing}")
        n = min(len(ds), max_objects)
        if ds.ndim == 1:
            return ds.fields(columns)[:n]
        if "valid" in ds.dtype.names:
            data = ds.fields([*columns, "valid"])[:n]
            return data[data["valid"]][columns]
        return ds.fields(columns)[:n].reshape(-1)


def shapes(values, labels, classes, edges, weights=None):
    """Unit-area histograms and raw counts per class."""
    out = {}
    for cls in classes:
        sel = labels == cls
        w = None if weights is None else weights[sel]
        hist, _ = np.histogram(values[sel], edges, weights=w)
        sumw2, _ = np.histogram(values[sel], edges, weights=None if w is None else w**2)
        raw, _ = np.histogram(values[sel], edges)
        norm = hist.sum()
        if norm > 0:
            hist, err = hist / norm, np.sqrt(sumw2) / norm
        else:
            err = np.zeros_like(hist, dtype=float)
        out[cls] = (hist, err, raw)
    return out


def class_name(cls: int, names: list[str]) -> str:
    return names[cls] if 0 <= cls < len(names) else str(cls)


def plot_var(var, edges, per_class, names, ref, weighted, out_dir, weight):
    fig, (ax, rax) = plt.subplots(
        2, 1, figsize=(7, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    centres = 0.5 * (edges[1:] + edges[:-1])
    ref_hist = (
        per_class[ref][0]
        if ref is not None
        else np.mean([h for h, _, _ in per_class.values()], axis=0)
    )
    for cls, (hist, err, _) in per_class.items():
        ax.stairs(hist, edges, label=class_name(cls, names))
        ratio = np.divide(hist, ref_hist, out=np.full_like(hist, np.nan), where=ref_hist > 0)
        rerr = np.divide(err, ref_hist, out=np.full_like(err, np.nan), where=ref_hist > 0)
        rax.errorbar(centres, ratio, yerr=rerr, fmt=".", ms=3)
    ax.set_ylabel("Fraction of objects")
    ax.set_yscale("log")
    ax.legend(fontsize="small", ncol=2)
    title = "weighted" if weighted else "unweighted"
    ref_name = class_name(ref, names) if ref is not None else "mean"
    ax.set_title(f"{weight}: {var} ({title})", fontsize="small")
    filled = np.flatnonzero(np.sum([h for h, _, _ in per_class.values()], axis=0) > 0)
    if filled.size:
        ax.set_xlim(edges[filled[0]], edges[filled[-1] + 1])
    rax.axhline(1, color="grey", lw=0.8)
    rax.set_ylabel(f"/ {ref_name}")
    rax.set_ylim(0, 2)
    rax.set_xlabel(var)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{weight}__{var}_{title}.{ext}")
    plt.close(fig)


def closure(per_class, ref, min_entries):
    """Largest |class / ref - 1| over bins where both have >= min_entries raw entries."""
    ref_hist, _, ref_raw = per_class[ref]
    result = {}
    for cls, (hist, _, raw) in per_class.items():
        ok = (raw >= min_entries) & (ref_raw >= min_entries) & (ref_hist > 0)
        result[cls] = float(np.max(np.abs(hist[ok] / ref_hist[ok] - 1))) if ok.any() else np.nan
    return result


def main(args: Any | None = None) -> None:
    args = parse_args(args)
    log = setup_logger(args.log_level)

    config = PreprocessingConfig.from_file(
        args.config, args.split, skip_checks=True, skip_config_copy=True, skip_auto_counts=True
    )
    if config.rw_config is None:
        raise ValueError(f"{args.config} has no reweighting block")
    fname = Path(str(config.out_fname).replace(".h5", "_vds.h5"))
    out_dir = args.out_dir or config.out_dir / "reweight_plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    flavours = [f.name for f in config.components.flavours]

    for rw in config.rw_config.reweights:
        names = flavours if rw.class_var == "class_label" else []
        weight = repr(rw)
        columns = list(dict.fromkeys([*rw.reweight_vars, rw.class_var, weight]))
        data = read_columns(fname, rw.group, columns, args.max_objects)
        labels = data[rw.class_var].astype(int)
        weights = data[weight].astype(float)
        classes = sorted(np.unique(labels).tolist())
        ref = rw.class_target if isinstance(rw.class_target, int) else None
        log.info(f"{weight}: {len(data)} {rw.group} from {fname}")
        for cls in classes:
            sel = labels == cls
            log.info(
                f"  class {cls} ({class_name(cls, names)}): n={sel.sum()} "
                f"sum(w)={weights[sel].sum():.4g} "
                f"zero-weight fraction={np.mean(weights[sel] == 0):.3f}"
            )
        for var in rw.reweight_vars:
            edges = bin_edges(rw.bins[var])
            values = data[var].astype(float)
            for weighted in (False, True):
                per_class = shapes(values, labels, classes, edges, weights if weighted else None)
                plot_var(var, edges, per_class, names, ref, weighted, out_dir, weight)
                if weighted and ref is not None and ref in per_class:
                    worst = closure(per_class, ref, args.min_entries)
                    summary = ", ".join(
                        f"{class_name(c, names)}: {d:.3f}" for c, d in worst.items() if c != ref
                    )
                    log.info(f"  closure in {var}, max |ratio - 1| per class: {summary}")
    log.info(f"Plots written to {out_dir}")


if __name__ == "__main__":
    main()
