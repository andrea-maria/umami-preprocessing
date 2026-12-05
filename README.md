[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![codecov](https://codecov.io/gh/umami-hep/umami-preprocessing/graph/badge.svg?token=K8MJI20UZO)](https://codecov.io/gh/umami-hep/umami-preprocessing)
[![PyPI version](https://badge.fury.io/py/umami-preprocessing.svg)](https://badge.fury.io/py/umami-preprocessing)
[![docs](https://img.shields.io/badge/info-documentation-informational)](https://umami-hep.github.io/umami-preprocessing//)


# UPP: Umami PreProcessing

This is a modular preprocessing pipeline for tagging algorithms, built around jets but usable for any kind of object in the input files.
It addresses [several issues](https://gitlab.cern.ch/atlas-flavor-tagging-tools/algorithms/umami/-/issues/?label_name%5B%5D=Preprocessing) with the current umami preprocessing workflow, and uses the [`atlas-ftag-tools`](https://github.com/umami-hep/atlas-ftag-tools/) package extensively.

Documentation is found [here](https://umami-hep.github.io/umami-preprocessing/)

---

# MOTH: preprocessing for the initial training (branch `moth-initial-training`)

This branch prepares the inputs for the **first training of MOTH** (a tagger that scores whether a
pair of small-R jets is a resonance -> bb pair) and of the **per-jet b-tagger that MOTH is
benchmarked against**. It builds on `worktree-moth-upp` (MOTH configs, `scripts/moth/`, `scripts/batch`
without a container). This section is the plan. Nothing in it has run yet.

## 1. Inputs

| role | sample | production | location |
|---|---|---|---|
| signal | ggF HH -> 4b, 603404 (mc23d, 180k events) | moth2 | `/dcache/atlas/amaria/h5/moth/user.amaria.moth2.603404.*` |
| background, inclusive QCD | Py8 JZ1-JZ4, 801166-801169 (2M events each) | moth2 | `/dcache/atlas/amaria/h5/moth/user.amaria.moth2.80116[6-9].*` |
| background, b-filtered QCD | Py8 `jetjet_JZ1-4_4jets15_2bjets`, 802067, 800285-800287 | moth3 (self-derived FTAG1) | `/dcache/atlas/amaria/EJNT/h5/moth3/mc23_13p6TeV.{802067,800285,800286,800287}.*` |

- **Signal** is the pairs of HH 603404 with `pairLabel == 3`: both jets carry a B hadron from the
  same H. This is what "resonant bb pairs" means here. QCD has no resonance, so the label is never 3
  there.
- Not used:
  - ttbar 601589.
  - W' 801859 and 802397: their Z is mostly merged, and 802397 keeps only 0.28 % of its Z -> bb.
  - b-filtered JZ5-JZ8, 802068-802071. Each slice gives ~0.5M soft g -> bb pairs next to a TeV dijet,
    yet carries < 1e-5 of the cross-section in this phase space. They would make up ~30 % of the
    training bb class.
- Inclusive JZ0 is missing. It would only matter below pair pT ~40 GeV, and that is cut away anyway
  (see §2).
- moth3 already contains `pairFlavour`. For moth2 it was added in `/data/atlas/users/amaria/upp/moth/ntuples/pairs`.

## 2. Common selection (both batches)

Applied as UPP `global_cuts`, so they act on every split including test:

| cut | value | why |
|---|---|---|
| pair mass `pair_mass` | 80 <= m_jj <= 140 GeV | keeps 83 % of the label-3 HH pairs (the peak is at 109 GeV; the earlier 110-130 window kept 36 %) |
| pair pT `pair_pt` | 40 <= pT_jj <= 450 GeV | keeps 95.9 % of the HH pairs inside the m_jj window; the lower edge drops the region where JZ0 would contribute |
| taus | `pairFlavour >= 0` | any pair with a tau-labelled jet is dropped |
| folds | `eventFoldHash %4 == k` is test, the other 3 folds are train/val split by `eventNumber %10` (val is 9) | same events in the two batches; fold 0 first |

A **per-jet** cut is not enough to make the b-tagger see the same population as MOTH. Its jets are
therefore taken from the pairs that pass this selection (§4).

## 3. Batch A: MOTH (pair classifier)

- Global object: `pairs`.
- Classes, from `pair-classes.yaml`: `resbb` (signal), plus the QCD classes `bb, bc, bl, cc, cl, ll`.
  - The signal comes from 603404 only.
  - Each background class is filled from inclusive QCD and b-filtered QCD (two UPP components per class).
- Training target: `class_label == 0` against the rest. The output also keeps all 7 class labels, so
  that per-class rejection can be plotted.
- **Importance sampling**: UPP `resampling.method: pdf`.
  - Every background class is drawn with replacement. Each object's probability is target pdf /
    class pdf in its bin.
  - The target is the signal `resbb`, and the signal itself is not resampled.
  - Afterwards every class has the signal's joint distribution in
    - `pair_pt`: 10 GeV bins from 40 to 200, 25 GeV bins from 200 to 450;
    - `pair_mass`: 5 GeV bins from 80 to 140;
    - `pair_absEta`: |eta| of the dijet system, bins 0, 1, 2, 3, inf.
  - Flattening `pair_mass` to the signal shape stops the network from learning m_jj from the class
    composition.
  - `pair_absEta` is a new column, computed in prep (§5) from `pt/eta/phi/mass_{0,1}`.
- Class ratios: `auto_counts` with 1:1:...:1 (about 110k per class in train). The backgrounds can go
  up to 3x the signal each, except `cc`, which has ~140k unique train pairs.
- Check after resampling: UPP logs "upsampled at most N times". If N is above ~5 in a bin, merge bins.

## 4. Batch B: conventional b-tagger (benchmark)

- Global object: `jets`.
- The jets are split from the pairs that pass §2 (`pairing.py split`). A jet is kept once if it
  belongs to at least one passing pair.
- Classes:

  | class | definition | samples |
  |---|---|---|
  | `resb` (label 1) | `HadronConeExclTruthLabelID == 5` and `resonanceBBIndex >= 0` | HH 603404 |
  | `bjets` (label 0) | b-jets that are not from a resonance | QCD (inclusive + b-filtered) |
  | `cjets` (label 0) | c-jets | QCD (inclusive + b-filtered) |
  | `ujets` (label 0) | light jets | QCD (inclusive + b-filtered) |

  - A QCD b-jet is therefore background.
  - HH jets that are not resonant are not used: unmatched H -> b jets would add label noise.
- **Importance sampling** (`method: pdf`), with target `resb`. Every class gets the signal's
  distribution in
  - `pt_btagJes`: 10 GeV bins from 20 to 200, 50 GeV bins from 200 to 500;
  - `absEta_btagJes`: 5 bins from 0 to 2.5;
  - jet `mass`: 5 GeV bins from 0 to 60, then 60-100 and 100-150 GeV.
- Class ratios 1:1:1:1.
- Training target: `resb` against the rest (a 4-class head is optional).

## 5. Pipeline

| step | what | where |
|---|---|---|
| 0 | moth2 and moth3 pair files | done |
| 1 prep (one job per input file) | add `pair_absEta` (and `pairFlavour` for moth2); split jets from the passing pairs into `jets/tracks/charged/neutral` with `jetResonant`; output under `<base>/ntuples/{pairs,jets}/` | `pairing.py flavour/split`, `h5addcol` |
| 2 UPP batch A | prep -> resample (pdf) -> merge -> norm -> plot | `upp/configs/moth/initial/pairs.yaml` (to write) |
| 3 UPP batch B | same steps | `upp/configs/moth/initial/jets.yaml` (to write) |
| 4 validation | per class, on the val split: pT, mass and eta before and after resampling; maximum upsampling per bin; class counts. Test is not resampled: check it has all classes and the xsec columns | UPP `--plot`, `upp.utils.plot_reweighting` |

## 6. Condor submission (to be provided)

The condor part will be provided later and plugged in here. Its intended structure, consistent with
`scripts/moth/moth_upp_dag.sh`:

- **Job type 1: prep.** One job per input file (~2000 b-filtered files plus 19 moth2 files).
  - The job stages the file from dCache to local scratch, runs step 1, and writes to `<base>/ntuples`.
  - At most 2-16 jobs may read dCache at once (DAGMan `MAXJOBS`, see dcache-safe-io).
- **Job type 2: UPP DAG per batch.**
  `split_i` (per container) -> `resample` -> `merge_{train,val,test}` -> `norm` (after train) and
  `plot_val` (after val).
  - The DAG refuses unfinished prep outputs (`*.tmp`).
  - Resume a stopped DAG with `condor_submit_dag` (rescue DAG).
- **Placeholders to fill:**
  - submit files (queue, memory, `+UseOS`/image);
  - the params file of step 1;
  - the DAG for each batch;
  - the output base. `/data/atlas` was 98 % full, so the output probably goes to dCache or a new area.

## 7. Statistics (estimates from the 2026-12-05 scan, after §2)

Train is 3/4 x 9/10 = 67.5 % of the events, val 7.5 %, test (fold 0) 25 %.

| | signal `resbb` | bb | bc | bl | cc | cl | ll |
|---|---|---|---|---|---|---|---|
| all folds (incl. + b-filt. JZ1-4) | ~164k | 4.5M | 1.4M | 22M | 209k | 2.2M | 18M |
| train | ~111k | 3.0M | 0.95M | 15M | ~141k | 1.5M | 12M |
| test, inclusive QCD only (natural mix) | ~41k | ~7k | ~4k | ~60k | ~10k | ~120k | ~950k |

- b-tagger: about 330k resonant b-jets (at least 2 per label-3 pair), ~220k of them in train.
  QCD b-, c- and light jets are counted in millions.
- **Training**: enough for an *initial* training, but signal-limited.
  - At 1:1 that is ~0.8M pairs for MOTH and ~0.9M jets for the b-tagger, against tens of millions
    for GN2-class models. The `cc` class is close to the signal count.
  - Cheap ways to multiply the signal:
    - mc23a 603404 p7299: x2;
    - mc20 603404, 780k events: about x5 in all;
    - H -> bb from 603700 bbtautau.
- **Benchmark**: signal efficiency is fine (~41k test pairs, about 0.2 % statistical error).
  Background rejection is not yet good enough for a cross-section-weighted QCD benchmark:
  - Inclusive JZ1 holds 60 % of the bb cross-section but has only ~220 bb test pairs. JZ1 also has
    weight spikes (57 pairs with w ~ 2200).
  - So the xsec-weighted bb and bc rejections are dominated by a few events.
  - The b-filtered samples have plenty of bb (~1M test pairs). But they cannot simply be added to
    inclusive QCD: the dumps do not record whether an inclusive event passes the filter. Without that
    there is no overlap removal and no filter-efficiency weight to stitch the two.
  - What is needed:
    1. dump more inclusive JZ1/JZ2 (62M events are available, 2M are used);
    2. a JZ1 weight cleaning cut;
    3. either quote bb/bc/bl rejection on the b-filtered sample (stated as "QCD with >= 2 b"), or
       store a truth flag in the dumps so the samples can be stitched.

## 8. Open decisions (defaults used above)

1. m_jj 80-140 GeV and pair pT 40-450 GeV are the cuts "designed at first". Confirm, or revert to 110-130 GeV.
2. Signal = HH 603404 `pairLabel == 3` (no W').
3. The b-tagger takes its jets from the pairs that pass §2, rather than all jets with a per-jet pT/eta cut.
4. Drop b-filtered JZ5-JZ8, or keep them weighted by cross-section within each class.
5. MOTH resampling in (pT, m, |eta|) of the **pair**, or in pT/eta of each jet.
6. Background-to-signal ratio per class (1:1, or more background, since background is plentiful).
