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
without a container). This section is the plan and how to run it.

Status (2026-12-05):
- Implemented and tested end-to-end on a real subset: HH, inclusive JZ1, and one b-filtered file
  per JZ1-4 slice.
  - Every step ran: prep, UPP batch A, derive, UPP batch B, check.
  - The jet sets of the two taggers are equal in train, val and test.
- Condor (§6): one DAG, `scripts/moth/initial_dag.sh`, with retries; not submitted yet (2026-12-07).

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
  - Each background class is filled from inclusive QCD and b-filtered QCD, as one UPP sample with
    eight patterns. UPP solves the counts per (region, class), so a class cannot be split over two
    components.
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
- Test keeps everything at natural composition (`num_global_objects_test: -1`; UPP never resamples
  test). Val is resampled like train.
- Check after resampling: UPP logs "upsampled at most N times". If N is above ~5 in a bin, merge bins.

## 4. Batch B: conventional b-tagger (benchmark)

- Global object: `jets`.
- **Same jets as MOTH (user requirement, 2026-12-05).**
  - Every b-tagger jet is in at least one MOTH pair of the same split, and both jets of every MOTH
    pair are b-tagger jets.
  - So the b-tagger jets are not sampled on their own. `scripts/moth/derive_jets.py` splits them
    from the MOTH UPP output of each split (and of each test sample).
  - Each jet is written once, keyed by (`mcChannelNumber`, `eventNumber`, `jetPtRank`). `pairCount`
    records in how many MOTH rows it appears (pairs drawn twice, or a jet in several pairs).
  - `initial_run.sh check` verifies the two sets are equal, for each split.
- Classes (`jet-classes.yaml`). Together they cover every jet of the MOTH pairs:

  | class | definition | comes from |
  |---|---|---|
  | `resb` (label 1) | `jetResonant == 1`, i.e. `resonanceBBIndex >= 0` | both jets of the MOTH signal pairs (HH, label 3) |
  | `qcdb` (label 0) | truth b, not resonant | QCD pairs |
  | `qcdc` (label 0) | truth c, not resonant | QCD pairs |
  | `qcdl` (label 0) | light, not resonant | QCD pairs |

  - A QCD b-jet is therefore background.
  - `jetResonant` has no truth-label requirement: 0.2 % of the signal-pair jets are not truth b.
    With the requirement they would fall out of the b-tagger set and break the equality.
- **Kinematics: weights, not resampling.** Importance sampling of jets would drop jets and break the
  correspondence. So `derive_jets.py` writes `weight_kin` instead:
  - every class is weighted to the `resb` distribution in `pt_btagJes` (10 GeV bins from 20 to 200,
    then 50 GeV bins up to 500, open ends), `absEta_btagJes` (5 bins from 0 to 2.5) and jet `mass`
    (5 GeV bins up to 60, then 60-100 and 100+);
  - every class gets the total weight of `resb`;
  - use `weight_kin` as the per-jet training weight. Test has weight 1.
  - Expected class sizes in train: `resb` ≈ 2 × 111k jets; `qcdb`, `qcdc`, `qcdl` ≈ 2-4 × 111k each,
    from the b and c content of the six background pair classes.
- UPP batch B (`jets.yaml`) writes every derived jet (no resampling). It adds `class_label`, merges,
  and computes the normalisation and class dicts.
- Training target: `resb` against the rest (a 4-class head is optional).

## 5. Pipeline

| step | what | where |
|---|---|---|
| 0 | moth2 and moth3 pair files | done |
| 1 prep (one job per input file, 1996 jobs) | keep the pairs passing §2; add `pair_absEta`, `jetResonant_0/1` and, for moth2, `pairFlavour`. Output to `/dcache/atlas/amaria/upp/moth-initial/ntuples/pairs/<container>/` | `scripts/moth/initial_prep.sh` (`args`, `local`, `job`) running `initial_prep.py` |
| 2 UPP batch A | `estimate_object_counts`, then `preprocess --split all` (prep, pdf resampling, merge, norm, plot) | `initial_run.sh pairs`, `upp/configs/moth/initial/pairs.yaml` |
| 3 derive the jets | b-tagger jets = the jets of the MOTH pairs of each split, plus `weight_kin` | `initial_run.sh derive`, `derive_jets.py` |
| 4 UPP batch B | `preprocess --split all` on the derived jets | `initial_run.sh jets`, `upp/configs/moth/initial/jets.yaml` |
| 5 checks | jet sets equal for every split (`initial_run.sh check`); on val, per class: pT, mass and eta, and the maximum upsampling; test has all classes and the xsec columns | `derive_jets.py --check`, UPP `--plot` |

- The prep cuts the pairs already: only ~20-30 % of the QCD pairs pass, so the copies stay small.
  UPP's `global_cuts` (`cuts-pairs-fold0.yaml`) repeat the same cuts and are the reference.
- The prep outputs go to dCache: `/data/atlas` has 1.2 TB free (98 % full). UPP's own files
  (`base_dir`) stay on `/data/atlas/users/amaria/upp/moth-initial`.
- The class YAMLs are copied to `base_dir` by `initial_prep.sh args`. UPP resolves `class_config`
  relative to `base_dir`.

Run order, by hand (the condor version wraps the same commands):
```bash
cd <this checkout>
B=/data/atlas/users/amaria/upp/moth-initial
scripts/moth/initial_prep.sh args /dcache/atlas/amaria/upp/moth-initial $B   # writes $B/prep.args
# step 1: one `scripts/moth/initial_prep.sh job <line of prep.args>` per line (condor)
scripts/moth/initial_run.sh pairs    # then: derive, jets, check (or: all)
```

## 6. Condor submission

One DAG runs the whole production. `scripts/moth/initial_dag.sh` writes it, and every node runs
`scripts/moth/initial_node.sh` in the el9 image:

```
prep_000 ... prep_063  (1996 input files packed into ~5 GB groups, at most 4 at a time: dCache)
  -> pairs (UPP batch A, long) -> derive (medium) -> jets (UPP batch B, medium) -> check (short)
```

```bash
cd <this checkout>
B=/data/atlas/users/amaria/upp/moth-initial
scripts/moth/initial_prep.sh args /dcache/atlas/amaria/upp/moth-initial $B   # missing outputs only
scripts/moth/initial_dag.sh $B             # writes $B/dag/initial/; add --submit to submit
condor_submit_dag -batch-name moth-initial $B/dag/initial/initial.dag
condor_q -dag -nobatch                     # progress; per-node logs in $B/dag/initial/logs/
```

DAGMan is the nanny:
- every node has `RETRY 3`: a failed node runs up to 4 times in all;
- a job held for 10 minutes is removed (`periodic_remove`). The node then fails and is retried, so
  a hold does not stall the DAG. The hold reason stays in `logs/initial.log`;
- every retry asks for more memory: base x (1 + retry), e.g. `pairs` 16, 32, 48, 64 GB;
- a prep group skips the files whose output already exists, so a retry redoes only the
  missing ones. An output appears only when it is complete (`.part`, then rename);
- the UPP steps start over on a retry (their outputs are overwritten);
- when a node has used its retries, DAGMan finishes what does not depend on it, then stops and
  writes a rescue DAG. Fix the cause, then resume with the same `condor_submit_dag` command.
  `initial_dag.sh` refuses to overwrite a directory that holds DAGMan files.

Settings (environment of `initial_dag.sh`): `GROUP_GB` (5), `MAX_PREP` (4), `RETRIES` (3),
`PREP_MEMORY` (8), `PAIRS_MEMORY` (16), `DERIVE_MEMORY` (8), `JETS_MEMORY` (16), `CHECK_MEMORY` (8),
all in GB for the first attempt.

Outputs:

| step | where |
|---|---|
| prep | `/dcache/atlas/amaria/upp/moth-initial/ntuples/pairs/<container>/` |
| MOTH (batch A) | `/data/atlas/users/amaria/upp/moth-initial/pairs-fold0/output/` (`pp_output_{train,val,test}*`, norm and class dicts, plots) |
| derived jets | `/data/atlas/users/amaria/upp/moth-initial/jets-derived/` |
| b-tagger (batch B) | `/data/atlas/users/amaria/upp/moth-initial/jets-fold0/output/` |

## 7. Statistics (estimates from the 2026-12-05 scan, after §2)

Train is 3/4 x 9/10 = 67.5 % of the events, val 7.5 %, test (fold 0) 25 %.

| | signal `resbb` | bb | bc | bl | cc | cl | ll |
|---|---|---|---|---|---|---|---|
| all folds (incl. + b-filt. JZ1-4) | ~164k | 4.5M | 1.4M | 22M | 209k | 2.2M | 18M |
| train | ~111k | 3.0M | 0.95M | 15M | ~141k | 1.5M | 12M |
| test, inclusive QCD only (natural mix) | ~41k | ~7k | ~4k | ~60k | ~10k | ~120k | ~950k |

- Measured on the full HH file after the prep: 163,920 signal pairs (of 206,397). That matches the
  estimate.
- b-tagger: the jets of the MOTH pairs, so about 2 × 111k `resb` jets in train, plus the QCD jets of
  the ~670k background pairs. The b-tagger statistics follow MOTH's.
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
3. ~~Where the b-tagger jets come from~~: decided 2026-12-05. They are exactly the jets of the MOTH
   pairs of each split (§4), with kinematic weights instead of resampling.
4. Drop b-filtered JZ5-JZ8, or keep them weighted by cross-section within each class.
5. MOTH resampling in (pT, m, |eta|) of the **pair**, or in pT/eta of each jet.
6. Background-to-signal ratio per class (1:1, or more background, since background is plentiful).
