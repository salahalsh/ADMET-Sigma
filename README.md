# ADMET-Σ: reproduction code and per-compound analysis outputs

Code and data that recompute every statistic, and redraw every figure, reported
in:

> **ADMET-Σ: a multi-engine ADMET prediction platform with prediction
> reliability quantification, clinical developability scoring and adverse
> outcome pathway annotation**
>
> Salah A. Alshehade
> Department of Pharmacology, Faculty of Pharmacy, Universiti Sultan Zainal
> Abidin, Besut Campus, 22200 Besut, Terengganu, Malaysia
> ORCID [0000-0001-8732-1883](https://orcid.org/0000-0001-8732-1883)

**Hosted application:** <https://insilicosigma.com/admet-sigma/>
**Model checkpoints:** [10.5281/zenodo.18817766](https://doi.org/10.5281/zenodo.18817766)

## What this repository is, and is not

ADMET-Σ is a hosted web application offered on a subscription basis. **The
application itself is not open source.** The web layer, the prediction engines
as deployed, and the curated knowledge bases (the AOP pathway set, the
structural alert libraries, the drug-interaction tables) are not released.

What *is* released is the evidence layer: the per-compound outputs the engine
produced for this paper, and the code that turns those outputs into every
reported number and figure. A reader can therefore check the paper's analyses
and statistics in full, without a subscription and without access to the hosted
service.

The honest consequence, stated here rather than left to be discovered: **the
evaluations in the paper are reproducible from this repository; the deployed
application is not independently auditable.** Reproducing a reported number
means recomputing it from the committed engine outputs, not re-deriving those
outputs from SMILES. The model layer is the exception, and is fully open: both
ensembles can be retrained from public MoleculeNet data, and the deposited
checkpoints re-scored, with the scripts in `retrain/`.

[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) lists every script in the repository
and states plainly whether a reader can run it.

## Quick start

```bash
git clone https://github.com/salahalsh/ADMET-Sigma.git
cd ADMET-Sigma
pip install -r requirements.txt
python check_reproducibility.py
```

That runs the 14 analyses a reader can run and prints `PASS` or `FAIL` for
each; it takes about six minutes and needs no network access, no subscription
and no model checkpoints. Add `--strict` to also require that every
regenerated `.csv` and `.json` is byte-identical to the committed copy.

The three analyses in `revision_analyses/R2/` are the fastest way to see the
mechanism at work. For example:

```bash
cd revision_analyses/R2
python r2_conformal_coverage.py
```

reports the empirical coverage of the conformal prediction sets on held-out
Tox21 data, marginally and per class. It is worth running: the marginal
coverage meets the nominal 0.90 level, and the class-conditional coverage is
0.966 on inactives against 0.276 on actives. That asymmetry is reported in the
paper, and this script is how it was found.

## Layout

```
ADMET-Sigma/
├── check_reproducibility.py      Runs every analysis a reader can run
├── REPRODUCIBILITY.md            Per-script manifest: runnable, or record only
├── DATA_SOURCES.md               Provenance and licence of each committed dataset
├── requirements.txt              Pinned to the versions that produced the results
├── CITATION.cff
│
├── revision_analyses/            The analyses behind the revised paper
│   ├── C0_environment/           Exact interpreter, versions, platform commit
│   ├── C1_cds_clinical/          Clinical developability score
│   ├── C2_pri_rank/              Prediction reliability index, held-out Tox21
│   ├── C3_bcs/                   Biopharmaceutics classification
│   ├── C4_consensus/             Inter-engine consensus
│   ├── C5_cohorts/               Cohort composition and structure verification
│   └── R2/                       Conformal coverage, BCS permutation test,
│                                 ECFP bit interpretation
│
├── retrain/                      Model training and checkpoint verification
├── figures/                      The figures as published, and make_fig1.py
│
├── 01_train_models.py            First-submission scripts, kept as the record
├── 02_validate_pri_cds.py          of that round; superseded by retrain/ and
├── 03_case_studies.py              revision_analyses/
├── 05_production_validation.py
│
├── trained_models/               Training metadata and ROC curves
├── validation_results/           PRI and CDS validation outputs
├── production_results/           Production pipeline outputs
└── case_study_results/           Full ADMET profiles for the reference drugs
```

Model checkpoints (~725 MB of `.joblib` files and the fingerprint matrix) are
too large for Git and live in the Zenodo deposit. Unpack it into
`retrain/staging/`, or point `ADMETS_STAGING` at it, and
`retrain/verify_retrain.py` will reload every checkpoint, re-score the held-out
scaffold split, and require the recomputed AUCs to match the stored metadata
exactly.

## Model performance

Both ensembles were retrained for the revision with a fixed seed, so the
deposited checkpoints and the reported performance come from a single run.

| Dataset | Tasks | Architecture | Split | Features |
|---|---|---|---|---|
| Tox21 | 12 | RF(500) + GB(200) | Bemis-Murcko scaffold | ECFP4, radius 2, 2048 bits |
| ClinTox | 2 | RF(500) + GB(200) | Bemis-Murcko scaffold | ECFP4, radius 2, 2048 bits |

Per-task AUC-ROC, the decision thresholds and the held-out ROC curves are in
`trained_models/*/metadata.json` and `curves.json`, and are reproducible from
the deposited checkpoints. Mean AUC-ROC is reported in the paper rather than
here, so that one number has one source.

## Environment

Every analysis was run on Python 3.13.14 with the versions pinned in
`requirements.txt`. `revision_analyses/C0_environment/ENVIRONMENT.md` records
the platform commit, the engine tier used, and the platform fixes that landed
before the revision together with their effect on the reported numbers.

Only `retrain/retrain_models.py` and `retrain/verify_retrain.py` need DeepChem,
which they use to download MoleculeNet and regenerate the scaffold split.
Nothing else in the repository requires it.

## Licence

Code and the analysis outputs that are this work's own: **CC BY-NC 4.0** (see
[`LICENSE`](LICENSE)). Non-commercial use with attribution; commercial use
requires prior permission from the author.

Committed data derived from third-party resources carry their own terms, which
are set out per file in [`DATA_SOURCES.md`](DATA_SOURCES.md). In particular,
the ChEMBL-derived columns of the cohort tables are CC BY-SA 3.0.
