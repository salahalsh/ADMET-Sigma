# Changelog

## 2.0.0 - 2026-12-07

Accompanies the second revision of the ADMET-Σ manuscript. The previous
contents were the first-submission package; this release adds the analyses
behind the revision and corrects several things the first package got wrong.

### Added

- `revision_analyses/` - the analyses behind the revised paper, organised as
  C0 (environment), C1 (clinical developability), C2 (prediction reliability),
  C3 (biopharmaceutics), C4 (inter-engine consensus), C5 (cohort composition
  and structure verification) and R2 (second-round analyses).
- `revision_analyses/R2/r2_conformal_coverage.py` - the first empirical
  validation of the conformal prediction sets. Marginal coverage meets the
  nominal 0.90 level; class-conditional coverage is 0.966 on inactives against
  0.276 on actives. The asymmetry is now reported in the paper.
- `revision_analyses/R2/r2_conformal_verify_reconstruction.py` - shows that one
  threshold per task explains every stored set size in all 12 tasks, so the
  set reconstruction above is verified rather than assumed.
- `revision_analyses/R2/r2_bcs_permutation.py` - label-permutation null for
  four-class BCS accuracy.
- `retrain/` - model retraining, artefact verification and the downstream
  refresh scripts.
- `check_reproducibility.py` - runs the 14 analyses a reader can run and
  reports PASS or FAIL for each. `--strict` additionally requires every
  regenerated `.csv` and `.json` to be byte-identical to the committed copy.
- `REPRODUCIBILITY.md` - a per-script manifest stating, for each of the 42
  scripts, whether a reader can run it (20 of them) or whether it requires the
  closed prediction engine and is committed only as the record of what was run
  (22 of them).
- `DATA_SOURCES.md` - provenance and licence terms per committed dataset,
  including the CC BY-SA 3.0 condition on the ChEMBL-derived columns.
- `requirements.txt` pinned to the versions that produced the results, and
  `CITATION.cff`.
- Conformal calibration data, applicability-domain descriptors, training
  SMILES, per-task thresholds and fitted hyperparameters under
  `trained_models/`.

### Fixed

- **`trained_models/` metadata was stale.** It described models trained
  2026-02-20 (mean AUC-ROC 0.748 Tox21, 0.832 ClinTox), which are not the
  models the paper reports. Replaced with the 2026-11-03 retrain that the paper
  reports: 0.721 on Tox21 across 12 tasks, 0.751 on ClinTox across 2 tasks.
  The committed ROC curves were stale for the same reason and are also
  replaced.
- **The README quoted a third, unsourced pair of numbers** (0.710 and 0.777),
  agreeing with neither the committed metadata nor the paper. Per-task and mean
  performance are no longer restated in the README; they have one source, the
  artefacts and the paper.
- **`figures/` shipped the wrong figures.** The committed set used an older
  figure ordering (fig2 = PRI, fig3 = ROC) and included placeholder data
  panels. Replaced with the 13 figures as published, in the paper's ordering:
  the eight main figures and the five supplementary figures, none of which were
  previously included.
- **Hard-coded author-machine paths made the model scripts unrunnable.**
  `retrain/retrain_models.py` and `retrain/verify_retrain.py` now read
  `ADMETS_STAGING` and `ADMETS_DC_DIR`, defaulting to paths inside the
  repository.
- The README described the repository as the platform's source. It is not, and
  now says so: the hosted application, its prediction engines as deployed and
  its curated knowledge bases are not released.

## 1.0.0 - 2026-03-01

First-submission package: four scripts, validation and case-study outputs,
training metadata. Retained in this release as the record of that round
(`01_train_models.py`, `02_validate_pri_cds.py`, `03_case_studies.py`,
`05_production_validation.py`).
