# C0 - Environment for every revision analysis

All analyses in `revision_analyses/` were run on 2026-11-02 against the
platform source at `D:\myTools\Tool - InsilicoX Project\insilicox_web_app`,
branch `dev`, base commit `940aaf166`, PLUS the uncommitted revision fixes
listed below (they are committed separately; see the commit list at the end
once added).

Interpreter: `insilicox_env` with `PYTHONNOUSERSITE=1` (the user
site-packages otherwise shadow the environment).

| Package | Version |
|---|---|
| Python | 3.13.14 |
| NumPy | 2.1.3 |
| scikit-learn | 1.7.2 |
| RDKit | 2025.03.6 |
| DeepChem | 2.5.0 (dataset loading and scaffold split only) |
| Django | 5.2.15 |
| pandas | 2.3.2 |
| SciPy | 1.14.1 |

Engine for every run: `ML` tier (RDKit descriptors and rules, trained
Tox21/ClinTox RF+GB ensembles, all translational modules). Deep-PK was NOT
used: results do not depend on a third-party service and are reproducible.
Deep-PK-only fields (hERG, DILI, Caco-2, HIA) are therefore absent.

Trained models: `admet_x/trained_models/{tox21,clintox}` (trained
2026-02-28; Tox21 train/valid/test = 6258/782/783). The scaffold split was
regenerated with DeepChem's ScaffoldSplitter and matched the shipped
training SMILES exactly (6258/6258, 0 test compounds in training):
`C2_pri_rank/c2_split_check.json`, `C1_cds_clinical/c1_split_check.json`.

## Platform fixes that landed BEFORE this revision (already in base commit)

| Commit | Date | Effect on manuscript numbers |
|---|---|---|
| b1b1bb42 | 2026-10-03 | AD descriptor column order fixed: distance and leverage AD parts had scored 0 for every compound. Changes PRI AD component. |
| ad14c8b5 | 2026-10-03 | BCS permeability: removed a LogP optimum that penalised lipophilicity twice. Changes BCS results. |
| 7a0efd2e | 2026-10-03 | Tox21 organ blends relabelled as assay composites, never named after an organ. |
| 6dc6839e6 / 40a2d44a4 | 2026-10-26 | DDI heuristic no longer written into stored CYP fields. |
| fd17a8403 | 2026-10 | Four of five drug-likeness filters corrected to their published definitions. Changes CDS drug-likeness. |
| domain gate | 2026-10 | Out-of-domain / bRo5 compounds have ML-dependent outputs withheld. |

## Platform fixes made DURING this revision (2026-11-02)

| File | Fix | Effect |
|---|---|---|
| prediction_reliability.py | per-task AUC lookup normalises `tox21_nr_ar` vs `NR-AR`; ClinTox endpoints use ClinTox metadata | PRI performance component was a constant (mean AUC) for every endpoint |
| admet_aggregator.py | conformal calibrators applied to the 12 Tox21 + 2 ClinTox tasks; prediction-set size passed to PRI | PRI conformal component had been 0.5 for every model endpoint |
| prediction_reliability.py | conformal component = 1 for a single-class conformal set, else 0 | interval width is constant per task, cannot rate a single prediction |
| admet_aggregator.py | PRI inputs restricted to real model tasks (excludes `tox21_model_auc` and organ blends) | PRI averaged 16 "endpoints" of which 2-3 were not predictions |
| admet_aggregator.py | ensemble-std mapping uses exact key match | substring match was right only by dict order |
| clinical_developability.py | CDS safety calls each model at its OWN threshold; `tox21_model_auc` excluded; organ blends no longer thresholded; Deep-PK hepatotoxicity used for DILI | Tox21/ClinTox were read at 0.5, i.e. almost never active |
| clinical_developability.py, result_profile.py, utils.py, about.html | "Metabolic stability" relabelled "CYP metabolic liability" (stored key unchanged) | label only |
| result_profile.py, ddi_assessment.py, clinical_developability.py | DDI scope statement; "FDA-aligned" and "studies mandatory" removed | label only |
| tests | test_pri_components.py (10), test_cds_safety_thresholds.py (5) | regression guards |
