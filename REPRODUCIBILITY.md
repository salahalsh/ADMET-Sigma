# What in this repository can be run, and what cannot

This file exists so that nobody has to find out by trying. The repository holds
42 scripts of two kinds, and the difference decides what a reader can check.

- **22** call the closed prediction engine and cannot be run outside it.
- **20** do not. Of those, the **14** that recompute a reported statistic or
  redraw a reported figure are run by `check_reproducibility.py` and have been
  confirmed to pass in a fresh clone with only `requirements.txt` installed.
  The remaining six are the three model-layer scripts, which additionally need
  public MoleculeNet data or the Zenodo deposit, and the three first-submission
  scripts kept as the record of that round.

**Open.** Recomputes a reported statistic, or redraws a reported figure, from
the per-compound outputs committed here. Needs only `requirements.txt`. Every
regenerated `.csv` and `.json` comes back identical to the committed copy.

**Engine.** Produced those per-compound outputs by calling the ADMET-Sigma
prediction engine, which is **not released** (see
[Scope](#scope-what-is-not-here)). These are committed as the record of exactly
what was run, including the absolute paths of the machine that ran them, left
as they were rather than tidied into something that looks portable but is not.
A reader cannot run them.

Run everything in the first group with:

```bash
pip install -r requirements.txt
python check_reproducibility.py            # 14 analyses, about 6 minutes
python check_reproducibility.py --strict   # also demand byte-identical output
```

`--strict` re-runs each script and then requires a clean `git` tree. Figure
PDFs embed a creation timestamp and always differ; a difference in a `.csv` or
`.json` is a real disagreement between the committed results and this code.

## Scope: what is not here

ADMET-Sigma is a hosted, subscription-based web application. The web layer, the
prediction engines as deployed, and the curated knowledge bases (the AOP
pathway set, the structural alert libraries, the DDI tables) are not released.

The consequence, stated plainly: the **evaluations** in the paper are
reproducible from this repository, and the **deployed application** is not
independently auditable. Reproducing a reported number means recomputing it from
the committed per-compound engine outputs, not re-deriving those outputs from
SMILES. The one exception is the model layer: the Tox21 and ClinTox ensembles
can be retrained from public MoleculeNet data with `retrain/retrain_models.py`,
and the deposited checkpoints re-scored with `retrain/verify_retrain.py`.

## Open: analyses a reader can run

| Script | Produces |
|---|---|
| `revision_analyses/R2/r2_conformal_coverage.py` | Conformal coverage, marginal and class-conditional, with Wilson intervals, per task and pooled |
| `revision_analyses/R2/r2_conformal_verify_reconstruction.py` | Proof that the stored conformal set sizes are explained by one threshold per task, so the reconstruction is verified rather than assumed |
| `revision_analyses/R2/r2_bcs_permutation.py` | Label-permutation test for four-class BCS accuracy against chance |
| `revision_analyses/C1_cds_clinical/c1_analyze.py` | CDS statistics: clinical failures, the 130-drug cohort, the time split |
| `revision_analyses/C2_pri_rank/c2_analyze.py` | Whether the PRI ranks predictions by correctness; risk-coverage and per-task statistics |
| `revision_analyses/C5_cohorts/c5b_corrected_smiles.py` | Corrected structures for every cohort compound whose SMILES was wrong |
| `revision_analyses/C5_cohorts/c5d_per_entry_check.py` | Structure verification per cohort entry rather than per drug name (Table S15) |
| `figures/make_fig1.py` | Figure 1, architecture |
| `revision_analyses/C2_pri_rank/c2_figure.py` | Figure 3, PRI on the held-out Tox21 test set |
| `revision_analyses/C1_cds_clinical/c1_figure.py` | Figure 4, CDS on the structure-verified cohorts |
| `revision_analyses/C3_bcs/c3_figure5.py` | Figure 5, biopharmaceutics classification |
| `revision_analyses/C1_cds_clinical/c1_figure6.py` | Figure 6, the simvastatin case study |
| `revision_analyses/C4_consensus/c4_figS3_consensus.py` | Figure S3, inter-engine consensus |
| `revision_analyses/C2_pri_rank/c2_figS4.py` | Figure S4, PRI by structural class |

### Model layer, public data, large downloads

| Script | Produces | Needs |
|---|---|---|
| `retrain/retrain_models.py` | Retrains both ensembles from MoleculeNet with a fixed seed | `deepchem`; writes ~725 MB |
| `retrain/verify_retrain.py` | Reloads the checkpoints, re-scores the held-out scaffold split, and requires the recomputed AUCs to match the stored metadata exactly | The Zenodo deposit |
| `retrain/stamp_hyperparameters.py` | Rewrites `config.json` to describe the fitted estimators rather than the intended settings | Staged artefacts |

Both take two optional environment variables rather than hard-coded paths:

- `ADMETS_STAGING` - where the model artefacts live. Default `retrain/staging/`.
  Unpack the [Zenodo deposit](https://doi.org/10.5281/zenodo.18817766) here.
- `ADMETS_DC_DIR` - DeepChem's cache for the MoleculeNet downloads and the
  scaffold split. Default `.deepchem_cache/`, populated on first run.

One limit of the deposit, stated in the paper and repeated here: it contains the
training SMILES and the derived fingerprint matrix but **not the training
labels**, which are MoleculeNet's and not ours to redistribute. The deposited
models can therefore be re-scored exactly, but retraining them requires
re-deriving the label matrix from MoleculeNet. The loading call and its
arguments are in the paper's Methods and in `retrain/retrain_models.py`.

## Engine: the record of what was run

These called the closed prediction engine. They are here to document the
procedure, not to be executed.

| Script | What it did |
|---|---|
| `revision_analyses/C1_cds_clinical/c1_run_cds.py` | Scored the CDS on the clinical-failure set and the 130-drug cohort |
| `revision_analyses/C1_cds_clinical/c1c_time_split.py` | Time-split check on drugs approved after the training data |
| `revision_analyses/C1_cds_clinical/simvastatin_profile.py` | Full current profile for simvastatin, behind Figure 6 |
| `revision_analyses/C2_pri_rank/c2_run_predictions.py` | Held-out Tox21 scaffold test set to a production PRI per prediction; produced `c2_predictions.csv`, the input to the conformal and PRI analyses |
| `revision_analyses/C2_pri_rank/c2b_rerun_pri_tables.py` | Re-ran the PRI tables on the corrected code |
| `revision_analyses/C2_pri_rank/c2_figure2.py` | Figure 2, ROC curves, drawn from the checkpoints |
| `revision_analyses/C3_bcs/c3_bcs_revalidation.py` | BCS re-validation on the current platform code |
| `revision_analyses/C5_cohorts/c5_build_cohort_table.py` | Cohort transparency table and structure verification against PubChem and ChEMBL |
| `revision_analyses/C5_cohorts/c5c_rescore.py` | Re-scored the CDS-130, PRI-38 and PRI-50 cohorts on corrected structures |
| `revision_analyses/R2/r2_ecfp_bit_substructures.py` | Mapped the top ECFP4 bits back to the substructures they encode |
| `retrain/build_ad_artefacts.py` | Rebuilt the applicability-domain artefacts |
| `retrain/install_models.py` | Installed verified models into the platform |
| `retrain/snapshot_outputs.py` | Snapshotted every downstream output before the retrained models overwrote it |
| `retrain/threshold_metrics.py` | Per-task metrics at the 0.5 cut-off and at the optimised threshold |
| `retrain/update_model_numbers.py` | Propagated the retrained metrics into the manuscript |
| `retrain/fig8_real_aop_scores.py` | Liver-specific AOP data for Figure 8 |
| `retrain/figS3_real_consensus.py` | Inter-engine consensus for the 20 reference drugs in Figure S3 |
| `retrain/bro5_case_studies.py`, `retrain/bro5_case_studies_v2.py` | Cyclosporine A and ARV-110 bRo5 and PROTAC values |
| `retrain/check_aop_schema.py`, `retrain/check_consensus_real.py` | Checks on what the engine exposes |
| `05_production_validation.py` | First-submission script: ran the reference drugs through the live system |

## The environment

`revision_analyses/C0_environment/ENVIRONMENT.md` records the exact interpreter,
package versions, platform commit and engine tier for every analysis, and lists
the platform fixes that landed before the revision together with their effect on
the reported numbers. `requirements.txt` pins the same versions.

Deep-PK (Tier 2) was **not** used for any reported analysis, so no result
depends on a third-party service being up. Deep-PK-only fields (hERG, DILI,
Caco-2, HIA) are correspondingly absent from the committed outputs.
