# Round 2 new analyses, results

Numbers the Round 2 manuscript text may cite. Every value below is reproduced
by the script named beside it; nothing here is quoted from memory.

---

## 1. BCS accuracy against chance (Reviewer 2 comment 12)

`r2_bcs_permutation.py` → `r2_bcs_permutation.json`
Source: `C3_bcs/c3_bcs_per_drug_corrected.csv`, n = 95, 100,000 permutations,
seed 20261206.

| Quantity | Value |
|---|---|
| Observed four-class accuracy | **0.5579** (55.8%) |
| Observed adjacent-or-correct | 0.9158 (91.6%) |
| Cohen's kappa | 0.4081 |
| Permutation null, four-class | mean 0.2531, sd 0.0437, 95% range 0.168-0.337 |
| **Highest of 100,000 permutations** | **0.4526** |
| p (four-class) | **< 1.0 x 10^-5** |
| p (adjacent) | 2.0 x 10^-5 |

Baselines, because "chance" has three defensible meanings here:

| Baseline | Value |
|---|---|
| Uniform over 4 classes | 0.2500 |
| Always predict majority class (III) | 0.2632 |
| Independent marginals (kappa's p_e) | **0.2531** |

The three nearly coincide only because the experimental classes happen to be
near-balanced (I 24, II 24, III 25, IV 22). That is a property of this cohort,
not a general fact, which is exactly why the deleted phrase "well above
chance" was unsupportable as written.

The cleanest sentence available: 55.8% against a permutation null of
25.3% +/- 4.4%, no permutation of 100,000 reaching 45.3%, p < 10^-5.

**Also worth reporting**: predicted class distribution (I 36, II 25, III 24,
IV 10) is skewed against the experimental one (24/24/25/22). The rule
over-assigns Class I and under-assigns Class IV. This is a real calibration
observation and we should volunteer it.

---

## 2. ECFP4 bit to substructure mapping (Reviewer 2 comment 2)

`r2_ecfp_bit_substructures.py` → `r2_ecfp_bit_substructures.json`
Task NR-AhR (best TOX21 task, AUC-ROC 0.8155). Training set 6258 molecules,
5294 labelled for this task, 589 active, base active rate 11.1%.

**Re-featurization reproduces the deposited fingerprint matrix bit for bit**
(6258 x 2048). Independent confirmation of the Round 1 reproducibility gate.

Top 12 Random Forest Gini-importance bits:

| Bit | Importance | n mol | active% bit set | active% unset | enrichment | distinct envs | top environment |
|---|---|---|---|---|---|---|---|
| 1750 | 0.0299 | 3058 | 19.9% | 3.5% | 5.76x | 6 | `ccc` |
| 1380 | 0.0295 | 4094 | 17.1% | 1.1% | **15.95x** | 12 | aromatic C |
| 1873 | 0.0275 | 3890 | 17.4% | 1.9% | 9.05x | 13 | aromatic C |
| 875 | 0.0187 | 1448 | 25.0% | 7.3% | 3.42x | 7 | `ccc` |
| 1457 | 0.0166 | 449 | 37.1% | 9.2% | 4.02x | 15 | `cN` |
| 1855 | 0.0114 | 436 | 36.7% | 9.4% | 3.91x | 9 | `cnc` |
| 1171 | 0.0109 | 947 | 22.6% | 9.3% | 2.43x | 16 | `N` |
| **80** | 0.0107 | 3601 | **6.6%** | **17.2%** | **0.39x** | 9 | aliphatic C |
| 1088 | 0.0085 | 1844 | 18.5% | 8.2% | 2.26x | 17 | `ccc` |
| 1199 | 0.0079 | 1411 | 19.5% | 8.8% | 2.22x | 9 | `ccccc` |
| 378 | 0.0067 | 776 | 22.5% | 9.6% | 2.34x | 11 | aromatic N |
| 1357 | 0.0066 | 321 | 34.8% | 10.0% | 3.46x | 11 | `cc(c)c` |

Three findings, and the second and third are why this is an illustration
rather than a validation:

1. **The chemistry is coherent.** Seven of the top twelve bits are aromatic
   carbon environments, enriched in actives up to 16-fold. Aryl hydrocarbon
   receptor activation by planar polycyclic aromatics is uncontested, so the
   model has recovered the accepted structural basis for this endpoint. A
   reader can check this claim against the literature without trusting us.
2. **One of the top bits runs the other way.** Bit 80 (aliphatic carbon) has
   enrichment 0.39, it is important because it marks *inactives*. Gini
   importance is direction-agnostic, so importance alone carries no
   mechanistic reading. This single row is the clearest argument for the
   caveat we need to state.
3. **Bits collide.** Every bit maps to 6-17 distinct atom environments. No
   bit is a pharmacophore; it is a hash bucket.

Caveat to carry into the text: importances are the Random Forest's; the
deployed prediction averages RF and Gradient Boosting.

**Incidental reproducibility gap found**: the deposit contains
`training_smiles.txt` and `training_fingerprints.npy` but **no training
labels**, so a reader can re-score the models but cannot retrain them without
re-deriving labels from MoleculeNet. Worth one sentence in Data Availability.

---

## 3. Cohort provenance (Reviewer 2 comment 6)

### 3a. DrugBank, BLOCKED, and verifiably so

Two independent obstacles, both checkable by the reviewer:

1. **Licence.** DrugBank's academic datasets are CC BY-NC 4.0. ADMET-Sigma
   operates a paid tier, so using DrugBank to validate it is outside the
   NonCommercial grant. This is a principled bar, not a convenience.
2. **Availability.** DrugBank academic downloads are *currently paused*
   pending a change to how they distribute data; the withdrawn-drug SDF/CSV
   files are marked temporarily unavailable on releases 5.1.21 and 5.1.22
   (listing dated 2026-06-27).

So the cross-check cannot be performed, and we can say exactly why.

### 3b. Proposed open substitute: WITHDRAWN 2.0

Siramshetty et al., *Nucleic Acids Research* 2016 (original) and the 2023
update with pharmacovigilance data; `bioinformatics.charite.de/withdrawn_3`,
publicly accessible without registration.

Two reasons it is the better answer to this comment:

- It is purpose-built for withdrawn and discontinued drugs, and it separates
  safety withdrawals from discontinuations of unclear cause, the same
  distinction our cohort rule makes.
- **It defines "withdrawn" as recalled for safety reasons in at least one
  market**, which is verbatim the definition the manuscript uses and which
  Reviewer 2 comment 11 asks us to pin down. One citation answers both
  comments.

Note it is also CC BY-NC, so it can be *cited as a reference* for
concordance but not redistributed. Reporting concordance counts is ordinary
scholarly use; republishing their table is not.

**Open question for the user**, see status note. A 40-drug concordance
lookup against WITHDRAWN 2.0 has to go through their web interface; there is
no bulk academic download confirmed.

### 3c. The 38-drug reference set, reconstructed

From `C2_pri_rank/c2b_pri38_corrected.csv`:

*Approved (25)*: Aspirin, Metformin, Ibuprofen, Amlodipine, Metoprolol,
Simvastatin, Losartan, Omeprazole, Fluoxetine, Warfarin, Diazepam,
Carbamazepine, Acetaminophen, Caffeine, Propranolol, Amoxicillin, Naproxen,
Fluconazole, Gabapentin, Atenolol, Pioglitazone, Tamoxifen, Verapamil,
Imatinib, Phenytoin

*Withdrawn (13)*: Troglitazone, Rofecoxib, Valdecoxib, Tegaserod,
Sibutramine, Rosiglitazone, Cisapride, Terfenadine, Nefazodone, Bromfenac,
Benoxaprofen, Pemoline, Dexfenfluramine

**Honest characterisation**: a convenience sample. The approved arm is
widely prescribed drugs spanning common therapeutic classes; the withdrawn
arm is the canonical textbook safety withdrawals, each with a well-documented
cause. It was selected for familiarity and class coverage, not sampled
systematically from any register.

**The defence that actually holds**: no performance or validation claim rests
on this set. It is used only for descriptive component statistics of the
reliability index (manuscript line 710: mean PRI, band assignment, which
component varies most). Every inferential CDS result uses the separate
131-drug cohort. So we should (a) say plainly that it is a convenience
sample, (b) state that it supports no inferential claim and none is made,
(c) list all 38 in Supplementary so it is fully reproducible, and (d) concede
that the cherry-picking risk would be real for any claim beyond description.

---

## 4. Item 13, two cohorts merged in one paragraph

Confirmed at `manuscript.tex:710`. The paragraph opens on "the 38 approved and
withdrawn reference drugs" and then reports four chemical classes with
n = 15, 9, 8, 14, **which sum to 46, not 38**.

These are a different cohort: `C2_pri_rank/c2b_pri50_corrected.csv`, 50
compounds in four groups, `CLASS_A_ESTABLISHED` 15, `CLASS_B_NATURAL` 10,
`CLASS_C_PROTAC_MACRO` 10, `CLASS_D_FRAGMENTS` 15, less the 4 excluded for
unverifiable structure, giving 46. The sentence "Four compounds were excluded
because no verified structure could be obtained" also belongs to the 50-set.

Fix: split the paragraph, name both cohorts in section 2.17, and give the
50-set its own provenance entry with the same treatment as the 38-set.

---

## 5. Conformal coverage, never validated before (self-found, comment 2 class)

`r2_conformal_coverage.py` -> `r2_conformal_coverage.json`
`r2_conformal_verify_reconstruction.py` -> verifies the set reconstruction.

The Methods fix alpha = 0.10 and call a singleton set "committing at the 90%
level". **Empirical coverage was reported nowhere.** Validity is the one thing
a conformal predictor formally offers, so this is the same defect the reviewer
found for feature importances, on a different module.

Reconstruction is verified, not assumed: the stored CSV holds only set SIZE,
so the singleton's class is inferred from the stated rule
`set = {y : P(y) >= 1 - q_hat}`. A single threshold per task explains every
stored set size in **12 of 12 tasks**, which it could not do if the assumed
rule were not the rule used.

| Quantity | Value |
|---|---|
| n predictions / tasks | 6649 / 12 |
| **Marginal coverage** | **0.9022** (95% Wilson CI 0.8949-0.9091) |
| Nominal | 0.90, **inside the CI** |
| Tasks whose CI includes 0.90 | **12 of 12** |
| Set sizes | singleton 91.3%, empty 3.7%, both 5.0% |

So the conformal layer IS validly calibrated, marginally, even under scaffold
splitting which breaks exchangeability. That is a rare positive result in this
paper and it is measured, not asserted.

**But the marginal rate hides the failure that matters:**

| Class | n | share | Coverage | 95% CI |
|---|---|---|---|---|
| Inactive (0) | 6036 | 90.8% | **0.9659** | 0.9610-0.9702 |
| **Active (1)** | **613** | **9.2%** | **0.2757** | **0.2418-0.3124** |

Check: 0.908*0.9659 + 0.092*0.2757 = 0.902. Consistent with the marginal.

For a toxicity screen the actives are the compounds that matter, and the set
misses the true label for roughly **72%** of them. A user reading "90%
confidence" would be badly misled. Split conformal guarantees the marginal
rate only; the remedy is Mondrian (class-conditional) calibration, which this
version does not implement.

This independently corroborates the PRI result already in the paper (the index
"preferentially identifies negative predictions") from a second direction.

---

## 6. The DDI risk score is quoted but never defined (self-found, comments 5/11 class)

Section 3.5 reports "a risk score of 15.5" and "a risk score of 0". Neither
the main text nor the Supplementary defines the quantity or its scale. This is
the same defect as "15 highest-priority metabolites" and "major market": a
number used in Results with no definition in Methods.

From `admet_x/services/ddi_assessment.py::_compute_risk_score`, it is a
0-100 heuristic sum, capped at 100:

| Term | Contribution | Cap |
|---|---|---|
| Per inhibited CYP | `fraction_drug_metabolism * {100 strong, 60 moderate, 30 weak} * 0.7` | 70 |
| P-gp risk | high 15, moderate 10, low 5, minimal 0 | 15 |
| Narrow-TI interactions | 5 each | 15 |
| CYP induction alerts | 5 each | 15 |
| Known DDI matches | 2 each | 10 |

`fraction_drug_metabolism`: CYP3A4 0.50, CYP2D6 0.25, CYP2C9 0.15,
CYP2C19 0.10, default 0.05. Categories: critical >= 80, high >= 60,
moderate >= 30, low < 30. Nothing in it is fitted.

### 6a. And Section 3.5 misattributes simvastatin's 15.5

The text says the score is "driven by a single weak CYP3A4 inhibition flag
(P = 0.45)". Reproducing it from the formula and
`C1_cds_clinical/simvastatin_profile.json`:

- weak CYP3A4: 0.50 * 30 * 0.7 = **10.5**
- P-gp: `ddi_pgp_risk = minimal` -> **0**
- induction: `ddi_induction_risk = "Possible PXR activation"`, one item -> **5.0**
- total **15.5**, matching the reported value exactly

So a third of the score is a **PXR/CAR structural alert**, which Section 2.12
itself describes as "a structural alert, not a quantitative induction
prediction". The attribution in Section 3.5 is incomplete.

---

## 7. Section 3.7 reports an extrapolation as a result (minor)

"Processing 1000 compounds is estimated at ~10-15 min with four parallel
Celery workers, based on per-compound profiling times." No batch of that size
was timed end to end. The sentence already says "estimated", but a Results
section should say plainly that it is an extrapolation and not a measurement,
since the Abstract claims the platform "processes batches of up to 1000
compounds".
