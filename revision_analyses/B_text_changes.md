# B: Text-only revisions to `manuscript.tex`

Session B (text rewrites). No numbers, results text, Abstract or Conclusions were altered,
except that the CDS dimension *name* was changed inside the CDS validation Results text and
case studies, which item 4 required. Protected numeric sections untouched.

Code read for facts (never edited):
- `insilicox_web_app/admet_x/services/metabolite_prediction.py`
- `insilicox_web_app/admet_x/services/ddi_assessment.py`
- `insilicox_web_app/admet_x/services/clinical_developability.py`
- `insilicox_web_app/admet_x/services/prediction_reliability.py`
- `insilicox_web_app/admet_x/services/model_manager.py`
- `insilicox_web_app/admet_x/services/conformal_prediction.py`
- `insilicox_web_app/admet_x/services/consensus_scoring.py`
- `insilicox_web_app/admet_x/services/trained_ml_models.py`
- `insilicox_web_app/admet_x/engine_versions.py`
- `insilicox_web_app/admet_x/CLAUDE.md` (section "Thresholds")
- `ADMET-X paper/scripts/01_train_models.py`
- `deepchem/splits/splitters.py` (`ScaffoldSplitter`, `_generate_scaffold`)

---

## R2 #2 - Phase I metabolite prediction

**Section:** Implementation, "Phase~I Metabolite Prediction" (was one paragraph, now four).

**Before (whole subsection body):**
> "A knowledge-based metabolite prediction engine uses 15 curated SMARTS reaction patterns
> covering major Phase~I biotransformation pathways, inspired by SyGMa. Reactions include
> aromatic hydroxylation, N-/O-demethylation, S-oxidation, ester hydrolysis, and epoxidation
> (Additional file~1: Table~S4). Generated metabolites are screened against reactive metabolite
> structural alerts (quinone, quinone imine, epoxide, nitroso, acyl glucuronide precursor) and
> **the parent compound is screened against 11 DILI structural alerts** derived from the FDA Liver
> Toxicity Knowledge Base."

**After:** four labelled paragraphs. Summary of what each now states:

(a) **DILI screening of metabolites - VERIFIED IN CODE, no flag needed.** The brief anticipated
that only the parent was screened. It is not so at the time of checking: metabolites *are*
screened against the 11 DILI alerts. New text: "The parent compound and the putative metabolites
are both screened against a library of 11 DILI structural alerts ... a match on a metabolite
contributes to the compound's DILI risk category with a lower weight than the same match on the
parent, and is reported with an explicit metabolite prefix".
*Evidence:* `metabolite_prediction.py:_check_dili_alerts()` - parent loop over
`DILI_STRUCTURAL_ALERTS` (full library, risk-weighted +3/+2/+1), then a second loop
`for met in result.metabolites[:10]` matching only `risk in ('high','moderate')` alerts at
`dili_score += 1` ("Lower weight for metabolite alerts"), alert string prefixed `"Metabolite "`.
`DILI_STRUCTURAL_ALERTS` contains exactly 11 entries (counted). Reactive-metabolite screening of
each product: `_check_reactive()` against `REACTIVE_METABOLITE_ALERTS` (5 entries).

(b) **15 rules justified.** Added a "Rule selection and coverage" paragraph naming all 15
transforms grouped by reaction class (oxidation at carbon x4, oxidative dealkylation x5,
heteroatom oxidation x2, olefin epoxidation, hydrolysis x2, oxidative dehalogenation), stating
each rule carries its responsible CYP isoforms and a priority rank, and stating coverage relative
to SyGMa conservatively: SyGMa applies "on the order of a hundred" Phase I and II rules each with
an empirical probability, whereas ADMET-Sigma covers the high-frequency Phase I classes only, with
no Phase II, reduction, or low-frequency rearrangements. Points to Table S4.
*Evidence:* `metabolite_prediction.py:PHASE_I_REACTIONS` - 15 dicts, names as listed, each with
`cyp_enzymes`, `priority`, `category`. **The SyGMa rule-count comparison is stated as an order of
magnitude ("on the order of a hundred") because it comes from the cited SyGMa paper, not from our
code - please confirm against Ridder & Wagener 2008 before submission.**

(c) **Putative / no formation probabilities / caps.** New paragraph states the engine assigns no
formation probability, no site-of-metabolism likelihood and no abundance; notes promiscuous
matching (aromatic hydroxylation matches every aromatic C-H) means unconstrained enumeration
returns many theoretical structures and more chances for spurious alerts; then gives the two real
constraints: canonical-SMILES dedup with the parent excluded, and truncation to the 15
highest-priority products, with DILI screening further limited to the first 10. States explicitly
that these bound size but do not rank by likelihood and do not remove false-positive risk.
"Putative" is now used throughout the subsection and in the feature-comparison table row.
*Evidence:* `max_metabolites: int = 15` (constructor default); `seen_smiles` set seeded with
`Chem.MolToSmiles(mol)` to skip the parent and checked per product; `result.metabolites =
all_metabolites[:self.max_metabolites]`; `result.metabolites[:10]` in `_check_dili_alerts`.

**Draft reply to R2 #2:**
> We thank the reviewer. (a) We have verified and now state the screening scope precisely: both the
> parent compound and the generated metabolites are screened against the reactive-metabolite alerts
> and against the 11 DILI alerts, with a metabolite match contributing at lower weight and reported
> under an explicit metabolite label; the previous text understated this. (b) The subsection now
> justifies the 15 rules, grouping them by Phase I reaction class, noting that each carries its
> responsible CYP isoforms, and stating their coverage relative to SyGMa's larger probabilistic
> rule set, with the full list in Table S4. (c) We now state plainly that the engine assigns no
> formation probabilities and therefore cannot separate a major route from a negligible one, that
> output is deduplicated and capped at 15 products, and that an alert on an enumerated structure
> may be a false positive for a species never formed. All outputs are called "putative" throughout,
> and a dedicated limitation has been added.

---

## R2 #3 and #6 - DDI module

**Section:** Implementation. Subsection renamed
`\subsection{Drug-Drug Interaction Assessment}` -> `\subsection{CYP Inhibition-Based DDI Flagging}`
(new label `sec:ddi-impl`). Expanded from 2 short paragraphs to 6 labelled paragraphs.

- **Every "FDA-aligned" claim removed.** Background (line ~122): "FDA-aligned DDI risk assessment"
  -> "CYP inhibition-based DDI flagging". The only surviving occurrence of the string
  "FDA-aligned" in the file is the sentence that disclaims it: "we do not describe this module, or
  the platform, as FDA-aligned anywhere in this work."
- **What IS from guidance:** only the strong/moderate/weak inhibitor potency vocabulary. New text
  makes the mismatch explicit: the guidance defines those categories on *observed* substrate AUC
  fold change (>=5, 2-5, 1.25-2), whereas the module applies the same words to a predicted
  *probability* at 0.80 / 0.50 / 0.30, and the probability-to-AUC-ratio mapping is uncalibrated.
  *Evidence:* `ddi_assessment.py:CYP_INHIBITION_THRESHOLDS = {'strong':0.80,'moderate':0.50,'weak':0.30}`;
  module docstring quotes the FDA AUC-fold-change definitions.
- **P-gp - IS considered; stated accurately.** New text: compound labelled P-gp substrate and/or
  P-gp inhibitor when the Deep-PK probability exceeds 0.5, combined into a four-level qualitative
  P-gp risk label.
  *Evidence:* `_assess_pgp()` - `pgp_sub > 0.5`, `pgp_inh > 0.5`, then
  high/moderate/low/minimal risk label.
- **Induction - IS present but only as a structural flag.** Stated as "a SMARTS matching of
  structural features associated with PXR/CAR activation; it is a structural alert, not a
  quantitative induction prediction."
  *Evidence:* `_assess_cyp_induction()` - SMARTS pattern loop producing `induction_flags[:5]`.
- **Not covered (new paragraph):** no mechanistic static or PBPK model, so no predicted AUC ratio,
  no R value, no I/Ki; no time-dependent or mechanism-based inactivation; induction is a flag only;
  no BCRP, OATP1B1/1B3, OCT or MATE; no dose, exposure, route, inhibitor concentration or victim
  fm. *Evidence:* absence - grep for `BCRP|OATP|OCT|MATE` in `ddi_assessment.py` returns nothing;
  no AUC-ratio or Ki computation anywhere in the module.
- **How the scenarios were curated (new paragraph):** a hand-curated lookup table keyed by
  (inhibited isoform, inhibition strength); six keys populated (CYP3A4 strong, CYP3A4 moderate,
  CYP2D6/2C9/2C19/1A2 strong); each key lists named victim drugs with a one-line consequence;
  source stated as the FDA table of substrates, inhibitors and inducers plus product labels, with
  preference for narrow-TI or well-documented interactions; matches truncated to the first ten;
  described as "a fixed annotation layer, not a model: nothing in it is fitted".
  *Evidence:* `_check_known_ddis()` - literal `KNOWN_DDI_SCENARIOS` list, docstring
  "Reference: FDA Table of Substrates, Inhibitors and Inducers (2020)", `matches[:10]`.
- **Validation status (new paragraph):** "has not been validated against clinical DDI outcomes...
  sensitivity and specificity for clinically significant interactions are unknown."
- **Limitations:** a dedicated DDI limitation added (see the new five-part block at the end of
  Limitations).

> **NUMBER CORRECTED - 18 -> 19. Needs main session to confirm.** The manuscript said "a curated
> database of 18 clinically significant DDI scenarios". Counting `KNOWN_DDI_SCENARIOS` victim-drug
> pairs: CYP3A4 strong 6 (simvastatin, lovastatin, tacrolimus, cyclosporine, midazolam,
> ergotamine) + CYP3A4 moderate 2 + CYP2D6 strong 4 + CYP2C9 strong 2 + CYP2C19 strong 2 +
> CYP1A2 strong 3 = **19**. The text now says "19 perpetrator-victim scenarios" across "six such
> keys". This is in the Implementation section, not a protected results section, but please
> confirm 19 is the intended public figure (and whether Table S4/S-series or the platform docs
> quote 18, which would also need updating).

**Draft reply to R2 #3 and #6:**
> We accept both points. Every "FDA-aligned" claim has been removed from the manuscript, and the
> module is now called "CYP inhibition-based DDI flagging". The subsection now separates the one
> element genuinely taken from FDA guidance, the strong/moderate/weak inhibitor potency vocabulary,
> from the fact that the guidance defines those categories on observed substrate AUC ratios whereas
> we apply them to an uncalibrated predicted probability. We then state explicitly what is not
> covered: mechanistic static and PBPK modelling, time-dependent inhibition, quantitative enzyme
> induction (our induction output is a structural alert only), and the BCRP, OATP, OCT and MATE
> transporters, our transporter coverage being limited to two qualitative P-gp flags. The 19
> curated perpetrator-victim scenarios are described as a hand-curated annotation table transcribed
> from the FDA substrate/inhibitor/inducer table and product labels, and we state that the module
> has not been validated against clinical DDI outcomes. A corresponding limitation has been added.

---

## R2 #4 - Eq. 15 and the five CDS dimensions

**Section:** Implementation, "Clinical Developability Score (CDS)".

**Before:**
> "where $D_{\text{DL}}$ = **drug-likeness and oral bioavailability**, ..."
> plus one illustrative equation for `D_SP` only
> (`100 - [15*hERG + 10*AMES + 25*hepatotox_risk + 20*alert_penalty + 15*TOX21_max + 15*ClinTox_tox]`).

**After:** the symbol gloss now reads "$D_{\text{DL}}$ = drug-likeness", and a new "How each
dimension is computed" block gives one italicised paragraph per dimension, with Eq.
`eq:cds_safety` rewritten to match the code. Key points:

- **The drug-likeness / oral bioavailability conflation is resolved explicitly:** "we note for
  clarity, in response to review, that $D_{\text{DL}}$ contains *no* oral bioavailability term:
  oral absorption enters the CDS only through $D_{\text{PD}}$. An earlier description of this
  dimension as 'drug-likeness and oral bioavailability' conflated the two".
  *Evidence:* `clinical_developability.py:_score_drug_likeness()` uses only QED (x55), Lipinski
  violations (+25/+10/-10), PAINS (-15 each), SA (`max(0, 20-(sa-1)*4)`). No bioavailability key is
  read. Caco-2 / HIA / P-gp / TPSA are read only in `_score_permeability()`.
- `D_ML` (ex `D_MS`): baseline 50; -10 per inhibited CYP of 1A2/2C9/2C19/2D6/3A4, or +10 if CYP
  data present and none inhibited; -5 per positive CYP2D6/3A4 substrate; LogP term +15 to -20;
  -5/-10 for MW >450 / >500; -5/-15 for >=3 / >=4 aromatic rings; -5 to -8 for furan, thiophene,
  aromatic amine and N-dealkylation SMARTS.
  *Evidence:* `_score_metabolic_stability()` (function name unchanged in code; see Needs main session).
- `D_SP`: baseline 65; structural-alert penalty incl. high-LogP/low-TPSA promiscuity term; then
  `-30 * fraction of active TOX21 endpoints` (+5 if none active), -15 ClinTox CT_TOX, -20 AMES,
  -15 hERG, -10 hepatic-stress composite, -8 cardiac-stress composite. Eq. `eq:cds_safety` rewritten
  to this form (label preserved).
  *Evidence:* `_score_safety()` - `score = 65.0`, `score += alert_penalty`,
  `score -= tox_fraction * 30`, `ct_tox -> -15`, `hepatotoxicity_ml -> -10`,
  `herg_inhibition -> -15`, `cardiotoxicity_ml -> -8`, `ames -> -20`.
  **Note: the old equation's coefficients (15/10/25/20/15/15) did not match the code at all.**
- `D_PD`: baseline 40; Caco-2 +15/-10; HIA +15/-10; P-gp substrate -10; TPSA +15 to -10; BBB
  reported but does not change the score.
  *Evidence:* `_score_permeability()`.
- `D_PC`: accumulates from 0 over MW, LogP, NRotB, HBD, largest increment inside the Leeson window
  (e.g. +30 for MW 200-400 Da), neutral 50 if no descriptor available.
  *Evidence:* `_score_physicochemical()` - `score = 0.0`, MW branch +30/+20/+10, and the
  `score = 50.0  # No data -> neutral` fallback.
- Table S12 reference retained ("complete per-dimension term tables ... Additional file~1: Table~S12").

**Draft reply to R2 #4:**
> The main text now states how each of the five dimensions is computed, one short paragraph each,
> with the full term tables retained in Table S12. In doing so we resolved the ambiguity the
> reviewer identified: the drug-likeness dimension contains no oral bioavailability term at all,
> being composed of QED, Lipinski violations, PAINS and synthetic accessibility, while oral
> absorption enters the score only through the permeability and distribution dimension. The symbol
> gloss has been corrected accordingly, and we have replaced the illustrative safety-dimension
> equation with one that matches the implementation.

---

## R2 #7 - rename "Metabolic stability"

Renamed to **"CYP metabolic liability"**, symbol **`D_ML`** (chosen over keeping `D_MS`, so the
symbol and the name agree). Changed consistently in:

- Table `tbl:cds_dims` row: "Metabolic stability | 20% | CYP inhib. count, substrate status"
  -> "CYP metabolic liability | 20% | CYP inhib. count, substrate status, LogP, MW, aromatic ring
  count, bioactivation motifs" (key-parameter list also corrected to the actual inputs; the row is
  now two table lines). Safety row likewise corrected to "TOX21, hERG, AMES, structural alerts,
  hepatic-stress composite".
- Eq. `eq:cds` : `0.20 \cdot D_{\text{MS}}` -> `0.20 \cdot D_{\text{ML}}`; symbol gloss updated.
- Rationale sentence added: "it uses no measured or predicted intrinsic clearance or half-life,
  which is why it is named for CYP liability rather than for metabolic stability."
- Results, CDS validation: "the metabolic stability subdimension" -> "the CYP metabolic liability
  dimension" (3 occurrences, incl. the dimensional flagging paragraph). **No numbers touched.**
- Figure `fig:cds` caption: "Metabolic stability subdimension shows strongest separation"
  -> "CYP metabolic liability dimension shows strongest separation".
- Figure `fig:simvastatin` caption: "metabolic stability = 50.0" -> "CYP metabolic liability = 50.0".
- Case studies: aspirin "metabolic stability = 60" -> "CYP metabolic liability = 60";
  simvastatin "metabolic stability (50)" -> "CYP metabolic liability (50)"; cyclosporine
  "metabolic stability (20)" -> "CYP metabolic liability (20)"; ARV-110 "metabolic stability = 15"
  -> "CYP metabolic liability = 15". Numbers unchanged.
- Discussion: "a compound with CDS = 55 due to poor metabolic stability" -> "poor CYP metabolic
  liability"; "the metabolic stability subdimension" -> "the CYP metabolic liability dimension".
- Limitations: same rename.
- Also corrected an interpretation that the old name licensed: "reflecting the higher metabolic
  clearance risk of withdrawn drugs" -> "reflecting a higher predicted CYP interaction and
  bioactivation liability among the withdrawn compounds"; and in two case studies "reflecting
  CYP-mediated clearance (risk)" -> "reflecting its predicted CYP interaction liability".

*Evidence that the dimension is not clearance:* `clinical_developability.py:_score_metabolic_stability()`
reads `cyp*_inhibitor`, `cyp2d6_substrate`, `cyp3a4_substrate`, `logp`, `molecular_weight`,
`num_aromatic_rings` and bioactivation SMARTS. It reads no clearance, half-life or intrinsic
clearance field.

**Draft reply to R2 #7:**
> Agreed, and the name was misleading. The dimension is computed from CYP inhibition counts,
> CYP substrate status, LogP, molecular weight, aromatic ring count and bioactivation
> substructures, and uses no measured or predicted clearance or half-life. We have renamed it to
> "CYP metabolic liability" throughout the manuscript, tables and figure captions, and changed the
> symbol from D_MS to D_ML so that symbol and name agree. The platform label is being renamed to
> match. No validation numbers changed. We also corrected two places where the old name had led us
> to interpret the dimension as a clearance signal.

---

## R2 #9 - "historical" model performance

- PRI component rationale: "**The historical test-set AUC-ROC** provides a baseline floor for
  reliability" -> "**The AUC-ROC on the held-out test set during model development** provides a
  baseline floor for reliability".
- Discussion, "Advancing ADMET Prediction Beyond Point Estimates": "and **historical model
  performance** (0.25)" -> "and **the AUC-ROC on the held-out test set during model development**
  (0.25)".
- Per the coordinator's message, no other edits were made inside the PRI Methods subsection.

**Draft reply to R2 #9:**
> Corrected. The phrase "historical" was imprecise, since the quantity is simply the per-task
> AUC-ROC measured on the scaffold-split held-out test set at the time of model development. We
> now use that wording in both the Methods and the Discussion.

---

## R2 #15 - scaffold split

**Section:** Implementation, "Data Splitting." Before: a single sentence ("All datasets were
partitioned using scaffold-based splitting (80:10:10 ...) to simulate realistic generalization to
novel scaffolds."). After: three paragraphs stating only what the code does.

Stated facts and evidence:
- Splitter: DeepChem `ScaffoldSplitter`, reached via `dc.molnet.load_tox21()` /
  `dc.molnet.load_clintox()` with `splitter='scaffold'`.
  *Evidence:* `01_train_models.py:load_dataset()`.
- Scaffold key: RDKit `MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)`.
  Therefore **standard Bemis-Murcko, NOT the generic/graph framework** (element identity and bond
  order retained), and **stereochemistry discarded**, so enantiomers/diastereomers always share a
  key and always land in the same split.
  *Evidence:* `deepchem/splits/splitters.py:_generate_scaffold()` (default
  `include_chirality=False`), called from `ScaffoldSplitter.generate_scaffolds()`.
- Deterministic ordering: scaffold sets sorted by decreasing size, ties broken by lowest member
  index; filled train, then valid, then test; largest families to train.
  *Evidence:* `sorted(scaffolds.items(), key=lambda x: (len(x[1]), x[1][0]), reverse=True)` and
  the `train_cutoff`/`valid_cutoff` loop.
- **No seed is consumed by the split.** `random_state = 42` in the training script governs only
  the RF and GB fits.
  *Evidence:* `01_train_models.py` RF_PARAMS / GB_PARAMS `'random_state': 42`;
  `ScaffoldSplitter.split()` accepts `seed` but `generate_scaffolds` is deterministic.
- **Salt stripping is NOT applied before scaffold generation** - stated as a caveat. The script
  splits via the MoleculeNet loader, so scaffold keys are computed from the SMILES as distributed,
  upstream of the manuscript's preprocessing step (3).
  *Evidence:* `load_dataset()` calls the loader with `splitter='scaffold'` directly; no
  standardisation runs before it.
- Second caveat added: an exact-match Bemis-Murcko key can separate closely related scaffolds, so
  scaffold splitting reduces but does not eliminate train/test similarity.

**Draft reply to R2 #15:**
> We have replaced the one-line description with the exact procedure. Splitting is performed by
> DeepChem's ScaffoldSplitter via the MoleculeNet loaders; the scaffold key is RDKit's
> MurckoScaffoldSmiles with includeChirality=False, which is the standard Bemis-Murcko scaffold
> rather than the generic framework, and which discards stereochemistry so that stereoisomers
> always share a split. Scaffold sets are ordered deterministically by decreasing size with ties
> broken by lowest member index and assigned largest-first to train, then validation, then test;
> the split consumes no random seed, and the seed we report governs only the classifier fits. We
> also record two honest caveats: because splitting happens inside the MoleculeNet loader, scaffold
> keys are computed before our salt-stripping step, and exact-match scaffold keys reduce but do not
> eliminate train/test structural similarity.

---

## R2 #16 - model drift and recalibration

**Section:** new block of five paragraphs appended to "Critical implementation issues ...
Software Maintenance and Long-Term Availability", plus a limitation. Maintenance item (iii) now
reads "a quarterly model update cycle ... governed by the retraining protocol set out below".

What is **automated** (verified):
- **PRI model-performance AUC is NOT hard-coded.** It is read at inference from the loaded model's
  metadata: per-task value preferred, model-level mean as fallback, and 0.5 (zero contribution)
  when no metadata is present.
  *Evidence:* `prediction_reliability.py:_score_model_performance()` -
  `per_task_metrics = model_metadata.get('per_task_metrics', {})`,
  `auc_roc_per_task = per_task_metrics.get('auc_roc', {})`,
  `mean_auc = model_metadata.get('auc_roc', 0.5)`, then
  `score = max(0.0, 2.0*(float(task_auc)-0.5))`; `if not model_metadata: return` default.
  Metadata source: `model_manager.py` loads `os.path.join(model_dir, 'metadata.json')`.
  Consequence stated in text: swapping a model directory propagates new AUCs with no code change,
  and a metadata-less model degrades to zero contribution rather than reusing a stale figure.

What is **procedure, not enforcement** (stated as such):
- Nothing verifies the AUCs in `metadata.json` were re-derived on a genuinely held-out partition.
  Re-deriving them under the same scaffold-split protocol is a procedural requirement.
- **Conformal calibrators** are per-task artefacts fitted on a held-out calibration partition,
  serialised separately from the classifiers and loaded at inference; a quantile fitted to one
  model's score distribution is meaningless for another, and **the loading path does not detect a
  classifier/calibrator mismatch**. Text calls this "the most hazardous coupling in the pipeline"
  and requires model+calibrator to be treated as one indivisible artefact.
  *Evidence:* `conformal_prediction.py` - `calibrate()` computes `self.quantile` from
  `calibration_scores`; `ToxicityConformalPredictor.load_from_model('tox21')` loads saved
  calibration data; no classifier-identity check. `model_manager.py` contains no conformal handling.
- **Consensus engine weights are a hard-coded table** and therefore do not drift on retrain, but
  also do not improve; revisiting the table is part of the cycle.
  *Evidence:* `consensus_scoring.py:ENGINE_WEIGHTS` module-level dict;
  `self.weights = engine_weights or ENGINE_WEIGHTS`.
- **Job fingerprint versioning exists and is composed, not hand-assigned**: RDKit tier reports the
  installed RDKit release; ML tier reports the row's model version; Deep-PK is recorded explicitly
  as unversioned; MULTI composes the contributing tiers. Text notes the fingerprint does **not**
  cover metadata or calibrator hashes, so it would not reveal a model/calibrator mismatch;
  extending it is listed as planned.
  *Evidence:* `engine_versions.py` - module docstring, `ENGINE_NAMES`,
  `_UNVERSIONED_API = 'deep-pk:unversioned-api'`, `_installed()` reading
  `importlib.metadata.version`.

**Draft reply to R2 #16:**
> We have added an explicit retraining protocol and separated what the implementation guarantees
> from what the maintainer must guarantee. The PRI's model-performance component is not hard-coded:
> it reads the per-task AUC-ROC from each model's metadata record at load time, so replacing a
> model propagates the new values automatically, and a model shipped without metadata degrades to a
> zero contribution rather than reusing a stale figure. By contrast, re-deriving those AUCs on a
> genuinely held-out partition, and regenerating the conformal calibrators with the classifiers
> they accompany, are procedural obligations that the loading path does not currently enforce; the
> consensus engine weights are a fixed table that must be revisited by hand. We describe the
> existing composed engine-version fingerprint, note that it does not yet cover the metadata and
> calibrator artefacts, and record automated enforcement as a priority. A corresponding limitation
> has been added.

---

## R1 (AOP not used this way in pharma) and R2 #14 (no quantitative validation)

Reframed throughout as qualitative, hypothesis-generating annotation. Changes:

- Subsection renamed: "Adverse Outcome Pathway Mapping" -> **"Qualitative Adverse Outcome Pathway
  Annotation"**, with a new opening paragraph conceding the premise: the AOP construct "originates
  in regulatory ecotoxicology and chemical hazard assessment rather than in pharmaceutical
  development, and is not in routine use as a decision instrument in drug discovery"; "Nothing in
  this module predicts an organ-level adverse outcome, estimates its probability, or has been
  calibrated against one."
- The confidence equation (`eq:aop_confidence`, label kept) is now explicitly "an ordinal
  strength-of-evidence annotation for ranking the shortlist ... not a calibrated probability".
- Background: "A third critical gap lies in the **mechanistic interpretability** of toxicity
  predictions. Traditional ADMET tools operate as **black-box predictors** ... no existing ADMET
  tool maps its predictions to established AOPs." -> rewritten as "A third gap is that a toxicity
  prediction is usually delivered as a probability with no accompanying mechanistic hypothesis, and
  therefore with no indication of which experiment would test it," plus an up-front note that the
  AOP framework "is not an established decision instrument in pharmaceutical discovery, and we use
  it here only as a vocabulary for qualitative mechanistic annotation"; the absolute novelty claim
  softened to "we are not aware of a publicly available ADMET tool that attaches such annotation".
- Background: "To address the mechanistic interpretability gap, ADMET-Sigma maps predicted toxicity
  endpoints to 17 curated Adverse Outcome Pathways." -> "To attach a mechanistic hypothesis to a
  predicted toxicity, ADMET-Sigma annotates predicted endpoints against 17 curated Adverse Outcome
  Pathways; this annotation is qualitative and hypothesis-generating, and is not a validated
  mechanistic prediction."
- Discussion subsection retitled "Mechanistic Toxicity Understanding Through AOP Mapping" ->
  **"AOP Annotation as a Hypothesis-Generating Layer"**. Removed: "**the first integration** of
  computational ADMET predictions with the AOP framework" and "The 17 curated AOPs **transform
  black-box toxicity predictions into mechanistically grounded narratives**". Replaced with an
  explicit concession to R1, the statement that the module does not confer mechanistic validity,
  the narrower claim that its value is that a pathway shortlist is *falsifiable* (it says what to
  measure next), and "Any claim of priority or novelty for this coupling is withdrawn; we make none
  here."
- New paragraph for R2 #14: "The decisive limitation is that this module is unvalidated. No
  quantitative benchmark of AOP triggering has been performed ... the recall and precision of
  pathway triggering are unknown, as is its false-positive rate on compounds with no mechanistic
  liability," with a stated reason for not supplying one in this revision (a defensible reference
  set is a study in its own right) and a commitment to build it.
- Limitations: dedicated "The AOP annotation is unbenchmarked" paragraph.
- Validation-status paragraph (4) now says the metabolite, DDI and AOP layers are "*unvalidated*"
  and that "a case study is an illustration and not a benchmark".
- Global wording: "AOP mapping" -> "AOP annotation", "adverse outcome pathway mapping" ->
  "... annotation" (incl. the feature-comparison table row and the `fig:aop` caption, which now
  reads "qualitative evidence for candidate MIEs ... the mapping is hypothesis-generating and
  unvalidated"); the UI paragraph now says the panel lists "each candidate pathway ... labelled as
  a mechanistic hypothesis".

**Draft reply to R1 / R2 #14:**
> We accept both criticisms and have reframed the module rather than defending it. The subsection
> is now titled "Qualitative Adverse Outcome Pathway Annotation" and opens by conceding that the
> AOP construct comes from regulatory hazard assessment rather than pharmaceutical development and
> is not a routine decision instrument in discovery; we state that the module predicts no
> organ-level outcome and has been calibrated against none. Claims of "mechanistic
> interpretability", of transforming black-box predictions into mechanistically grounded
> narratives, and of being the first such integration have all been removed, and we withdraw any
> priority claim. We also state plainly that no quantitative benchmark of pathway triggering exists,
> so recall, precision and the false-positive rate are unknown; we explain that building a
> defensible mechanism-annotated reference set is a separate study, and we commit to it.

---

## Our own finding: organ-score relabel

**Section:** Implementation, `\subsubsection{Derived Organ Toxicity Predictions.}` ->
`\subsubsection{Derived TOX21 Stress-Response Composites.}` (new label `sec:stress-composites`).
**All four equation labels preserved** (`eq:hepatotox`, `eq:cardiotox`, `eq:nephrotox`,
`eq:neurotox`); only the left-hand-side names changed:

| Before | After |
|---|---|
| Hepatotoxicity | Hepatic-stress composite |
| Cardiotoxicity | Cardiac-stress composite |
| Nephrotoxicity | Renal-stress composite |
| Neurotoxicity | Neuro-stress composite |

New paragraph added in bold: "**These composites are not organ-level toxicity predictions and must
not be read as such.**" with three stated constraints: (1) no external validation against
organ-level clinical or histopathological outcomes, the labels being in vitro qHTS assay calls;
(2) **no valid decision threshold**, because each constituent classifier's operating point derives
from its own imbalanced label distribution and those points "differ by more than an order of
magnitude across assays", so a weighted average of raw probabilities inherits no single meaningful
cut-off, and the composites are "reported as continuous relative indices for ranking and are never
thresholded into a positive or negative call"; (3) deliberately not named after an organ.
Added: real hERG and hepatotoxicity predictions "are taken from the Deep-PK engine (Tier~2) and
are reported as separate fields; they are not derived from Eqs. 10-13."

Other relabels: the consensus-weight sensitivity sentence now reads "baseline TOX21
stress-response composites (hepatic-stress mean = 0.093, cardiac-stress = 0.124, renal-stress =
0.102, neuro-stress = 0.079)" (**numbers unchanged**); implementation issue (4) "The organ-level
toxicity estimates" -> "The TOX21 stress-response composites" and "shaping an organ toxicity
score" -> "shaping a composite index"; CDS table safety row and Eq. `eq:cds_safety` now name the
hepatic-stress and cardiac-stress composites rather than "hepatotox"; Limitations gained a
dedicated paragraph.

*Evidence:* `admet_x/CLAUDE.md`, section "Thresholds": "`cardiotoxicity_ml` is not hERG and
`hepatotoxicity_ml` is not DILI. They are Tox21 stress blends ... `_weighted_organ_score` averages
probabilities whose thresholds differ >10x, so the blend has no valid cut-off of its own - do not
score it, and do not label it after an organ. Real hERG/DILI live in the Deep-PK fields
`herg_inhibition` / `hepatotoxicity`." Same file gives the per-task `optimal_thresholds` spread
(FDA_APPROVED 0.956, CT_TOX 0.066, SR-MMP 0.076, NR-PPAR-gamma 0.013, NR-AhR 0.137), which is the
>10x spread the text refers to. `trained_ml_models.py:_derive_hepatotoxicity()` docstring confirms
the 5-assay weighted combination and the sensitivity<0.05 exclusion rule.

**Draft reply (volunteered correction):**
> On re-examining our own code we found a naming error that we are correcting rather than leaving
> for a reader to find. The four quantities previously called hepatotoxicity, cardiotoxicity,
> nephrotoxicity and neurotoxicity are weighted averages of Tox21 in vitro assay probabilities;
> they have never been validated against organ-level outcomes, and because their constituent
> classifiers carry operating points that differ by more than an order of magnitude they admit no
> valid decision threshold. They are now named for the stress response they summarise (for example
> "hepatic-stress composite"), are described as continuous relative indices that are never
> thresholded, and we state that the genuinely organ-level hERG and hepatotoxicity predictions come
> from the external Deep-PK engine instead. The platform labels are being changed to match.

---

# Needs main session

1. **Abstract (line 92) - two protected phrases.** It still contains "conformal prediction and
   **historical model performance**" (R2 #9) and "per-dimension analysis identified **metabolic
   stability** as the strongest discriminating dimension" (R2 #7). Both need the new wording
   ("the AUC-ROC on the held-out test set during model development"; "CYP metabolic liability") for
   the revision to be internally consistent. I did not edit the Abstract.
2. **Conclusions (line 826) - one protected phrase.** "where **metabolic stability** emerges as the
   strongest single dimension" needs renaming to "CYP metabolic liability" (R2 #7). Also consider
   whether "the lack of mechanistic interpretation for predicted toxicity" (first paragraph of
   Conclusions) should be softened in line with the AOP reframing, since the body no longer claims
   to supply mechanistic interpretation.
3. **DDI scenario count 18 -> 19.** I changed the Implementation text to 19 after counting
   `KNOWN_DDI_SCENARIOS`. Please confirm, and check whether the Additional file / platform docs
   quote 18.
4. **Metabolite DILI screening - confirm code change is the intended final state.** At the time I
   read it, `_check_dili_alerts()` already screened the first 10 metabolites against the
   high/moderate DILI alerts. The manuscript now says both parent and metabolites are screened. If
   you revised that function further (e.g. changed the 10-metabolite cap, the risk filter, or the
   weighting), the sentence may need a small numeric adjustment.
5. **CDS safety dimension thresholds the composites.** `_score_safety()` applies a 0.5 cut-off to
   `hepatotoxicity_ml` and `cardiotoxicity_ml` (-10 and -8). This contradicts the manuscript's new
   (and correct, per `CLAUDE.md`) position that the composites have no valid cut-off. I recorded it
   in Limitations as an internal inconsistency requiring rederivation rather than hiding it, but it
   is a real code issue for you to decide on.
6. **Platform label rename.** Per the brief you are renaming the platform's "Metabolic stability"
   label to "CYP metabolic liability". The manuscript now uses `D_ML` as the symbol (not `D_MS`) -
   please keep the code/UI symbol consistent if it is surfaced anywhere.
7. **Function name vs. public name.** `clinical_developability.py:_score_metabolic_stability()` and
   the `metabolic_stability_score` field still carry the old name. Out of scope for me (read-only);
   flagging so the rename is complete if you want it to be.
8. **BCS permeability description is stale.** The Implementation BCS paragraph still describes "a
   bell-shaped LogP optimality (centered at 2.0, sigma = 3.0)". `admet_x/CLAUDE.md` records that
   this was removed (`_bell_score` deleted, commit ad14c8b5) and replaced with TPSA-dominant +
   HBD + LogP-as-a-floor + MW, improving 4/9 -> 8/9. I did **not** change it, because the BCS
   accuracy numbers are yours and the simvastatin case study explicitly attributes its
   misclassification to the 90 A^2 TPSA threshold. This needs your decision: either the manuscript
   describes a superseded algorithm, or the reported BCS numbers predate the fix.
9. **SyGMa rule count.** My metabolite text says SyGMa applies "on the order of a hundred" Phase I
   and II rules. That is from the cited paper, not from our code; please verify against Ridder &
   Wagener 2008 before submission.
10. **Table S4, S8, S9, S12 (Additional file 1) will need matching edits** - S4 (metabolite rule
    list, now described as carrying isoforms and priorities), S8 (validation-type categorisation,
    now says metabolite/DDI/AOP are unvalidated and the composites have no threshold), S12
    (per-dimension CDS formulas, now referenced as "complete per-dimension term tables" and must
    match the corrected safety equation and the `D_ML` name). I did not edit
    `additional_file_1.tex`.
