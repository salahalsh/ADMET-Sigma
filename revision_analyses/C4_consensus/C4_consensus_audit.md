# C4 - Consensus weights (Reviewer 2 #13): code audit

Reviewer 2 #13: the consensus weights (0.45 / 0.30 / 0.15 / 0.10) look
arbitrary; "weight proportional to validation evidence x domain relevance"
does not derive them; the +/-0.10 sensitivity analysis does not show
optimality; optimise them or show alternatives are significantly worse.

## What the code actually does (read 2026-11-02, dev @ 940aaf166)

1. **Prediction values are NOT a weighted consensus.**
   `ADMETAggregator._calculate_multi` (`services/admet_aggregator.py`)
   merges engine outputs by PRIORITY: RDKit first, then each later engine
   fills only keys that are still missing (`if key not in result or
   result[key] is None`), and the trained Tox21/ClinTox models finally
   OVERRIDE their keys (`result.update(trained_ml_dict)`). Every value the
   platform displays, exports, or feeds to PRI / CDS / BCS / DDI / AOP is
   one engine's value, chosen by that priority order.

2. **The weights only drive a diagnostic.** `ConsensusScorer.score`
   (`services/consensus_scoring.py`) is called after the merge and writes
   `consensus_scoring` (method, engines, overall agreement and confidence),
   `consensus_agreement` (per property) and per-property confidence. The
   only readers are the CSV/Excel export columns `Consensus_Score`,
   `Consensus_Category`, `Consensus_N_Engines` (`views.py` lines ~558 and
   ~1077). No module reads a weighted consensus value.

3. **Consensus runs only in MULTI mode**, i.e. only when the user selects
   all tiers; the ML, RDKit and Deep-PK single-engine modes never compute it.
   Without Deep-PK, the remaining overlap is between constructs that share a
   name but measure different things (e.g. the Tox21 stress composite
   `hepatotoxicity_ml` versus the SMARTS-rule organ score from
   `ml_toxicity.py`), so a weighted mean of them has no single ground truth
   to be optimised against.

## Consequence for the manuscript

The Methods equation `C(p) = sum(w_i v_i) / sum(w_i)` and the sentence that
the platform "applies a weighted consensus framework" describe something no
reported number depends on. Optimising the weights would not change any
prediction, score, or validation result in the paper.

## Revision action (chosen)

* Correct the method description: values are resolved by an explicit
  source-priority rule (trained model > Deep-PK > lightweight ML > RDKit
  rules, per endpoint); inter-engine agreement is reported alongside as a
  diagnostic and flagged below 0.70 for expert review.
* State that the engine weights affect ONLY that agreement/confidence
  diagnostic, that they are expert-set priors, not optimised, and that no
  reported result depends on them. Remove "optimal"/"empirical calibration"
  wording and the weighted-consensus equation as a prediction rule.
* Keep the existing +/-0.10 sensitivity analysis only as evidence that the
  diagnostic's ranking is stable, not as evidence of optimality.
* Response to R2 #13: agree that the weights are not derived; explain the
  audit; note that formal optimisation would need endpoints that at least
  two engines predict AND that have experimental labels, which the
  reproducible (Deep-PK-free) configuration does not provide.

## Not done, and why

A weight optimisation (e.g. maximising AUROC on a held-out set) was not run:
(1) it would not change any reported value, because no value is a weighted
consensus; (2) in the reproducible configuration there is no endpoint
predicted by two engines that both target the same experimental quantity.
