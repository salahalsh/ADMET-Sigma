# Where the committed data came from, and under what terms

The code in this repository is licensed CC BY-NC 4.0 (see `LICENSE`). Some of
the committed data files are derived from third-party public resources whose
terms are not the same, so they are set out separately here.

## Chemical structures and bioactivity labels

**Tox21** (12 assay endpoints). Committed in
`revision_analyses/C2_pri_rank/c2_predictions.csv`: the SMILES and the binary
assay labels for the **held-out scaffold test split only**, together with the
model output and reliability signals for each prediction. The labels are
present because without them empirical coverage and per-task AUC cannot be
computed at all, so omitting them would make the central claims uncheckable.

Source: the Tox21 Data Challenge 2014, a US federal collaboration (NCATS, NIH,
EPA, FDA), distributed via MoleculeNet and loaded here through DeepChem's
`load_tox21`. US federal government data, redistributed without further
restriction. Please cite Tox21 and MoleculeNet, not this repository, when using
the labels themselves.

**ClinTox** (2 endpoints). Used in `revision_analyses/C1_cds_clinical/`. Same
provenance via MoleculeNet.

Note on the Zenodo deposit: it holds the training SMILES and the derived
fingerprint matrix, but not the full training label matrix. That is a scope
decision about the deposit, not a licensing restriction; the labels are public
and are re-derived by calling the MoleculeNet loader, whose exact arguments are
given in `retrain/retrain_models.py` and in the paper's Methods.

## Drug cohorts and structure verification

`revision_analyses/C5_cohorts/c5_compound_table.csv` (260 entries) and the
files derived from it carry fields from two sources:

- **ChEMBL** (`chembl_id`, `max_phase`, `first_approval`, `chembl_withdrawn`,
  `withdrawn_first_year`, `withdrawn_countries`, `withdrawn_classes`), queried
  through the ChEMBL web services. ChEMBL data are released under
  **CC BY-SA 3.0**. These columns are redistributed here under those terms,
  with attribution to ChEMBL (EMBL-EBI); the share-alike condition applies to
  them and not to the code in this repository.
- **PubChem** (`pubchem_cid`, `pubchem_inchikey14`, `pubchem_smiles`), queried
  through the PUG REST API. PubChem content is in the public domain.

The `structure_check` column is this work's own: it records whether the SMILES
used by the platform resolves to the same first-block InChIKey as the PubChem
record for that name.

## Knowledge bases referenced but not redistributed

The adverse outcome pathway annotations draw on **AOP-Wiki** and the **OECD AOP
Knowledge Base**; the drug-interaction annotations draw on the FDA table of
substrates, inhibitors and inducers and on product labels. The curated tables
derived from them are part of the closed platform and are **not** in this
repository. Only the per-compound scores they produced are committed, inside
the analysis outputs.

## Third-party services

**Deep-PK** (Tier 2 of the platform) was not used for any analysis reported in
the paper, so no committed result depends on it. Deep-PK-only fields (hERG,
DILI, Caco-2, HIA) are absent from the committed outputs for that reason.

## How to cite

Cite the paper (see `CITATION.cff`) for the methods and the analyses, the
Zenodo deposit for the model checkpoints, and Tox21, MoleculeNet, ChEMBL,
PubChem, AOP-Wiki and the OECD AOP Knowledge Base for the underlying data.
