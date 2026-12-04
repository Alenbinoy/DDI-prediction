# DDI Prediction Program — Research/Industry-Ready Upgrade Plan

## Purpose

This document contains **only the changes to add to the existing DDI Prediction program** to make the training pipeline, model analysis, validation, and reproducibility substantially stronger.

The existing program already:
- loads DrugBank/TDC DDI data;
- canonicalizes SMILES with RDKit;
- creates 1024-bit Morgan/ECFP4 fingerprints;
- concatenates two drug fingerprints into 2048 pair features;
- trains an MLP or Logistic Regression classifier;
- supports random and drug cold-start splits;
- saves the trained model and metrics;
- provides terminal prediction and a Flask web app.

Do **not** replace the current project. Upgrade it in stages.

---

# 1. Data pipeline upgrades

## 1.1 Add a complete data-quality audit

Before every research training run, automatically report:

- total rows;
- unique drug pairs;
- unique drugs;
- number of interaction classes;
- missing drug/SMILES/labels;
- invalid SMILES;
- duplicate rows;
- duplicate canonical drug pairs;
- reversed pairs (`A,B` vs `B,A`);
- duplicate molecular structures under different names;
- class frequencies;
- percentage of rare classes.

Save the audit as:

```text
reports/data_audit.json
reports/data_audit.csv
```

Do not silently discard problematic records. Log how many were removed and why.

---

## 1.2 Standardize molecules

For every SMILES:

1. Parse with RDKit.
2. Remove invalid molecules.
3. Generate canonical SMILES.
4. Store the canonical form.
5. Keep the original SMILES for traceability.
6. Record failures.

Maintain:

```text
original_smiles
canonical_smiles
drug_id/name
```

This makes preprocessing reproducible.

---

## 1.3 Prevent data leakage

The training pipeline must detect and report:

- exact duplicate pairs;
- reversed duplicate pairs;
- identical canonical molecules with different drug names;
- train/test overlap at the drug level;
- scaffold overlap where applicable.

Never allow test information to influence feature preprocessing or model selection.

---

# 2. Feature engineering

## 2.1 Keep the current Morgan fingerprint baseline

Current baseline:

```text
Morgan radius = 2
nBits = 1024
```

Keep this as the reference experiment.

Also test:

```text
Morgan 1024 bits, radius 2
Morgan 2048 bits, radius 2
Morgan 2048 bits, radius 3
```

Do not remove the original configuration because it is needed for a fair baseline.

---

## 2.2 Add molecular descriptors

For each drug calculate:

- molecular weight;
- LogP;
- TPSA;
- H-bond donors;
- H-bond acceptors;
- rotatable bonds;
- ring count;
- aromatic ring count;
- heavy atom count;
- formal charge;
- fraction of sp3 atoms;
- molecular formula where useful.

Save the descriptor table so the exact features used by every experiment are inspectable.

---

## 2.3 Add pairwise features

Do not use only:

```text
[A fingerprint | B fingerprint]
```

Also calculate:

```text
abs(A - B)
A * B
A AND B
A XOR B
```

For continuous descriptors calculate:

```text
abs(descriptor_A - descriptor_B)
descriptor_A + descriptor_B
descriptor_A * descriptor_B
```

Also calculate molecular similarity, especially:

```text
Tanimoto similarity
```

The final feature representation should be configurable so experiments can compare:

```text
Morgan only
Morgan + descriptors
Morgan + pairwise features
Morgan + descriptors + pairwise features
```

---

# 3. Better model training

## 3.1 Model benchmark

Add the following models:

### Baseline
- Logistic Regression

### Classical ML
- Random Forest
- XGBoost

### Neural baseline
- Current MLP

### Improved MLP
Use:

```text
Input
↓
Dense layer
↓
Batch Normalization
↓
ReLU/GELU
↓
Dropout
↓
Dense layer
↓
Batch Normalization
↓
ReLU/GELU
↓
Dropout
↓
86-class output
```

Make hidden dimensions, dropout, learning rate and regularization configurable.

---

## 3.2 Handle class imbalance

Do not optimize only for accuracy.

Test appropriate class-weighting or sampling strategies.

Compare:

```text
normal training
class-weighted training
```

Do not use synthetic oversampling blindly on fingerprint data. Any oversampling strategy must be applied only inside the training split.

---

## 3.3 Hyperparameter search

Add a reproducible search configuration for:

- learning rate;
- hidden layer sizes;
- dropout;
- L2/weight decay;
- batch size where supported;
- number of training iterations/epochs;
- fingerprint size;
- fingerprint radius.

Use a validation set or cross-validation **inside the training data**.

The final test set must remain untouched until the final evaluation.

---

## 3.4 Early stopping

For the improved MLP:

- create train/validation/test partitions;
- monitor validation macro-F1 or validation loss;
- stop when validation performance stops improving;
- restore the best model.

Do not choose the model using the test set.

---

# 4. Generalization experiments

The program must support three research evaluation modes.

## 4.1 Random pair split

Keep the existing random split as the warm-start baseline.

---

## 4.2 Drug cold-start split

Keep and improve the current:

```text
--split drug
```

The test set must contain drugs that were not present in training.

Report the number of unseen drugs.

---

## 4.3 Bemis–Murcko scaffold split

Add:

```text
--split scaffold
```

Generate Bemis–Murcko scaffolds with RDKit.

Group molecules by scaffold before splitting.

The test set should contain scaffold families not represented in training as far as the split design permits.

Report:

- number of train scaffolds;
- number of test scaffolds;
- scaffold overlap;
- performance.

This is the most important additional generalization experiment after drug cold-start.

---

# 5. Repeated experiments

Every important model/split combination should run with multiple seeds.

Recommended:

```text
42
123
456
789
2026
```

Report:

```text
mean ± standard deviation
```

Example:

```text
Macro F1 = 0.742 ± 0.018
```

Do not report a single lucky run as the main research result.

---

# 6. Evaluation metrics

Add all of these where mathematically applicable:

### Classification

- Accuracy
- Balanced Accuracy
- Macro Precision
- Macro Recall
- Macro F1
- Weighted F1
- Matthews Correlation Coefficient

### Ranking

- Top-1 accuracy
- Top-3 accuracy
- Top-5 accuracy
- Top-10 accuracy

### Probability quality

- AUROC where appropriate
- PR-AUC where appropriate
- Brier score
- Expected Calibration Error (ECE)

Because the dataset is multi-class and imbalanced, **Macro F1 should be one of the primary metrics**, not accuracy alone.

---

# 7. Confusion and error analysis

Automatically generate:

```text
reports/confusion_matrix.png
reports/class_performance.csv
reports/top_errors.csv
```

For wrong predictions record:

- drug A;
- drug B;
- true interaction;
- predicted interaction;
- confidence;
- top-5 predictions;
- class frequency;
- scaffold information;
- whether the drugs were seen during training;
- molecular similarity.

Analyze whether errors are concentrated in:

- rare classes;
- unseen drugs;
- unseen scaffolds;
- chemically similar classes.

---

# 8. Calibration and uncertainty

Add probability calibration analysis.

Generate:

```text
reports/calibration_curve.png
reports/calibration_metrics.json
```

Evaluate whether a prediction with confidence 0.80 behaves approximately like an 80% confidence prediction.

Add an optional prediction policy:

```text
high confidence
medium confidence
low confidence / abstain
```

The system must be able to say that it is uncertain instead of always forcing a prediction.

---

# 9. Explainability

Add an explainability module.

For the MLP/classical models, investigate:

- SHAP or an equivalent feature-attribution method;
- important fingerprint bits;
- molecular substructures associated with important fingerprint bits.

For each prediction, where technically supported, produce:

```text
prediction
confidence
important features
chemical interpretation
```

Do not claim that feature importance proves a biological mechanism. It only explains model behavior.

---

# 10. Directionality analysis

The current system treats:

```text
A → B
```

and

```text
B → A
```

as potentially different.

Add a research analysis showing:

- how many interactions are directional;
- how many reverse pairs have different labels;
- performance with direction-aware features;
- performance when direction is ignored.

This should be included in the error analysis.

---

# 11. GNN experiment — after the baselines

Only after the fingerprint/descriptors experiments are complete, add a graph-based model.

Represent each molecule as:

```text
atoms = nodes
bonds = edges
```

Implement one strong graph baseline such as:

- GCN;
- GAT;
- MPNN.

For two drugs:

```text
Drug A → GNN → embedding A
Drug B → GNN → embedding B
                         ↓
                  pair representation
                         ↓
                    classifier
                         ↓
                  DDI interaction
```

Do not replace the MLP. The GNN must be an additional benchmark.

---

# 12. Optional multimodal experiment

Only after the structural models are stable.

Possible additional information:

- drug text/description;
- biomedical literature embeddings;
- target information;
- enzyme/transporter information.

A possible later architecture:

```text
molecular representation
        +
biomedical text representation
        +
optional target information
        ↓
fusion layer
        ↓
DDI classifier
```

This is a research extension, not the first upgrade.

---

# 13. Negative interaction prediction — do NOT add blindly

The current DrugBank-style benchmark is primarily positive DDI records.

Do not simply label random drug pairs as "no interaction."

If adding binary:

```text
interaction / no interaction
```

then implement a documented negative-sampling protocol and justify it scientifically.

Keep the current 86-class task separate from any binary experiment.

---

# 14. External validation

Add an independent evaluation stage.

Train on the primary dataset.

Then evaluate on an independent DDI source if its license and methodology permit.

Record:

```text
dataset name
dataset version/date
number of drugs
number of pairs
number of interaction classes
SMILES coverage
overlap with training data
```

Never mix an external test set into training.

---

# 15. Dataset expansion

## DrugBank

Do NOT scrape or redistribute restricted DrugBank data.

Use an authorized DrugBank academic/commercial license or a legally permitted dataset copy.

The official DrugBank academic program states that academic researchers can qualify for an academic license, although official downloads are currently temporarily paused.

If you obtain an authorized newer DrugBank release, add it as a **versioned dataset**, not by silently merging it with the existing benchmark.

Record:

```text
source
release/version
download date
license
preprocessing version
```

## Kaggle

Kaggle may contain DrugBank-derived copies, but **do not assume that a Kaggle upload grants permission to redistribute or commercially use DrugBank data**.

Before using any Kaggle DrugBank-derived dataset:

1. record the exact Kaggle dataset URL;
2. record uploader;
3. record dataset version/date;
4. inspect its license;
5. determine whether it is a duplicate of the existing 191,808-pair benchmark;
6. compare drug IDs, SMILES and interaction labels;
7. quantify overlap before merging.

Do not merge datasets just to increase row count.

A larger dataset is not automatically better if it introduces duplicates, inconsistent labels, different DrugBank versions, or leakage.

---

# 16. Dataset versioning

Create:

```text
data/
  raw/
  processed/
  manifests/
```

Every research run should save a manifest containing:

```text
dataset source
dataset version
row count
drug count
class count
preprocessing version
fingerprint configuration
split method
random seed
model configuration
software versions
timestamp
```

This makes the experiment reproducible.

---

# 17. Experiment tracking

Create:

```text
experiments/
```

Every experiment should save:

```text
config.json
metrics.json
predictions.csv
model/
logs/
```

Use a unique experiment ID.

Example:

```text
experiments/
  exp_001_mlp_morgan_random/
  exp_002_mlp_desc_random/
  exp_003_mlp_pairwise_random/
  exp_004_mlp_pairwise_drug/
  exp_005_mlp_pairwise_scaffold/
```

---

# 18. Final research comparison table

Automatically create:

```text
reports/model_comparison.csv
```

with columns similar to:

| Model | Features | Split | Seed | Accuracy | Macro F1 | Weighted F1 | Top-5 | MCC | ECE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|

The final paper should compare:

```text
Logistic Regression
Random Forest
XGBoost
Current MLP
Improved MLP
GNN
```

under:

```text
Random
Drug cold-start
Scaffold
```

---

# 19. Recommended implementation order

Do not implement everything simultaneously.

## Stage 1 — safest immediate upgrade

1. Data audit
2. Leakage checks
3. Morgan baseline
4. Molecular descriptors
5. Pairwise features
6. Class imbalance analysis
7. Better metrics
8. Confusion matrix
9. Repeated seeds

## Stage 2 — research-quality validation

10. Drug cold-start
11. Bemis–Murcko scaffold split
12. Hyperparameter tuning
13. Early stopping
14. Calibration
15. Uncertainty/abstention
16. Error analysis

## Stage 3 — advanced model

17. GNN/GAT/MPNN
18. Compare GNN against MLP
19. Explainability

## Stage 4 — external research strength

20. Independent external validation
21. Optional temporal validation
22. Optional multimodal model

---

# 20. Target architecture after the upgrade

```text
DrugBank / authorized DDI dataset
              ↓
        Data Quality Audit
              ↓
     Molecule Standardization
              ↓
          Canonical SMILES
              ↓
      ┌───────┴────────┐
      ↓                ↓
Morgan fingerprints   Descriptors
      ↓                ↓
      └───────┬────────┘
              ↓
       Pairwise Features
              ↓
       ┌──────┼─────────┐
       ↓      ↓         ↓
       LR     RF/XGB    MLP
                         ↓
                       GNN
              ↓
      Random / Drug / Scaffold
              ↓
       Multiple Seeds
              ↓
   Accuracy + Macro F1 + MCC
   Top-K + Calibration
              ↓
       Error Analysis
              ↓
       Explainability
              ↓
     External Validation
              ↓
        Final Model
```

---

# 21. Industry-readiness requirements

The final application should additionally have:

- deterministic preprocessing;
- versioned models;
- versioned datasets;
- saved preprocessing configuration;
- input validation;
- invalid-SMILES handling;
- model confidence;
- uncertainty/abstention;
- structured JSON API;
- prediction logging without sensitive patient data;
- reproducible training command;
- reproducible evaluation command;
- automated tests;
- dependency/version lock;
- clear model card;
- data card;
- audit trail for experiments;
- no clinical-risk claims;
- explicit disclaimer that predictions are research outputs, not clinical decisions.

---

# 22. Final success criteria

The project should not be considered "research-ready" simply because accuracy increases.

A successful upgrade should demonstrate:

1. Better performance than the original MLP baseline.
2. Improvement that survives multiple random seeds.
3. Performance on drug cold-start data.
4. Performance on scaffold-held-out data.
5. Proper handling of class imbalance.
6. No train/test leakage.
7. Calibration/uncertainty analysis.
8. Error analysis.
9. Explainability analysis.
10. Reproducible experiment tracking.
11. Independent validation where legally and scientifically possible.
12. Complete documentation of dataset versions and licenses.

The central research question should become:

> **Can richer molecular and pairwise representations improve multi-class DDI prediction while maintaining generalization to unseen drugs and unseen chemical scaffolds?**

That is a stronger research question than simply trying to maximize accuracy.

---

## Implementation status (2026-10-27)

### Implemented in this project

- Data audit JSON/CSV plus row-level traceability, canonicalization, duplicate,
  invalid/missing-row counts, reverse-pair analysis, class frequencies and rare-class counts.
- Morgan 1024/2048-bit, radius 2/3 configurations; molecular descriptors; pairwise
  XOR/AND and Tanimoto features; four feature-set choices.
- Logistic Regression, Random Forest and optional XGBoost model choices. XGBoost
  requires its separate package. MLP training uses a validation split, macro-F1
  early stopping, best-epoch restoration and optional validation-only parameter search.
- Training-only balanced sampling/weights, group-safe random pairs, drug holdout and
  Bemis–Murcko scaffold splits; configurable repeated seeds.
- Accuracy, balanced accuracy, macro/weighted metrics, MCC, top-k, AUROC, PR-AUC,
  Brier score, ECE, confusion/calibration plots, class scores and error CSVs.
- Prediction confidence tiers with low-confidence abstention; reusable experiment
  records, model comparison CSV and a dataset manifest.
- Single-file application (`main.py` contains the complete Python implementation),
  automated tests, theme preference controls and reduced-motion-aware transitions.

### Still gated or incomplete

- A batch-normalized/dropout MLP and GNN require a separate neural-network stack and
  comparative runs; the current MLP is scikit-learn's configurable baseline.
- SHAP/substructure explainability, multimodal features, temporal validation and
  negative-interaction prediction remain research extensions.
- Independent external validation needs a separately licensed, documented dataset;
  no restricted or unverified dataset is downloaded or merged automatically.
- DrugBank release/license details must be entered in the manifest by the researcher.
  The code cannot infer legal permission or a source release from a data file.
- The code now enables repeated-seed and held-out-split evaluations, but the project
  still needs completed real-data runs to demonstrate improved performance and meet
  the plan's research success criteria. Demo metrics are synthetic and not evidence.
- Dependency locking, a formally reviewed model card/data card, direction-aware vs.
  direction-ignored benchmark comparison, and clinician-reviewed risk policies have
  not been completed. Do not describe the project as clinically validated or
  industry-ready.
