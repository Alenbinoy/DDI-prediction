# DDI Prediction: Drug-Drug Interaction Predictor

A complete, runnable project that predicts how two drugs interact, built for a BSc Data Science and AI research paper.

You enter two drug names and a research model estimates the interaction in both directions. Training writes data-quality audits, experiment artifacts, class-imbalance-aware metrics, calibration reports, and error analyses. The model remains a research prototype, not a clinical decision tool.

```
Drug names ──> PubChem / built-in list ──> SMILES ──> RDKit Morgan fingerprints
                                                           │
                    [fingerprint(A) | fingerprint(B)] ◄────┘
                                  │
            Logistic Regression / Random Forest / MLP
                                  │
        interaction probabilities ──> Flask API ──> HTML page
```

## What is in this folder

```
ddi_project/
├── main.py            Application, training, prediction, data and web code
├── tests/              Automated research-pipeline and API tests
├── requirements.txt   Python libraries to install
├── README.md          This guide
├── frontend/
│   └── index.html     The web page (served automatically, nothing to build)
├── data/              Created on first run (downloaded dataset, name cache)
├── models/            Created on first run (trained model + metrics .json)
├── reports/           Audit, descriptors, comparison, error and calibration reports
└── experiments/       Per-seed configuration, metrics, predictions, logs and model
```

All Python application code is in `main.py` so the project is easy to open and
edit in one place. The command-line options and optional XGBoost add-on remain
available; install the standard dependencies with `pip install -r requirements.txt`.

---

## 1. What you need

### Computer

| Item | Requirement |
|---|---|
| Operating system | Windows 10/11, macOS, or Linux |
| Python | **3.9 to 3.13** (3.11 or 3.12 recommended) |
| RAM | 4 GB minimum, 8 GB comfortable |
| Disk space | About 1 GB free (libraries, dataset, model) |
| GPU | **Not needed.** Everything runs on the CPU |
| Internet | Needed for the first install, for downloading the dataset, and for looking up drug names that are not in the built-in list |

Check your Python version with `python --version` (Windows: `py --version`). If you do not have Python, install it from https://www.python.org/downloads/ and tick **"Add Python to PATH"** during installation on Windows.

### Python libraries

All of these are in `requirements.txt` and install with one command.

| Library | What it is used for |
|---|---|
| `numpy` | Arrays and numeric computation |
| `pandas` | Reading and cleaning the dataset |
| `scipy` | Sparse matrices (keeps memory low) |
| `scikit-learn` | The classifier (MLP / logistic regression) and the evaluation metrics |
| `rdkit` | Chemistry: reads SMILES, builds Morgan fingerprints, draws molecule structures |
| `flask` | The web server and JSON API |
| `joblib` | Saving and loading the trained model |
| `requests` | Downloading the dataset and looking up drug names on PubChem |
| `matplotlib` | Saving confusion-matrix and calibration plots |

> **Why there is no PyTDC and no PyTorch.** PyTDC pins very old and very heavy dependencies (transformers, tiledbsoma, `numpy<2`, an old RDKit) that often fail to install or clash with other libraries. This project downloads the same DrugBank file directly instead, so the install stays small and reliable. PyTorch is also not needed, because the model is scikit-learn. See section 9 if you want to extend it with PyTorch later.

---

## 2. Setup (about 5 minutes)

Open a terminal inside the `ddi_project` folder.

**Windows (PowerShell or Command Prompt)**

```
py -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux**

```
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Using a virtual environment (`venv`) keeps this project's libraries separate from everything else on your computer, which avoids most version conflicts. Next time you open a new terminal, only run the `activate` line again.

Now verify everything:

```
python main.py check
```

Run the automated checks with:

```
python -m unittest discover -s tests -v
```

You should see `[OK]` next to every library and the final line `RESULT: everything required is ready.` The two `[WARN] internet` lines are only a problem if you are offline and want to train or look up new drug names.

---

## 3. Run it

### Option A: 1-minute demo (no download, works offline)

```
python main.py demo
```

This trains a small model on **synthetic** data and opens the web app at **http://localhost:8000**. The page shows a yellow banner saying the model is a demo. Use it only to check that the page and server work. The predictions mean nothing medically.

### Option B: the real project (DrugBank data)

```
python main.py train
python main.py serve
```

1. `train` downloads the DrugBank DDI file into `data/`, audits and standardizes it, creates features, evaluates the selected model, and saves it to `models/ddi_model.joblib`. Time depends on the selected features/model and hardware.
2. `serve` starts the web app at **http://localhost:8000**. If port 8000 is busy it picks the next free port and prints the address. Add `--open` to open your browser automatically.

Stop the server with `Ctrl + C`.

### Using the web page

1. Type the first drug (the one that acts on the second) and the second drug. Suggestions appear for the built-in names. You can also click a pair under "Try a pair" or "Higher-concern examples to review". The latter are illustrative examples, not an exhaustive or clinically ranked list.
2. Click **Check interaction**.
3. You see both molecule structures, the leading interaction, model confidence/uncertainty, a keyword-based risk hint, the top five interaction types, and the **reverse order** result. Order matters because interaction labels are directional.
4. Click **Download result as CSV** to keep the numbers for your paper.
5. Use **Appearance** to select system preference, white mode, or black mode. The choice is saved in this browser.

Drug names are resolved in this order: built-in list (works offline), pasted SMILES (for example `CC(=O)OC1=CC=CC=C1C(=O)O`), then a PubChem lookup (needs internet; results are cached in `data/name_cache.json`).

---

## 4. All commands

```
python main.py check                          # verify the environment
python main.py demo                           # synthetic-data demo + web app
python main.py train [options]                # train a model
python main.py serve [--port 8000] [--open]   # start the web app
python main.py predict --a warfarin --b aspirin   # predict in the terminal
```

Options for `train`:

| Option | Meaning |
|---|---|
| `--source drugbank` (default) | Download and use DrugBank DDI |
| `--source csv --csv file.csv` | Use your own file (see section 6) |
| `--source demo` | Synthetic demo data |
| `--model mlp` (default) | Neural network, 2 hidden layers (512, 256) |
| `--model logreg` | Logistic regression baseline, faster and weaker |
| `--model randomforest` | Random Forest baseline |
| `--model xgboost` | Optional XGBoost benchmark (requires `python -m pip install xgboost`) |
| `--split random` (default) | Random 80/20 split of drug pairs |
| `--split drug` | Harder test: every test pair contains a drug never seen in training |
| `--split scaffold` | Hold out Bemis–Murcko scaffold groups from training |
| `--features morgan` | Original ordered Morgan fingerprint baseline |
| `--features descriptors` | Morgan fingerprints plus molecular descriptors and pair combinations |
| `--features pairwise` | Morgan plus XOR/AND and Tanimoto pair features |
| `--features all` | Morgan, pairwise, Tanimoto and molecular descriptors |
| `--fp-bits 2048 --fp-radius 3` | Choose one of the supported Morgan configurations |
| `--class-weight balanced` | Balance classes on training data only |
| `--seeds 42 123 456 789 2026` | Repeat evaluation and summarize mean and standard deviation |
| `--tune` | Small validation-only MLP parameter search; held-out test is not used |
| `--hidden-layers 512,256 --learning-rate 0.001 --alpha 0.00001` | Configure the MLP |
| `--dataset-version ... --dataset-license ... --dataset-url ...` | Record source provenance in the manifest |
| `--epochs 15` | Training epochs (default 15) |
| `--max-samples 20000` | Train on a subset, for a quick trial run |
| `--seed 42` | Random seed for reproducible results |
| `--model-path path` | Where to save the model |

Useful recipes:

```
python main.py train --max-samples 20000 --epochs 5     # fast trial run (about 1 minute)
python main.py train --model logreg                     # baseline row for your results table
python main.py train --split drug --model-path models/ddi_coldstart.joblib
python main.py train --split scaffold --features all --class-weight balanced
python main.py train --seeds 42 123 456 789 2026 --model logreg
```

Every training run creates `reports/data_audit.json`, `reports/data_audit.csv`,
`reports/data_audit_rows.csv`, molecular descriptors, confusion/calibration plots,
class-level and error CSVs, and an append-only `reports/model_comparison.csv`.
`experiments/` contains a unique configuration, metrics, predictions, logs, and
model for each seed. `data/manifests/` records the dataset and feature configuration.
Random pair splitting keeps both directions of the same canonical pair in the same
partition; drug and scaffold splits keep their held-out groups out of training.

---

## 5. How it works

1. **Data.** DrugBank DDI from Therapeutics Data Commons: 191,808 labelled pairs, about 1,700 drugs, each given as a SMILES string, and 86 interaction types such as "#Drug1 may increase the anticoagulant activities of #Drug2."
2. **Cleaning.** Every SMILES is canonicalised with RDKit. Invalid rows and duplicates are removed.
3. **Features.** Each drug becomes a 1024-bit Morgan fingerprint (radius 2, equivalent to ECFP4). A pair is `[fingerprint(A) | fingerprint(B)]`, 2048 numbers. Fingerprints are computed once per drug and stored as a sparse matrix, so memory stays small.
4. **Model.** Logistic Regression, Random Forest, MLP and optional XGBoost baselines predict interaction classes. MLP training selects an epoch using validation macro-F1 and restores the best validation model.
5. **Evaluation.** Accuracy, balanced accuracy, macro precision/recall/F1, weighted F1, MCC, top-1/3/5/10, macro AUROC/PR-AUC, Brier score and ECE are recorded. The held-out test is not used for model selection.
6. **Risk hint.** The Low / Moderate / High badge is a simple **keyword match** on the predicted interaction text (for example "bleeding", "QTc", "toxicity"). It is a convenience, not a clinical severity score.

### Reading your results honestly

* A **random split** is optimistic, because the same drugs appear in both training and test pairs. Report it alongside `--split drug` and `--split scaffold`.
* Fingerprint models are a strong **baseline**. Say so in the paper and compare against `--model logreg`.
* Treat the interaction labels as database annotations, not as verified clinical truth. Cite the sources below.

The confidence tiers are a simple display/abstention policy (`>=0.80`, `>=0.50`,
below `0.50` abstains), not a clinically validated cutoff. Calibration reports
describe model probabilities on the held-out split; they do not guarantee calibration
for a different population.

---

## 6. Using your own data

Any CSV or TSV works as long as it has two SMILES columns and one label column. Column names are matched case-insensitively:

| Needed | Accepted column names |
|---|---|
| Drug 1 SMILES | `Drug1`, `X1`, `Drug1_SMILES`, `SMILES1` |
| Drug 2 SMILES | `Drug2`, `X2`, `Drug2_SMILES`, `SMILES2` |
| Interaction label | `Y`, `label`, `interaction`, `interaction_type` (numbers, or text, which is converted to numbers automatically) |
| Description (optional) | `Map`, `description`, `label_text` |

```
python main.py train --source csv --csv my_pairs.csv
```

Drug **names** are not accepted in those columns. Convert them to SMILES first, for example with PubChem.

### If the automatic download fails

Some networks (college Wi-Fi, firewalls) block the download. Do this instead:

1. On any connection, open `https://dataverse.harvard.edu/api/access/datafile/4139573` in a browser. It downloads the DrugBank DDI file.
2. Save it as `data/drugbank.tab` inside this project (create the `data` folder if needed).
3. Run `python main.py train` again. It detects the file and skips the download.

---

## 7. API reference

The page uses these endpoints. You can call them from your own scripts too.

| Method and path | Purpose |
|---|---|
| `GET /api/health` | Returns `{"status": "ok"}` |
| `GET /api/info` | Model details and test metrics |
| `GET /api/drugs` | Names offered as suggestions |
| `POST /api/predict` | Body: `{"drug_a": "warfarin", "drug_b": "aspirin"}`. Returns both directions with top-5 predictions, probabilities, risk hint, SMILES and structure drawings |

```
curl -X POST http://localhost:8000/api/predict \
     -H "Content-Type: application/json" \
     -d "{\"drug_a\": \"warfarin\", \"drug_b\": \"aspirin\"}"
```

Errors come back as JSON, for example `{"error": "Could not find 'xyz'..."}` with HTTP status 400.

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognised | On Windows use `py`. On macOS/Linux use `python3`. Reinstall Python and tick "Add to PATH" if needed |
| `pip install rdkit` fails | Your Python is probably too new or too old. Install Python 3.11 or 3.12, create a fresh `venv`, and run `python -m pip install --upgrade pip` first |
| PowerShell says running scripts is disabled when you activate the venv | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again |
| `python main.py check` shows `[FAIL]` for a library | Run the `pip install` command it prints, or `pip install -U -r requirements.txt` |
| `ERROR: No trained model found` | Run `python main.py train` (or `python main.py demo`) before `serve` |
| `Could not load the model` | The model was trained with a different scikit-learn version. Run `python main.py train` again in this environment |
| Download fails | See "If the automatic download fails" in section 6 |
| "Could not find 'drugname'" on the web page | Check spelling, use the generic name (warfarin, not Coumadin), paste a SMILES string, or check your internet connection |
| Port already in use | `serve` picks the next free port automatically. Or use `--port 8123` |
| `MemoryError` or the computer slows down while training | Use `--max-samples 60000`, or `--model logreg`, and close other programs |
| Training seems slow | Lower `--epochs` (for example 8). Loss values are printed each epoch, and training stops by itself when the loss stops improving |
| Page opens but shows "Could not reach the server" | The terminal running `serve` was closed. Start it again |
| Garbled characters in the terminal | Not harmful. Output of this program is plain ASCII |

---

## 9. Extending it toward the full roadmap

This project is the strong, simple **baseline** of the roadmap: molecular fingerprints into a neural network, served in a web app. The roadmap's later stages can be added on top without changing the web app, because the app only needs an object with a `predict_proba` method and a `classes_` list:

* **Graph neural network (GAT):** build molecular graphs with RDKit and train a graph attention encoder with PyTorch Geometric.
* **Biomedical text embeddings (PubMedBERT):** embed drug descriptions with HuggingFace Transformers and concatenate them with the structure features.
* **Meta-learning (MAML):** wrap the classifier with `learn2learn` for rare interaction types.
* **More baselines for the paper:** add Random Forest and XGBoost next to the logistic regression and MLP.

Those need extra libraries (`torch`, `torch-geometric`, `transformers`, `learn2learn`) and are best added one at a time in the same virtual environment.

---

## 10. Limitations and disclaimer

* This is a **student research prototype**. Predictions can be wrong and must never be used to make decisions about medication. Always ask a doctor or pharmacist.
* The model only sees molecular structure, so it cannot account for dose, patient age, kidney or liver function, or other drugs being taken.
* The Low / Moderate / High risk hint is a keyword heuristic, not a clinical score. The higher-concern example pairs on the page are not a model-generated ranking; predictions from the synthetic demo model have no medical meaning.
* Drugs that are very different from the DrugBank drugs (for example large biologics) will be predicted poorly.

### Research artifacts and data provenance

Each run saves a manifest with the source, row/drug/class counts, feature and
fingerprint settings, and timestamp. The source release/version is intentionally
marked unspecified until you verify and record it; the code does not infer a dataset
license. Do not redistribute restricted DrugBank data or claim independent external
validation unless you have an authorized, separately documented evaluation set.
Experiments are saved locally and do not log patient information.

## 11. Data sources and citations

Cite these in your paper (check each project's own license and terms for your use):

* **DrugBank 5.0:** Wishart DS, et al. "DrugBank 5.0: a major update to the DrugBank database for 2018." *Nucleic Acids Research*, 46(D1), 2018.
* **Therapeutics Data Commons:** Huang K, et al. "Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development." *NeurIPS Datasets and Benchmarks*, 2021.
* **PubChem** (drug name lookup): https://pubchem.ncbi.nlm.nih.gov
* **RDKit:** open-source cheminformatics, https://www.rdkit.org
* **Morgan / ECFP fingerprints:** Rogers D, Hahn M. "Extended-Connectivity Fingerprints." *J. Chem. Inf. Model.*, 50(5), 2010.
