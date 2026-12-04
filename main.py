#!/usr/bin/env python3
"""Single-file entry point for the DDI research application."""

import argparse
import json
import sys

# Shared configuration and chemistry

import threading

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

MODEL_DIR = BASE_DIR / "models"

FRONTEND_DIR = BASE_DIR / "frontend"

MODEL_PATH = MODEL_DIR / "ddi_model.joblib"

DEMO_MODEL_PATH = MODEL_DIR / "ddi_demo_model.joblib"

NAME_CACHE_PATH = DATA_DIR / "name_cache.json"

DRUGBANK_FILE = DATA_DIR / "drugbank.tab"

DRUGBANK_URL = "https://dataverse.harvard.edu/api/access/datafile/4139573"

FP_BITS = 1024

FP_RADIUS = 2

USER_AGENT = "ddi-prediction-student-project/1.0"

BUILTIN_DRUGS = {
    "aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O",
    "ibuprofen": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
    "naproxen": "CC(C1=CC2=C(C=C1)C=C(C=C2)OC)C(=O)O",
    "paracetamol": "CC(=O)NC1=CC=C(O)C=C1",
    "acetaminophen": "CC(=O)NC1=CC=C(O)C=C1",
    "warfarin": "CC(=O)CC(C1=CC=CC=C1)C2=C(O)C3=CC=CC=C3OC2=O",
    "caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "metformin": "CN(C)C(=N)N=C(N)N",
    "omeprazole": "COC1=CC2=C(C=C1)N=C(N2)S(=O)CC3=NC=C(C(=C3C)OC)C",
    "diazepam": "CN1C(=O)CN=C(C2=CC=CC=C2)C3=C1C=CC(=C3)Cl",
    "fluoxetine": "CNCCC(C1=CC=CC=C1)OC2=CC=C(C=C2)C(F)(F)F",
    "clopidogrel": "COC(=O)C(C1=CC=CC=C1Cl)N2CCC3=C(C2)C=CS3",
}

_rdkit_lock = threading.Lock()

_rdkit_state: dict = {}

class DDIError(Exception):
    """A problem with a friendly message that is safe to show to the user."""

def log(msg: str = "") -> None:
    print(msg, flush=True)

def _rdkit(radius=FP_RADIUS, bits=FP_BITS):
    """Return RDKit chemistry tools and the requested Morgan generator."""
    with _rdkit_lock:
        if not _rdkit_state:
            try:
                from rdkit import Chem, RDLogger
                from rdkit.Chem import rdFingerprintGenerator
            except ImportError as exc:  # pragma: no cover
                raise DDIError(
                    "RDKit is not installed. Run:  pip install rdkit"
                ) from exc
            RDLogger.DisableLog("rdApp.*")
            _rdkit_state["Chem"] = Chem
            _rdkit_state["generators"] = {}
        key = (radius, bits)
        if key not in _rdkit_state["generators"]:
            from rdkit.Chem import rdFingerprintGenerator

            _rdkit_state["generators"][key] = rdFingerprintGenerator.GetMorganGenerator(
                radius=radius, fpSize=bits
            )
        return _rdkit_state["Chem"], _rdkit_state["generators"][key]

def canonical_smiles(smiles):
    """Return RDKit canonical SMILES, or None if the string is not a valid molecule."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    Chem, _ = _rdkit()
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(mol)

def fingerprint_matrix(smiles_list, bits=FP_BITS, radius=FP_RADIUS):
    """Sparse Morgan fingerprints using an explicit reproducible configuration."""
    import numpy as np
    from scipy import sparse

    Chem, gen = _rdkit(radius, bits)
    rows, cols = [], []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise DDIError("Invalid SMILES while building fingerprints: %r" % smi)
        on_bits = list(gen.GetFingerprint(mol).GetOnBits())
        rows.extend([i] * len(on_bits))
        cols.extend(on_bits)
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix(
        (data, (rows, cols)), shape=(len(smiles_list), bits), dtype=np.float32
    )

def pair_features(fp, idx_a, idx_b):
    """Pair feature matrix = [fingerprint(A) | fingerprint(B)]."""
    from scipy import sparse

    return sparse.hstack([fp[idx_a], fp[idx_b]], format="csr", dtype="float32")

def molecule_svg(smiles, width=320, height=240):
    """Draw a molecule as an SVG string (empty string if drawing fails)."""
    try:
        import importlib

        Chem, _ = _rdkit()
        rdMolDraw2D = importlib.import_module("rdkit.Chem.Draw.rdMolDraw2D")

        mol = Chem.MolFromSmiles(smiles)
        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
        start = svg.find("<svg")  # drop the XML declaration so it embeds cleanly in HTML
        return svg[start:] if start >= 0 else svg
    except Exception:
        return ""


# Data loading and drug resolution
import json
import os
import threading
import time
from pathlib import Path


def download_file(url, dest, min_bytes=1_000_000, retries=3):
    """Download url -> dest with retries and basic validation."""
    import requests

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            log("Downloading %s (attempt %d/%d)" % (url, attempt, retries))
            with requests.get(
                url, stream=True, timeout=60, headers={"User-Agent": USER_AGENT}
            ) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or 0)
                done, next_mark = 0, 10
                with open(tmp, "wb") as handle:
                    for chunk in resp.iter_content(chunk_size=1 << 16):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        done += len(chunk)
                        if total and done * 100 // total >= next_mark:
                            log("  %d%% (%.1f MB)" % (done * 100 // total, done / 1e6))
                            next_mark += 10
            if tmp.stat().st_size < min_bytes:
                raise DDIError("downloaded file is too small (%d bytes)" % tmp.stat().st_size)
            with open(tmp, "rb") as handle:
                head = handle.read(1024).lower()
            if b"<html" in head or b"service unavailable" in head:
                raise DDIError("server returned a web page instead of the data file")
            os.replace(tmp, dest)
            log("Saved to %s" % dest)
            return dest
        except Exception as exc:  # network errors, HTTP errors, validation errors
            last_error = exc
            log("  failed: %s" % exc)
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            time.sleep(2 * attempt)
    raise DDIError(
        "Could not download the DrugBank DDI file (%s).\n"
        "  * Check your internet connection / firewall, or\n"
        "  * Download it manually from https://tdcommons.ai/multi_pred_tasks/ddi/ and\n"
        "    save it as  %s  (then run train again), or\n"
        "  * Use your own CSV:  python main.py train --source csv --csv your_file.csv"
        % (last_error, DRUGBANK_FILE)
    )

def normalize_ddi_frame(df):
    """
    Convert a DataFrame from TDC / a user CSV into columns: drug1, drug2, label.
    Returns (frame, label_text) where label_text maps label -> description (may be {}).
    Accepted column names (case-insensitive):
      drug 1 SMILES : Drug1, X1, Drug1_SMILES, SMILES1
      drug 2 SMILES : Drug2, X2, Drug2_SMILES, SMILES2
      label         : Y, label, interaction, interaction_type
      description   : Map, description, label_text   (optional)
    """
    import pandas as pd

    cols = {str(c).strip().lower(): c for c in df.columns}

    def pick(*names):
        for name in names:
            if name in cols:
                return cols[name]
        return None

    c1 = pick("drug1", "x1", "drug1_smiles", "smiles1", "smiles_1", "drug_1", "smiles_a")
    c2 = pick("drug2", "x2", "drug2_smiles", "smiles2", "smiles_2", "drug_2", "smiles_b")
    cy = pick("y", "label", "interaction", "interaction_type", "type")
    cm = pick("map", "label_text", "description", "interaction_text")
    if c1 is None or c2 is None or cy is None:
        raise DDIError(
            "Could not find the required columns. Found: %s\n"
            "Need two SMILES columns (e.g. Drug1, Drug2) and one label column (e.g. Y)."
            % list(df.columns)
        )

    out = pd.DataFrame({"drug1": df[c1], "drug2": df[c2]})
    label_text = {}
    numeric = pd.to_numeric(df[cy], errors="coerce")
    if numeric.notna().mean() >= 0.5:
        out["label"] = numeric
        text_series = df[cm] if cm is not None else None
    else:  # labels are text descriptions -> turn them into numeric codes
        values = df[cy].astype("string")
        codes, uniques = pd.factorize(values, sort=True)
        out["label"] = [code + 1 if code >= 0 else None for code in codes]
        label_text = {i + 1: str(u) for i, u in enumerate(uniques)}
        text_series = None

    out["label"] = pd.to_numeric(out["label"], errors="coerce")

    if text_series is not None:
        tmp = pd.DataFrame({"label": numeric, "text": text_series})
        tmp = tmp[tmp["label"].notna() & tmp["text"].notna()]
        for lab, txt in zip(tmp["label"].astype(int), tmp["text"].astype(str)):
            label_text.setdefault(int(lab), txt)
    return out.reset_index(drop=True), label_text

def load_drugbank_ddi():
    """Load the DrugBank DDI table (191,808 pairs, 86 interaction types)."""
    import pandas as pd

    if not DRUGBANK_FILE.exists():
        try:
            download_file(DRUGBANK_URL, DRUGBANK_FILE)
        except DDIError as direct_error:
            # Optional fallback: PyTDC, if the user happens to have it installed.
            try:
                from tdc.multi_pred import DDI  # type: ignore

                log("Direct download failed; trying PyTDC instead...")
                frame = DDI(name="DrugBank", path=str(DATA_DIR)).get_data()
                return normalize_ddi_frame(frame)
            except Exception:
                raise direct_error
    log("Reading %s" % DRUGBANK_FILE)
    try:
        frame = pd.read_csv(DRUGBANK_FILE, sep="\t")
    except Exception as exc:
        raise DDIError(
            "Could not read %s (%s). Delete the file and run train again." % (DRUGBANK_FILE, exc)
        )
    return normalize_ddi_frame(frame)

def load_csv_ddi(path):
    import pandas as pd

    path = Path(path)
    if not path.exists():
        raise DDIError("CSV file not found: %s" % path)
    sep = "\t" if path.suffix.lower() in (".tab", ".tsv") else ","
    return normalize_ddi_frame(pd.read_csv(path, sep=sep))

def make_demo_data(seed=0):
    """
    Small SYNTHETIC dataset so the whole pipeline can be tried in about a minute.
    Labels follow a simple rule on chemical groups - they have no pharmacological meaning.
    """
    import pandas as pd
    import numpy as np

    Chem, _ = _rdkit()
    fragments = [
        "CCO", "CCN", "CC(=O)O", "c1ccccc1", "c1ccncc1", "CCCCCC", "CC(C)O", "CCCl",
        "c1ccc(O)cc1", "CC(=O)N", "CCOC(C)=O", "c1ccc(N)cc1", "C1CCCCC1", "C1CCNCC1",
        "CCS", "CC#N", "c1ccsc1", "c1ccoc1", "CC(C)(C)O", "OCCO", "NCCN", "CCBr",
        "c1ccc(F)cc1", "CC=O", "CCC(=O)O", "CCCCN", "c1ccc2ccccc2c1", "CC(C)C",
    ]
    smiles = sorted({canonical_smiles(s) for s in list(BUILTIN_DRUGS.values()) + fragments})
    aromatic = Chem.MolFromSmarts("a")
    nitrogen = Chem.MolFromSmarts("[#7]")

    def group(smi):
        mol = Chem.MolFromSmiles(smi)
        return int(mol.HasSubstructMatch(aromatic)) + 2 * int(mol.HasSubstructMatch(nitrogen))

    groups = {s: group(s) for s in smiles}
    rows = []
    for a in smiles:
        for b in smiles:
            if a != b:
                rows.append((a, b, 1 + groups[a] * 4 + groups[b]))
    np.random.default_rng(seed).shuffle(rows)
    frame = pd.DataFrame(rows, columns=["drug1", "drug2", "label"])
    label_text = {
        k: "DEMO interaction class %d (synthetic data, no real pharmacology)" % k
        for k in range(1, 17)
    }
    return frame, label_text

def prepare_dataset(frame):
    """Canonicalise SMILES, drop invalid/duplicate rows, index drugs."""
    import numpy as np
    import pandas as pd

    unique = pd.unique(pd.concat([frame["drug1"], frame["drug2"]], ignore_index=True))
    canon = {s: canonical_smiles(s) for s in unique}
    c1 = frame["drug1"].map(canon)
    c2 = frame["drug2"].map(canon)
    ok = c1.notna() & c2.notna()
    n_bad = int((~ok).sum())
    if ok.sum() == 0:
        raise DDIError(
            "No valid SMILES strings were found. Make sure the Drug1/Drug2 columns contain "
            "SMILES (e.g. CC(=O)OC1=CC=CC=C1C(=O)O), not drug names."
        )
    if n_bad:
        log("Dropped %d rows with invalid SMILES (%.2f%%)" % (n_bad, 100.0 * n_bad / len(frame)))
    clean = pd.DataFrame(
        {"a": c1[ok].values, "b": c2[ok].values, "label": frame.loc[ok, "label"].values}
    ).drop_duplicates()
    drugs = sorted(set(clean["a"]) | set(clean["b"]))
    index = {s: i for i, s in enumerate(drugs)}
    idx_a = clean["a"].map(index).to_numpy(dtype=np.int64)
    idx_b = clean["b"].map(index).to_numpy(dtype=np.int64)
    labels = clean["label"].to_numpy(dtype=np.int64)
    return drugs, idx_a, idx_b, labels

def _load_name_cache():
    try:
        with open(NAME_CACHE_PATH, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}

def _save_name_cache(cache):
    try:
        NAME_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(NAME_CACHE_PATH, "w", encoding="utf-8") as handle:
            json.dump(cache, handle, indent=1)
    except Exception:
        pass

def pubchem_smiles(name):
    """Look up a drug name on PubChem; returns a SMILES string or None."""
    import requests
    from urllib.parse import quote

    for prop in ("SMILES", "CanonicalSMILES"):
        url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/%s/property/%s/JSON" % (
            quote(name, safe=""), prop)
        try:
            resp = requests.get(url, timeout=10, headers={"User-Agent": USER_AGENT})
        except requests.RequestException:
            return None
        if resp.status_code != 200:
            continue
        try:
            props = resp.json()["PropertyTable"]["Properties"][0]
        except Exception:
            continue
        for key in ("SMILES", "CanonicalSMILES", "ConnectivitySMILES", "IsomericSMILES"):
            if props.get(key):
                return props[key]
        for key, value in props.items():
            if "SMILES" in key.upper() and value:
                return value
    return None

def looks_like_smiles(text):
    return any(ch in text for ch in "=#()[]/\\@+-0123456789") and " " not in text.strip()

def resolve_drug(query):
    """Turn a drug name (or SMILES) into {'name', 'smiles', 'source'}."""
    text = (query or "").strip()
    if not text:
        raise DDIError("Please enter a drug name or SMILES for both drugs.")
    if len(text) > 300:
        raise DDIError("Input is too long.")
    key = text.lower()

    if key in BUILTIN_DRUGS:
        return {"name": text.title(), "smiles": canonical_smiles(BUILTIN_DRUGS[key]), "source": "built-in list"}

    if looks_like_smiles(text):
        canon = canonical_smiles(text)
        if canon:
            return {"name": "Custom molecule", "smiles": canon, "source": "SMILES input"}

    with _cache_lock:
        cache = _load_name_cache()
    cached = cache.get(key)
    if cached and canonical_smiles(cached):
        return {"name": text.title(), "smiles": canonical_smiles(cached), "source": "PubChem (cached)"}

    found = pubchem_smiles(text)
    if found and canonical_smiles(found):
        with _cache_lock:
            cache = _load_name_cache()
            cache[key] = found
            _save_name_cache(cache)
        return {"name": text.title(), "smiles": canonical_smiles(found), "source": "PubChem"}

    canon = canonical_smiles(text)  # last chance: maybe a plain SMILES like "CCO"
    if canon:
        return {"name": "Custom molecule", "smiles": canon, "source": "SMILES input"}

    raise DDIError(
        "Could not find '%s'. Check the spelling, use a generic drug name (e.g. 'warfarin'), "
        "paste a SMILES string, or check your internet connection (PubChem lookup)." % text
    )
_cache_lock = threading.Lock()


# Research pipeline and evaluation

import json
import shutil
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler



DESCRIPTOR_NAMES = (
    "molecular_weight", "logp", "tpsa", "h_bond_donors", "h_bond_acceptors",
    "rotatable_bonds", "ring_count", "aromatic_ring_count", "heavy_atom_count",
    "formal_charge", "fraction_csp3",
)


class EncodedClassifier:
    """Map arbitrary integer labels to the zero-based labels XGBoost requires."""

    def __init__(self, estimator, balanced=False):
        self.estimator = estimator
        self.balanced = balanced

    def fit(self, X, y):
        from sklearn.preprocessing import LabelEncoder

        self.encoder = LabelEncoder().fit(y)
        encoded = self.encoder.transform(y)
        weights = None
        if self.balanced:
            counts = np.bincount(encoded)
            weights = len(encoded) / (len(counts) * counts[encoded])
        self.estimator.fit(X, encoded, sample_weight=weights)
        self.classes_ = self.encoder.classes_
        return self

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def audit_and_prepare(frame, label_text, report_dir):
    """Audit raw rows, standardize molecules and return deduplicated pair data."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    raw = frame.copy().reset_index(drop=True)
    raw.insert(0, "row_id", np.arange(len(raw)))
    raw["original_drug1"], raw["original_drug2"] = raw["drug1"], raw["drug2"]
    raw["label"] = pd.to_numeric(raw["label"], errors="coerce")
    missing = (
        raw[["drug1", "drug2", "label"]].isna().any(axis=1)
        | raw["drug1"].astype(str).str.strip().eq("")
        | raw["drug2"].astype(str).str.strip().eq("")
    )
    missing_drug1 = raw["drug1"].isna() | raw["drug1"].astype(str).str.strip().eq("")
    missing_drug2 = raw["drug2"].isna() | raw["drug2"].astype(str).str.strip().eq("")
    missing_label = raw["label"].isna()
    canonical_cache = {}
    for value in pd.concat([raw["drug1"], raw["drug2"]]).dropna().unique():
        canonical_cache[value] = canonical_smiles(str(value))
    raw["canonical_drug1"] = raw["drug1"].map(canonical_cache)
    raw["canonical_drug2"] = raw["drug2"].map(canonical_cache)
    invalid = ~missing & (
        raw["canonical_drug1"].isna() | raw["canonical_drug2"].isna()
    )
    valid = raw.loc[~missing & ~invalid].copy()
    valid["label"] = valid["label"].astype(int)
    exact_duplicate = valid.duplicated(["canonical_drug1", "canonical_drug2", "label"])
    directed_pairs = set(zip(valid["canonical_drug1"], valid["canonical_drug2"]))
    reverse_rows = [
        (a, b) in directed_pairs
        for a, b in zip(valid["canonical_drug2"], valid["canonical_drug1"])
    ]
    pair_labels = valid.groupby(["canonical_drug1", "canonical_drug2"])["label"].nunique()
    conflicts = int((pair_labels > 1).sum())
    labels_by_pair = valid.groupby(["canonical_drug1", "canonical_drug2"])["label"].apply(set).to_dict()
    valid["duplicate_exact"] = exact_duplicate.to_numpy()
    valid["reverse_pair_present"] = reverse_rows
    valid["row_status"] = "valid"
    valid.loc[exact_duplicate.to_numpy(), "row_status"] = "duplicate"
    raw["row_status"] = "valid"
    raw.loc[missing, "row_status"] = "missing_value"
    raw.loc[invalid, "row_status"] = "invalid_smiles"
    status_by_id = valid.set_index("row_id")["row_status"]
    raw.loc[status_by_id.index, "row_status"] = status_by_id
    clean = valid.loc[~exact_duplicate].copy().reset_index(drop=True)
    if clean.empty:
        raise DDIError("No valid, labelled drug pairs remain after the data audit.")

    alternatives = defaultdict(set)
    for canonical, original in zip(
        pd.concat([raw["canonical_drug1"], raw["canonical_drug2"]]),
        pd.concat([raw["original_drug1"], raw["original_drug2"]]),
    ):
        if pd.notna(canonical) and pd.notna(original):
            alternatives[canonical].add(str(original))
    class_counts = clean["label"].value_counts().sort_index()
    rare_count = int((class_counts < 5).sum())
    undirected = {
        tuple(sorted((a, b)))
        for a, b in zip(valid["canonical_drug1"], valid["canonical_drug2"])
    }
    directional = sum(
        (a, b) in directed_pairs and (b, a) in directed_pairs and a != b
        for a, b in undirected
    )
    reverse_different = sum(
        bool(labels_by_pair.get((a, b), set()) and labels_by_pair.get((b, a), set())
             and labels_by_pair[(a, b)] != labels_by_pair[(b, a)])
        for a, b in undirected
    )
    audit = {
        "total_rows": int(len(raw)),
        "rows_after_cleaning": int(len(clean)),
        "unique_directed_pairs": int(len(directed_pairs)),
        "unique_undirected_pairs": int(len(undirected)),
        "unique_drugs": int(len(set(clean["canonical_drug1"]) | set(clean["canonical_drug2"]))),
        "interaction_classes": int(clean["label"].nunique()),
        "missing_rows": int(missing.sum()),
        "missing_drug1": int(missing_drug1.sum()),
        "missing_drug2": int(missing_drug2.sum()),
        "missing_label": int(missing_label.sum()),
        "invalid_smiles_rows": int(invalid.sum()),
        "exact_duplicate_rows": int(exact_duplicate.sum()),
        "duplicate_canonical_pair_rows": int(len(valid) - len(directed_pairs)),
        "canonical_pair_label_conflicts": conflicts,
        "rows_with_reverse_pair": int(sum(reverse_rows)),
        "directional_pair_groups": int(directional),
        "reverse_pairs_with_different_labels": int(reverse_different),
        "reverse_pairs_with_same_labels": int(directional - reverse_different),
        "structures_with_multiple_smiles": int(sum(len(v) > 1 for v in alternatives.values())),
        "rare_classes_below_5_rows": rare_count,
        "rare_class_percent": round(100 * rare_count / max(1, len(class_counts)), 3),
        "class_frequencies": {str(int(k)): int(v) for k, v in class_counts.items()},
    }
    summary_rows = [
        {"metric": key, "value": json.dumps(value, sort_keys=True)}
        for key, value in audit.items()
    ]
    pd.DataFrame(summary_rows).to_csv(report_dir / "data_audit.csv", index=False)
    raw.to_csv(report_dir / "data_audit_rows.csv", index=False)
    with open(report_dir / "data_audit.json", "w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)

    clean = clean.drop(columns=["drug1", "drug2"]).rename(columns={
        "canonical_drug1": "drug1", "canonical_drug2": "drug2",
    })
    label_text = {int(k): str(v) for k, v in label_text.items()}
    return clean, label_text, audit, alternatives


def molecular_descriptors(smiles, aliases=None):
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

    records, values = [], []
    aliases = aliases or {}
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise DDIError("Invalid canonical SMILES while calculating descriptors: %s" % smi)
        row = [
            Descriptors.MolWt(mol), Descriptors.MolLogP(mol),
            rdMolDescriptors.CalcTPSA(mol), Lipinski.NumHDonors(mol),
            Lipinski.NumHAcceptors(mol), Lipinski.NumRotatableBonds(mol),
            rdMolDescriptors.CalcNumRings(mol), Lipinski.NumAromaticRings(mol),
            mol.GetNumHeavyAtoms(), sum(atom.GetFormalCharge() for atom in mol.GetAtoms()),
            rdMolDescriptors.CalcFractionCSP3(mol),
        ]
        values.append(row)
        records.append({
            "canonical_smiles": smi,
            "original_smiles": json.dumps(sorted(aliases.get(smi, {smi}))),
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            **dict(zip(DESCRIPTOR_NAMES, row)),
        })
    return np.asarray(values, dtype=np.float32), pd.DataFrame(records)


def pair_feature_matrix(smiles, idx_a, idx_b, bits, radius, feature_set, descriptors):
    fps = fingerprint_matrix(smiles, bits=bits, radius=radius)
    fp_a, fp_b = fps[idx_a], fps[idx_b]
    parts = [fp_a, fp_b]
    intersection = np.asarray(fp_a.multiply(fp_b).sum(axis=1)).ravel()
    union = np.asarray(fp_a.sum(axis=1)).ravel() + np.asarray(fp_b.sum(axis=1)).ravel() - intersection
    similarity = (intersection / np.maximum(union, 1)).reshape(-1, 1)
    if feature_set in ("pairwise", "all"):
        overlap = fp_a.multiply(fp_b)
        xor = fp_a + fp_b - 2 * overlap
        parts.extend((xor, overlap))
    base = sparse.hstack(parts, format="csr", dtype=np.float32)
    if feature_set in ("descriptors", "all", "pairwise"):
        da, db = descriptors[idx_a], descriptors[idx_b]
        descriptor_features = (
            np.hstack((da, db, np.abs(da - db), da + db, da * db,
                       similarity if feature_set == "all" else np.empty((len(da), 0))))
            if feature_set in ("descriptors", "all") else similarity
        )
        base = sparse.hstack(
            (base, sparse.csr_matrix(descriptor_features, dtype=np.float32)),
            format="csr",
            dtype=np.float32,
        )
    return base


def make_research_split(frame, mode, seed, fraction=0.2):
    """Split undirected pairs or molecule/scaffold groups without cross-split pairs."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    rng = np.random.default_rng(seed)
    drugs = sorted(set(frame["drug1"]) | set(frame["drug2"]))
    if mode == "random":
        groups = defaultdict(list)
        pair_keys = [
            tuple(sorted(pair))
            for pair in zip(frame["drug1"].to_numpy(), frame["drug2"].to_numpy())
        ]
        for index, key in enumerate(pair_keys):
            groups[key].append(index)
        keys = list(groups)
        rng.shuffle(keys)
        n_test = max(1, min(len(keys) - 1, round(len(keys) * fraction)))
        test_keys = set(keys[:n_test])
        test_mask = np.fromiter((key in test_keys for key in pair_keys), dtype=bool, count=len(pair_keys))
        info = {"group_count": len(keys), "test_groups": n_test, "overlap_groups": 0}
    elif mode in ("drug", "scaffold"):
        if mode == "drug":
            group_for_drug = {drug: drug for drug in drugs}
        else:
            group_for_drug = {}
            for drug in drugs:
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(
                    mol=Chem.MolFromSmiles(drug), includeChirality=True
                )
                group_for_drug[drug] = scaffold or "acyclic:" + drug
        groups = sorted(set(group_for_drug.values()))
        if len(groups) < 2:
            raise DDIError("The %s split needs at least two distinct groups." % mode)
        rng.shuffle(groups)
        n_test = max(1, min(len(groups) - 1, round(len(groups) * fraction)))
        test_groups = set(groups[:n_test])
        held_out_drugs = {drug for drug, group in group_for_drug.items() if group in test_groups}
        test_mask = frame["drug1"].isin(held_out_drugs).to_numpy() | frame["drug2"].isin(held_out_drugs).to_numpy()
        info = {
            "group_count": len(groups),
            "test_groups": n_test,
            "train_groups": len(groups) - n_test,
            "held_out_drugs": len(held_out_drugs),
            "overlap_groups": 0,
        }
    else:
        raise DDIError("Unknown split mode: %s" % mode)
    test_idx = np.flatnonzero(test_mask)
    train_idx = np.flatnonzero(~test_mask)
    if not len(test_idx) or not len(train_idx):
        raise DDIError("The %s split produced an empty train or test set." % mode)
    return train_idx, test_idx, info


def _build_model(kind, seed, epochs, class_weight, hidden_layers, alpha, learning_rate, batch_size):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import SGDClassifier
    from sklearn.neural_network import MLPClassifier

    if kind == "logreg":
        model = SGDClassifier(
            loss="log_loss", alpha=alpha, max_iter=max(epochs, 1000),
            random_state=seed, n_jobs=-1,
            class_weight="balanced" if class_weight == "balanced" else None,
        )
    elif kind == "randomforest":
        model = RandomForestClassifier(
            n_estimators=200, max_features="sqrt", n_jobs=-1,
            class_weight="balanced_subsample" if class_weight == "balanced" else None,
            random_state=seed,
        )
    elif kind == "mlp":
        model = MLPClassifier(
            hidden_layer_sizes=hidden_layers, activation="relu", solver="adam",
            batch_size=batch_size, learning_rate_init=learning_rate, alpha=alpha,
            max_iter=1, warm_start=True, random_state=seed, verbose=False,
        )
    elif kind == "xgboost":
        try:
            import importlib
            xgb_module = importlib.import_module("xgboost")
            classifier = xgb_module.XGBClassifier
        except (ImportError, AttributeError) as exc:
            raise DDIError(
                "XGBoost is optional and is not installed. Install it with "
                "'python -m pip install xgboost' before using --model xgboost."
            ) from exc
        model = EncodedClassifier(classifier(
            objective="multi:softprob", eval_metric="mlogloss",
            n_estimators=300, max_depth=6, learning_rate=0.08,
            n_jobs=-1, random_state=seed,
        ), balanced=class_weight == "balanced")
    else:
        raise DDIError("Unknown model kind: %s" % kind)
    return make_pipeline(StandardScaler(with_mean=False), model)


def _fit_model(model, kind, X_train, y_train, X_valid, y_valid, epochs, seed, class_weight):
    from copy import deepcopy
    import warnings
    from sklearn.exceptions import ConvergenceWarning

    if kind != "mlp":
        model.fit(X_train, y_train)
        return model, {"epochs_run": None, "best_validation_macro_f1": None}
    rng = np.random.default_rng(seed)
    fit_x, fit_y = X_train, y_train
    if class_weight == "balanced":
        labels, counts = np.unique(y_train, return_counts=True)
        class_weights = dict(zip(labels, 1 / counts))
        probabilities = np.array([class_weights[label] for label in y_train])
        probabilities /= probabilities.sum()
        indices = rng.choice(len(y_train), size=len(y_train), replace=True, p=probabilities)
        fit_x, fit_y = X_train[indices], y_train[indices]
    classifier = model.steps[-1][1]
    if isinstance(classifier.batch_size, int) and classifier.batch_size > len(fit_y):
        classifier.set_params(batch_size=len(fit_y))
    best_model, best_score, stale = None, -1.0, 0
    for epoch in range(max(1, epochs)):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            model.fit(fit_x, fit_y)
        prediction = model.predict(X_valid)
        score = f1_score(y_valid, prediction, average="macro", zero_division=0)
        if score > best_score:
            best_model, best_score, stale = deepcopy(model), score, 0
        else:
            stale += 1
        if stale >= 3:
            break
    return best_model, {"epochs_run": epoch + 1, "best_validation_macro_f1": float(best_score)}


def _metrics(model, X, y):
    probability = model.predict_proba(X)
    classes = model.classes_
    pred = classes[probability.argmax(axis=1)]
    top = classes[np.argsort(-probability, axis=1)]
    class_auc, class_ap = [], []
    for column, label in enumerate(classes):
        positive = y == label
        if positive.any() and (~positive).any():
            class_auc.append(roc_auc_score(positive, probability[:, column]))
            class_ap.append(average_precision_score(positive, probability[:, column]))
    confidence = probability.max(axis=1)
    correct = pred == y
    ece = 0.0
    for lower in np.linspace(0, 0.9, 10):
        upper = lower + 0.1
        selected = (confidence >= lower) & (
            confidence <= upper if upper >= 1 else confidence < upper
        )
        if selected.any():
            ece += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    class_columns = np.unique(np.concatenate((classes, y)))
    expanded = np.zeros((len(y), len(class_columns)), dtype=float)
    expanded[:, np.searchsorted(class_columns, classes)] = probability
    one_hot = np.column_stack([y == label for label in class_columns]).astype(float)
    class_labels = np.unique(np.concatenate((y, pred)))
    matrix = confusion_matrix(y, pred, labels=class_labels)
    class_support = matrix.sum(axis=1)
    recalls = np.divide(
        matrix.diagonal(), class_support, out=np.zeros(len(class_labels), dtype=float),
        where=class_support != 0,
    )
    balanced_accuracy = float(recalls[class_support > 0].mean())
    precision_recall = precision_recall_fscore_support(
        y, pred, labels=class_labels, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": balanced_accuracy,
        "macro_precision": float(precision_recall[0]),
        "macro_recall": float(precision_recall[1]),
        "macro_f1": float(f1_score(y, pred, labels=class_labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, labels=class_labels, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        **{"top%d_accuracy" % k: float((top[:, :min(k, len(classes))] == y[:, None]).any(axis=1).mean()) for k in (1, 3, 5, 10)},
        "macro_auroc": float(np.mean(class_auc)) if class_auc else None,
        "macro_pr_auc": float(np.mean(class_ap)) if class_ap else None,
        "brier_score": float(np.mean(np.sum((expanded - one_hot) ** 2, axis=1))),
        "ece": float(ece),
        "n_test": int(len(y)),
        "predicted_labels": pred,
        "probabilities": probability,
    }


def _save_analysis(report_dir, experiment_dir, frame, train_idx, test_idx, y, labels, model, metrics, split_info, scaffold_map):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    report_dir.mkdir(parents=True, exist_ok=True)
    classes = model.classes_
    pred = metrics["predicted_labels"]
    proba = metrics["probabilities"]
    all_classes = np.unique(np.concatenate((classes, y)))
    matrix = confusion_matrix(y, pred, labels=all_classes)
    fig, axis = plt.subplots(figsize=(max(6, len(all_classes) * 0.18), max(5, len(all_classes) * 0.18)))
    axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    axis.set(title="Confusion matrix", xlabel="Predicted label", ylabel="True label")
    fig.tight_layout()
    fig.savefig(report_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=all_classes, zero_division=0
    )
    pd.DataFrame({
        "label": all_classes, "precision": precision, "recall": recall,
        "f1": f1, "support": support,
    }).to_csv(report_dir / "class_performance.csv", index=False)

    confidence = proba.max(axis=1)
    correct = pred == y
    bins = np.linspace(0, 1, 11)
    bin_conf, bin_acc = [], []
    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (confidence >= lower) & (confidence < upper if upper < 1 else confidence <= upper)
        if mask.any():
            bin_conf.append(float(confidence[mask].mean()))
            bin_acc.append(float(correct[mask].mean()))
    fig, axis = plt.subplots(figsize=(5, 5))
    axis.plot([0, 1], [0, 1], "--", color="#777")
    axis.plot(bin_conf, bin_acc, marker="o", color="#147d74")
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", ylabel="Accuracy", title="Calibration curve")
    fig.tight_layout()
    fig.savefig(report_dir / "calibration_curve.png", dpi=160)
    plt.close(fig)
    with open(report_dir / "calibration_metrics.json", "w", encoding="utf-8") as handle:
        json.dump({"brier_score": metrics["brier_score"], "ece": metrics["ece"]}, handle, indent=2)

    train_drugs = set(frame.iloc[train_idx]["drug1"]) | set(frame.iloc[train_idx]["drug2"])
    train_classes = Counter(frame.iloc[train_idx]["label"])
    errors = []
    test_frame = frame.iloc[test_idx].reset_index(drop=True)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fingerprints = {
        smi: generator.GetFingerprint(Chem.MolFromSmiles(smi))
        for smi in set(test_frame["drug1"]) | set(test_frame["drug2"])
    }
    for i, (true_label, predicted_label) in enumerate(zip(y, pred)):
        if true_label == predicted_label:
            continue
        row = test_frame.iloc[i]
        rank = np.argsort(-proba[i])[:5]
        errors.append({
            "drug_a": row["original_drug1"], "drug_b": row["original_drug2"],
            "canonical_a": row["drug1"], "canonical_b": row["drug2"],
            "true_interaction": labels.get(int(true_label), str(true_label)),
            "predicted_interaction": labels.get(int(predicted_label), str(predicted_label)),
            "confidence": float(proba[i].max()),
            "top5": json.dumps([
                {"label": int(classes[j]), "probability": float(proba[i, j])}
                for j in rank
            ]),
            "true_class_train_frequency": int(train_classes[true_label]),
            "both_drugs_seen_in_training": row["drug1"] in train_drugs and row["drug2"] in train_drugs,
            "scaffold_a": scaffold_map.get(row["drug1"], ""),
            "scaffold_b": scaffold_map.get(row["drug2"], ""),
            "within_pair_tanimoto": float(DataStructs.TanimotoSimilarity(
                fingerprints[row["drug1"]], fingerprints[row["drug2"]]
            )),
            "scaffold_split": split_info,
        })
    pd.DataFrame(errors, columns=[
        "drug_a", "drug_b", "canonical_a", "canonical_b", "true_interaction",
        "predicted_interaction", "confidence", "top5",
        "true_class_train_frequency", "both_drugs_seen_in_training",
        "scaffold_a", "scaffold_b", "within_pair_tanimoto", "scaffold_split",
    ]).sort_values("confidence", ascending=False).to_csv(report_dir / "top_errors.csv", index=False)
    pd.DataFrame({
        "drug_a": test_frame["original_drug1"],
        "drug_b": test_frame["original_drug2"],
        "true_label": y,
        "predicted_label": pred,
        "confidence": confidence,
        "top5": [json.dumps([int(v) for v in row[:5]]) for row in np.argsort(-proba, axis=1)],
    }).to_csv(experiment_dir / "predictions.csv", index=False)
    run_reports = experiment_dir / "reports"
    run_reports.mkdir(exist_ok=True)
    for name in (
        "confusion_matrix.png", "class_performance.csv", "top_errors.csv",
        "calibration_curve.png", "calibration_metrics.json",
    ):
        shutil.copy2(report_dir / name, run_reports / name)


def research_train_pipeline(
    source="auto", csv=None, model_kind="mlp", split="random", max_samples=0,
    epochs=15, seed=42, model_path=None, feature_set="morgan",
    fp_bits=1024, fp_radius=2, class_weight="none", hidden_layers=(512, 256),
    alpha=1e-5, learning_rate=1e-3, batch_size=256, seeds=None, tune=False,
    dataset_version=None, dataset_license=None, dataset_url=None,
):
    import joblib
    from importlib import metadata as package_metadata
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    started = time.time()
    seeds = list(seeds or [seed])
    if not seeds:
        raise DDIError("At least one random seed is required.")
    if epochs < 1 or max_samples < 0 or alpha <= 0 or learning_rate <= 0 or batch_size < 1:
        raise DDIError("Epochs, batch size, alpha, and learning rate must be positive; max-samples cannot be negative.")
    if feature_set not in ("morgan", "descriptors", "pairwise", "all"):
        raise DDIError("Unknown feature representation: %s" % feature_set)
    if tune and model_kind != "mlp":
        raise DDIError("Validation hyperparameter search is currently supported for --model mlp only.")
    if source == "auto":
        source = "csv" if csv else "drugbank"
    if source == "demo":
        frame, label_text = make_demo_data(seed)
        source_name, default_path = "DEMO (synthetic)", DEMO_MODEL_PATH
    elif source == "csv":
        if not csv:
            raise DDIError("--source csv needs --csv path/to/file.csv")
        frame, label_text = load_csv_ddi(csv)
        source_name, default_path = "CSV: %s" % Path(csv).name, MODEL_PATH
    elif source == "drugbank":
        frame, label_text = load_drugbank_ddi()
        source_name, default_path = "DrugBank DDI (via Therapeutics Data Commons)", MODEL_PATH
    else:
        raise DDIError("Unknown source: %s" % source)

    reports = Path(MODEL_DIR).parent / "reports"
    clean, label_text, audit, aliases = audit_and_prepare(frame, label_text, reports)
    log(
        "Data audit: %d rows; %d missing, %d invalid SMILES, %d duplicate rows removed; %d canonical drugs, %d classes"
        % (
            audit["total_rows"], audit["missing_rows"], audit["invalid_smiles_rows"],
            audit["exact_duplicate_rows"], audit["unique_drugs"], audit["interaction_classes"],
        )
    )
    drugs = sorted(set(clean["drug1"]) | set(clean["drug2"]))
    index = {smiles: i for i, smiles in enumerate(drugs)}
    idx_a = clean["drug1"].map(lambda smiles: index[smiles]).to_numpy()
    idx_b = clean["drug2"].map(lambda smiles: index[smiles]).to_numpy()
    labels = clean["label"].to_numpy(dtype=np.int64)
    descriptors, descriptor_frame = molecular_descriptors(drugs, aliases)
    descriptor_frame.to_csv(reports / "molecular_descriptors.csv", index=False)
    X = pair_feature_matrix(drugs, idx_a, idx_b, fp_bits, fp_radius, feature_set, descriptors)
    for folder in ("raw", "processed", "manifests"):
        (DATA_DIR / folder).mkdir(parents=True, exist_ok=True)
    clean[[
        "row_id", "original_drug1", "original_drug2", "drug1", "drug2", "label"
    ]].to_csv(DATA_DIR / "processed" / "canonical_ddi_pairs.csv", index=False)
    with open(DATA_DIR / "manifests" / "dataset_manifest.json", "w", encoding="utf-8") as handle:
        json.dump({
            "source": source_name,
            "version": dataset_version or "unspecified; record source release before publication",
            "license": dataset_license or "User must verify authorization and redistribution rights for this dataset.",
            "source_url": dataset_url or (
                "https://tdcommons.ai/multi_pred_tasks/ddi/" if source == "drugbank" else None
            ),
            "source_file": str(DRUGBANK_FILE if source == "drugbank" else csv or "synthetic demo"),
            "rows": audit["rows_after_cleaning"], "drugs": len(drugs),
            "classes": audit["interaction_classes"], "preprocessing_version": "2",
            "fingerprint": {"bits": fp_bits, "radius": fp_radius},
            "model": model_kind, "features": feature_set, "split": split,
            "class_weight": class_weight, "seeds": seeds,
            "training": {
                "epochs": epochs, "hidden_layers": hidden_layers,
                "alpha": alpha, "learning_rate": learning_rate, "batch_size": batch_size,
            },
            "software": {
                package: package_metadata.version(package)
                for package in ("numpy", "pandas", "scipy", "scikit-learn", "rdkit", "matplotlib")
            },
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, handle, indent=2)

    comparison_path = reports / "model_comparison.csv"
    run_summaries, final_model, final_meta = [], None, None
    scaffold_map = {
        drug: MurckoScaffold.MurckoScaffoldSmiles(
            mol=Chem.MolFromSmiles(drug), includeChirality=True
        ) or "acyclic:" + drug for drug in drugs
    }
    for run_seed in seeds:
        train_idx, test_idx, split_info = make_research_split(clean, split, run_seed)
        if max_samples and max_samples < len(train_idx):
            rng = np.random.default_rng(run_seed)
            train_idx = np.sort(rng.choice(train_idx, size=max_samples, replace=False))
        train_frame = clean.iloc[train_idx].reset_index(drop=True)
        fit_local, valid_local, _ = make_research_split(
            train_frame, "random", run_seed, fraction=0.1
        )
        fit_idx, valid_idx = train_idx[fit_local], train_idx[valid_local]
        if not len(fit_idx):
            raise DDIError("Not enough training pairs to create a validation partition.")
        X_fit, X_valid, X_test = X[fit_idx], X[valid_idx], X[test_idx]
        y_fit, y_valid, y_test = labels[fit_idx], labels[valid_idx], labels[test_idx]
        log("Training %s; seed=%d; split=%s; features=%s" % (model_kind, run_seed, split, feature_set))
        candidates = [(hidden_layers, learning_rate, alpha)]
        if tune and model_kind == "mlp":
            candidates = [
                (hidden_layers, learning_rate / 2, alpha),
                (hidden_layers, learning_rate, alpha),
                (hidden_layers, learning_rate * 2, alpha),
                ((256, 128), learning_rate, alpha),
                (hidden_layers, learning_rate, alpha / 10),
                (hidden_layers, learning_rate, alpha * 10),
            ]
        best_score, model, fit_info, selected = -1.0, None, {}, None
        for layers, rate, regularization in candidates:
            candidate = _build_model(
                model_kind, run_seed, epochs, class_weight,
                layers, regularization, rate, batch_size,
            )
            fitted, info = _fit_model(
                candidate, model_kind, X_fit, y_fit, X_valid, y_valid,
                epochs, run_seed, class_weight,
            )
            score = info.get("best_validation_macro_f1")
            if score is None:
                score = f1_score(y_valid, fitted.predict(X_valid), average="macro", zero_division=0)
            if score > best_score:
                model, fit_info, best_score = fitted, info, score
                selected = {"hidden_layers": layers, "learning_rate": rate, "alpha": regularization}
        metrics = _metrics(model, X_test, y_test)
        display_metrics = {key: value for key, value in metrics.items()
                           if not key.startswith("predicted_") and key != "probabilities"}
        log(json.dumps(display_metrics, indent=2))
        experiment_id = "exp_%s_%s_%s_seed%d_%s" % (
            time.strftime("%Y%m%d_%H%M%S"), model_kind, split, run_seed, uuid.uuid4().hex[:6]
        )
        experiment_dir = Path(MODEL_DIR).parent / "experiments" / experiment_id
        experiment_dir.mkdir(parents=True, exist_ok=False)
        metadata = {
            "source": source_name, "demo": source == "demo", "model_kind": model_kind,
            "split": split, "seed": run_seed, "features": feature_set,
            "dataset_version": dataset_version or "unspecified",
            "dataset_license": dataset_license or "not recorded",
            "dataset_url": dataset_url,
            "class_weight": class_weight, "epochs": epochs, **fit_info,
            "tuning": selected,
            "n_pairs": int(len(clean)), "n_train": int(len(fit_idx)),
            "n_validation": int(len(valid_idx)), "n_test": int(len(test_idx)),
            "n_drugs": len(drugs), "n_classes": len(np.unique(labels)),
            "fp_bits": fp_bits, "fp_radius": fp_radius, "split_info": split_info,
            "metrics": display_metrics, "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(experiment_dir / "config.json", "w", encoding="utf-8") as handle:
            json.dump({
                "model": model_kind, "features": feature_set, "split": split,
                "seed": run_seed, "fingerprint": {"bits": fp_bits, "radius": fp_radius},
                "class_weight": class_weight, "epochs": epochs,
                "hidden_layers": hidden_layers, "alpha": alpha,
                "learning_rate": learning_rate, "batch_size": batch_size, "tune": tune,
                "selected_parameters": selected,
            }, handle, indent=2)
        with open(experiment_dir / "metrics.json", "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        joblib.dump(model, experiment_dir / "model.joblib", compress=3)
        (experiment_dir / "logs.txt").write_text(
            "seed=%d\nsplit=%s\nvalidation_macro_f1=%.6f\n" % (run_seed, split, best_score),
            encoding="utf-8",
        )
        _save_analysis(reports, experiment_dir, clean, fit_idx, test_idx, y_test,
                       label_text, model, metrics, split_info, scaffold_map)
        run_summaries.append({"model": model_kind, "features": feature_set, "split": split,
                              "seed": run_seed, **display_metrics})
        final_model, final_meta = model, metadata

    results = pd.DataFrame(run_summaries)
    if comparison_path.exists():
        results = pd.concat((pd.read_csv(comparison_path), results), ignore_index=True, sort=False)
    results.to_csv(comparison_path, index=False)
    numeric = results.select_dtypes(include="number").drop(columns=["seed"], errors="ignore")
    final_meta["repeated_seed_summary"] = {
        column: {"mean": float(numeric[column].mean()),
                 "std": float(numeric[column].std(ddof=1)) if len(numeric) > 1 else 0.0}
        for column in numeric.columns
    }
    final_meta["dataset_audit"] = audit
    final_meta["train_seconds"] = round(time.time() - started, 1)
    final_meta["confidence_policy"] = {
        "high": ">=0.80", "medium": ">=0.50 and <0.80",
        "low": "<0.50 (abstain)", "clinical_use": False,
    }
    final_meta["versions"] = {
        package: package_metadata.version(package)
        for package in ("numpy", "pandas", "scipy", "scikit-learn", "rdkit", "flask", "joblib", "matplotlib")
    }
    final_meta["python"] = __import__("sys").version.split()[0]
    save_path = Path(model_path) if model_path else default_path
    save_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {"model": final_model, "label_text": label_text, "meta": final_meta}
    joblib.dump(bundle, save_path, compress=3)
    with open(save_path.with_suffix(".metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(final_meta, handle, indent=2)
    log("Saved model and research reports to %s" % save_path)
    return save_path


# Prediction and confidence reporting
import threading
from pathlib import Path


HIGH_RISK_WORDS = (
    "serotonin syndrome", "qtc", "bleeding", "hemorrhag", "cardiotox", "nephrotox",
    "hepatotox", "neurotox", "ototox", "myopathy", "rhabdomyolysis", "hypotensi",
    "hyperkal", "hypoglyc", "respiratory depress", "cns depress", "central nervous system depress",
    "arrhythm", "thrombo", "toxicity", "adverse effects", "seizure",
)
MODERATE_WORDS = ("increase", "decrease", "risk", "severity", "reduce", "enhance", "activit", "concentration")

def risk_hint(text):
    """Very rough keyword heuristic (NOT clinical advice)."""
    lowered = (text or "").lower()
    if any(word in lowered for word in HIGH_RISK_WORDS):
        return "high"
    if any(word in lowered for word in MODERATE_WORDS):
        return "moderate"
    return "low"
class Predictor:
    """Loads a trained bundle and answers pair queries."""

    def __init__(self, model_path):
        import joblib

        model_path = Path(model_path)
        if not model_path.exists():
            raise DDIError(
                "No trained model found at %s.\n"
                "Run  python main.py train  (real data) or  python main.py demo  (quick demo) first."
                % model_path
            )
        try:
            bundle = joblib.load(model_path)
        except Exception as exc:
            raise DDIError(
                "Could not load the model (%s).\nThis usually means the model was trained with a "
                "different scikit-learn version. Re-run  python main.py train  in this environment."
                % exc
            )
        self.model = bundle["model"]
        self.label_text = bundle.get("label_text", {})
        self.meta = bundle.get("meta", {})
        self.model_path = model_path
        self._lock = threading.Lock()

    def describe(self, label, name_a, name_b):
        text = self.label_text.get(int(label)) or ("Interaction type %d" % int(label))
        return text.replace("#Drug1", name_a).replace("#Drug2", name_b)

    def _direction(self, proba_row, name_a, name_b):
        import numpy as np

        classes = self.model.classes_
        order = np.argsort(-proba_row)[:5]
        top = [
            {
                "label": int(classes[j]),
                "text": self.describe(classes[j], name_a, name_b),
                "probability": float(proba_row[j]),
            }
            for j in order
        ]
        best = top[0]
        confidence = best["probability"]
        uncertainty = "high" if confidence >= 0.8 else "medium" if confidence >= 0.5 else "low"
        return {
            "label": best["label"],
            "text": best["text"],
            "confidence": confidence,
            "confidence_level": uncertainty,
            "abstain": uncertainty == "low",
            "risk": risk_hint(best["text"]),
            "top": top,
        }

    def predict_smiles(self, smiles_a, smiles_b, name_a="Drug A", name_b="Drug B"):

        smiles = [smiles_a, smiles_b]
        bits = int(self.meta.get("fp_bits", FP_BITS))
        radius = int(self.meta.get("fp_radius", FP_RADIUS))
        feature_set = self.meta.get("features", "morgan")
        descriptors, _ = molecular_descriptors(smiles)
        X = pair_feature_matrix(
            smiles, [0, 1], [1, 0], bits, radius, feature_set, descriptors
        )
        with self._lock:
            proba = self.model.predict_proba(X)
        return {
            "forward": self._direction(proba[0], name_a, name_b),
            "reverse": self._direction(proba[1], name_b, name_a),
        }

    def predict_names(self, query_a, query_b):
        drug_a, drug_b = resolve_drug(query_a), resolve_drug(query_b)
        result = self.predict_smiles(drug_a["smiles"], drug_b["smiles"], drug_a["name"], drug_b["name"])
        for drug in (drug_a, drug_b):
            drug["svg"] = molecule_svg(drug["smiles"])
        result["drug_a"], result["drug_b"] = drug_a, drug_b
        result["model"] = self.public_info()
        return result

    def public_info(self):
        meta = self.meta
        return {
            "source": meta.get("source"),
            "demo": bool(meta.get("demo")),
            "model_kind": meta.get("model_kind"),
            "split": meta.get("split"),
            "n_pairs": meta.get("n_pairs"),
            "n_drugs": meta.get("n_drugs"),
            "n_classes": meta.get("n_classes"),
            "trained_at": meta.get("trained_at"),
            "metrics": meta.get("metrics", {}),
            "features": meta.get("features", "morgan"),
            "split_info": meta.get("split_info", {}),
            "repeated_seed_summary": meta.get("repeated_seed_summary", {}),
            "confidence_policy": meta.get("confidence_policy", {
                "low": "<0.50 (abstain)", "clinical_use": False,
            }),
        }
def pick_model_path(explicit=None):
    if explicit:
        return Path(explicit)
    if MODEL_PATH.exists():
        return MODEL_PATH
    if DEMO_MODEL_PATH.exists():
        return DEMO_MODEL_PATH
    return MODEL_PATH


# Web API and server
import socket
import threading


def create_app(predictor):
    from flask import Flask, jsonify, request, send_from_directory
    from werkzeug.exceptions import HTTPException

    app = Flask(__name__, static_folder=None)

    @app.get("/")
    def index():
        if not (FRONTEND_DIR / "index.html").exists():
            return "frontend/index.html is missing.", 500
        return send_from_directory(str(FRONTEND_DIR), "index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/api/info")
    def info():
        return jsonify(predictor.public_info())

    @app.get("/api/drugs")
    def drugs():
        names = sorted({name.title() for name in BUILTIN_DRUGS})
        cached = sorted({name.title() for name in _load_name_cache()})
        return jsonify({"drugs": sorted(set(names) | set(cached))})

    @app.post("/api/predict")
    def predict():
        payload = request.get_json(silent=True) or {}
        try:
            result = predictor.predict_names(
                str(payload.get("drug_a", "")), str(payload.get("drug_b", ""))
            )
        except DDIError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(result)

    @app.errorhandler(Exception)
    def on_error(exc):
        if isinstance(exc, HTTPException):
            return jsonify({"error": exc.description}), exc.code
        app.logger.exception("Unhandled error")
        return jsonify({"error": "Internal error: %s" % exc}), 500

    return app

def find_free_port(host, preferred):
    for port in range(preferred, preferred + 25):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    raise DDIError("No free port found near %d. Use --port to choose another." % preferred)

def serve(host="127.0.0.1", port=8000, model_path=None, open_browser=False):
    predictor = Predictor(pick_model_path(model_path))
    app = create_app(predictor)
    port = find_free_port(host, port)
    url = "http://%s:%d" % ("localhost" if host in ("127.0.0.1", "0.0.0.0") else host, port)
    log("")
    log("Model     : %s (%s)" % (predictor.model_path.name, predictor.meta.get("source")))
    if predictor.meta.get("demo"):
        log("WARNING   : this is the DEMO model (synthetic data) - predictions are not real.")
    log("Web app   : %s" % url)
    log("Press Ctrl+C to stop.")
    if open_browser:
        import webbrowser

        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)


# Training entry point

def train_pipeline(
    source="auto", csv=None, model_kind="mlp", split="random", max_samples=0,
    epochs=15, seed=42, model_path=None, feature_set="morgan",
    fp_bits=1024, fp_radius=2, class_weight="none", hidden_layers=(512, 256),
    alpha=1e-5, learning_rate=1e-3, batch_size=256, seeds=None, tune=False,
    dataset_version=None, dataset_license=None, dataset_url=None,
):
    """Run an audited, reproducible training/evaluation experiment."""

    return research_train_pipeline(
        source=source, csv=csv, model_kind=model_kind, split=split,
        max_samples=max_samples, epochs=epochs, seed=seed, model_path=model_path,
        feature_set=feature_set, fp_bits=fp_bits, fp_radius=fp_radius,
        class_weight=class_weight, hidden_layers=hidden_layers, alpha=alpha,
        learning_rate=learning_rate, batch_size=batch_size, seeds=seeds, tune=tune,
        dataset_version=dataset_version, dataset_license=dataset_license,
        dataset_url=dataset_url,
    )


# Command-line interface
def check_environment():
    """Print a pass/fail report. Returns True if everything required is OK."""
    from importlib import metadata

    ok = True
    log("DDI Prediction - environment check")
    log("-" * 60)
    py = sys.version_info
    py_ok = (3, 9) <= (py.major, py.minor) <= (3, 13)
    log("[%s] Python %d.%d.%d  (supported: 3.9 - 3.13, recommended 3.10 / 3.11 / 3.12)"
        % ("OK" if py_ok else "WARN", py.major, py.minor, py.micro))

    required = [
        ("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"),
        ("scikit-learn", "sklearn"), ("rdkit", "rdkit"), ("flask", "flask"),
        ("joblib", "joblib"), ("requests", "requests"), ("matplotlib", "matplotlib"),
    ]
    import importlib

    for dist, module in required:
        try:
            importlib.import_module(module)
            log("[OK]   %-13s %s" % (dist, metadata.version(dist)))
        except Exception as exc:
            ok = False
            log("[FAIL] %-13s not usable (%s)  ->  pip install %s" % (dist, type(exc).__name__, dist))

    if ok:
        try:
            smi = canonical_smiles("CC(=O)OC1=CC=CC=C1C(=O)O")
            fp = fingerprint_matrix([smi])
            assert fp.nnz > 0
            log("[OK]   RDKit fingerprint test passed")
        except Exception as exc:
            ok = False
            log("[FAIL] RDKit fingerprint test failed: %s" % exc)

    for folder in (DATA_DIR, MODEL_DIR):
        try:
            folder.mkdir(parents=True, exist_ok=True)
            probe = folder / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            log("[OK]   folder writable: %s" % folder)
        except Exception as exc:
            ok = False
            log("[FAIL] cannot write to %s (%s)" % (folder, exc))

    if (FRONTEND_DIR / "index.html").exists():
        log("[OK]   frontend/index.html found")
    else:
        ok = False
        log("[FAIL] frontend/index.html is missing")

    try:
        import requests

        for label, url in (("PubChem (name lookup)", "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/aspirin/cids/TXT"),
                           ("Harvard Dataverse (DrugBank data)", "https://dataverse.harvard.edu")):
            try:
                code = requests.get(url, timeout=8, headers={"User-Agent": USER_AGENT}).status_code
                log("[%s] internet: %s (HTTP %d)" % ("OK" if code < 400 else "WARN", label, code))
            except requests.RequestException as exc:
                log("[WARN] internet: %s unreachable (%s). Needed only for 'train' and name lookup."
                    % (label, type(exc).__name__))
    except ImportError:
        pass

    for path, label in ((MODEL_PATH, "trained model"), (DEMO_MODEL_PATH, "demo model")):
        log("[%s] %s: %s" % ("OK" if path.exists() else "--", label, path))
    log("-" * 60)
    log("RESULT: %s" % ("everything required is ready." if ok else "fix the [FAIL] items above, then run check again."))
    return ok

def build_parser():
    parser = argparse.ArgumentParser(
        prog="main.py", description="Drug-Drug Interaction (DDI) prediction: train, serve, predict."
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("check", help="verify the environment (libraries, folders, internet)")

    train = sub.add_parser("train", help="train a model")
    train.add_argument("--source", choices=["auto", "drugbank", "csv", "demo"], default="auto",
                       help="data source (default: auto = DrugBank download, or --csv if given)")
    train.add_argument("--csv", help="your own CSV/TSV with SMILES columns and a label column")
    train.add_argument("--model", dest="model_kind",
                       choices=["mlp", "logreg", "randomforest", "xgboost"], default="mlp",
                       help="classifier; xgboost is optional and requires the xgboost package")
    train.add_argument("--split", choices=["random", "drug", "scaffold"], default="random",
                       help="group-safe random, unseen-drug, or unseen-scaffold test split")
    train.add_argument("--features", choices=["morgan", "descriptors", "pairwise", "all"],
                       default="morgan", help="molecular and pairwise feature representation")
    train.add_argument("--fp-bits", type=int, choices=[1024, 2048], default=1024)
    train.add_argument("--fp-radius", type=int, choices=[2, 3], default=2)
    train.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    train.add_argument("--max-samples", type=int, default=0,
                       help="use only N training pairs (quick test, e.g. 20000)")
    train.add_argument("--epochs", type=int, default=15, help="training epochs (default 15)")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--seeds", type=int, nargs="+", help="repeat the experiment with these seeds")
    train.add_argument("--hidden-layers", type=parse_hidden_layers, default=(512, 256))
    train.add_argument("--alpha", type=float, default=1e-5, help="L2 regularization strength")
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--tune", action="store_true",
                       help="small validation-only MLP parameter search; does not use the test set")
    train.add_argument("--model-path", help="where to save the model")
    train.add_argument("--dataset-version", help="record the source dataset release/version")
    train.add_argument("--dataset-license", help="record your data license or terms reference")
    train.add_argument("--dataset-url", help="record the exact dataset source URL")

    srv = sub.add_parser("serve", help="start the web app")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    srv.add_argument("--model-path")
    srv.add_argument("--open", action="store_true", help="open the browser automatically")

    pred = sub.add_parser("predict", help="predict one pair from the terminal")
    pred.add_argument("--a", required=True, help="drug A name or SMILES")
    pred.add_argument("--b", required=True, help="drug B name or SMILES")
    pred.add_argument("--model-path")

    demo = sub.add_parser("demo", help="train on synthetic data (about a minute) and open the web app")
    demo.add_argument("--host", default="127.0.0.1")
    demo.add_argument("--port", type=int, default=8000)
    demo.add_argument("--open", action="store_true")
    return parser


def parse_hidden_layers(value):
    try:
        layers = tuple(int(part) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use comma-separated positive sizes, e.g. 512,256") from exc
    if not layers or any(size < 1 for size in layers):
        raise argparse.ArgumentTypeError("hidden layer sizes must be positive integers")
    return layers


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    try:
        if args.command == "check":
            return 0 if check_environment() else 1
        if args.command == "train":
            train_pipeline(
                source=args.source, csv=args.csv, model_kind=args.model_kind,
                split=args.split, max_samples=args.max_samples, epochs=args.epochs,
                seed=args.seed, model_path=args.model_path, feature_set=args.features,
                fp_bits=args.fp_bits, fp_radius=args.fp_radius,
                class_weight=args.class_weight, hidden_layers=args.hidden_layers,
                alpha=args.alpha, learning_rate=args.learning_rate,
                batch_size=args.batch_size, seeds=args.seeds, tune=args.tune,
                dataset_version=args.dataset_version, dataset_license=args.dataset_license,
                dataset_url=args.dataset_url,
            )
            log("\nNext step:  python main.py serve")
            return 0
        if args.command == "serve":
            serve(args.host, args.port, args.model_path, args.open)
            return 0
        if args.command == "predict":
            predictor = Predictor(pick_model_path(args.model_path))
            result = predictor.predict_names(args.a, args.b)
            for key in ("drug_a", "drug_b"):
                result[key].pop("svg", None)
            log(json.dumps(result, indent=2))
            return 0
        if args.command == "demo":
            path = train_pipeline("demo", epochs=60, model_kind="mlp")
            serve(args.host, args.port, str(path), args.open)
            return 0
    except DDIError as exc:
        print("\nERROR: %s" % exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    return 0

if __name__ == "__main__":
    sys.exit(main())
