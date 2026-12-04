import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

import main

research = main
make_demo_data = main.make_demo_data
Predictor = main.Predictor
create_app = main.create_app


class ResearchPipelineTests(unittest.TestCase):
    def test_cli_passes_research_options_to_training(self):
        with patch("main.train_pipeline") as train:
            status = main.main([
                "train", "--source", "demo", "--model", "randomforest",
                "--split", "scaffold", "--features", "all", "--fp-bits", "2048",
                "--fp-radius", "3", "--seeds", "42", "123",
                "--hidden-layers", "128,64", "--dataset-version", "test-release",
            ])
        self.assertEqual(status, 0)
        self.assertEqual(train.call_args.kwargs["model_kind"], "randomforest")
        self.assertEqual(train.call_args.kwargs["split"], "scaffold")
        self.assertEqual(train.call_args.kwargs["fp_bits"], 2048)
        self.assertEqual(train.call_args.kwargs["seeds"], [42, 123])
        self.assertEqual(train.call_args.kwargs["dataset_version"], "test-release")

    def test_audit_tracks_missing_invalid_duplicate_and_reverse_rows(self):
        frame = pd.DataFrame([
            ("CCO", "CCN", 1),
            ("OCC", "CCN", 1),
            ("CCN", "CCO", 2),
            ("not-a-smiles", "CCO", 1),
            (None, "CCO", 1),
            ("CCO", "CCN", None),
        ], columns=["drug1", "drug2", "label"])
        with tempfile.TemporaryDirectory() as temporary:
            clean, _, audit, _ = research.audit_and_prepare(frame, {}, temporary)
            self.assertEqual(audit["total_rows"], 6)
            self.assertEqual(audit["missing_rows"], 2)
            self.assertEqual(audit["invalid_smiles_rows"], 1)
            self.assertEqual(audit["exact_duplicate_rows"], 1)
            self.assertEqual(audit["rows_with_reverse_pair"], 3)
            self.assertEqual(len(clean), 2)
            self.assertTrue((Path(temporary) / "data_audit.json").exists())

    def test_feature_representations_have_expected_shapes(self):
        drugs = ["CCO", "CCN"]
        descriptors, _ = research.molecular_descriptors(drugs)
        expected = {
            "morgan": 2 * 1024,
            "descriptors": 2 * 1024 + 5 * len(research.DESCRIPTOR_NAMES),
            "pairwise": 4 * 1024 + 1,
            "all": 4 * 1024 + 5 * len(research.DESCRIPTOR_NAMES) + 1,
        }
        for feature_set, columns in expected.items():
            matrix = research.pair_feature_matrix(
                drugs, np.array([0]), np.array([1]), 1024, 2,
                feature_set, descriptors,
            )
            self.assertEqual(matrix.shape, (1, columns), feature_set)

    def test_group_splits_prevent_pair_drug_and_scaffold_leakage(self):
        frame, label_text = make_demo_data()
        with tempfile.TemporaryDirectory() as temporary:
            clean, _, _, _ = research.audit_and_prepare(frame, label_text, temporary)
        for mode in ("random", "drug", "scaffold"):
            train, test, split_info = research.make_research_split(clean, mode, 11)
            self.assertTrue(len(train) and len(test), mode)
            self.assertEqual(split_info["overlap_groups"], 0)
            if mode == "random":
                train_pairs = {
                    tuple(sorted(pair)) for pair in zip(
                        clean.iloc[train]["drug1"], clean.iloc[train]["drug2"]
                    )
                }
                test_pairs = {
                    tuple(sorted(pair)) for pair in zip(
                        clean.iloc[test]["drug1"], clean.iloc[test]["drug2"]
                    )
                }
                self.assertFalse(train_pairs & test_pairs)
            if mode == "drug":
                train_drugs = set(clean.iloc[train]["drug1"]) | set(clean.iloc[train]["drug2"])
                test_pairs = zip(clean.iloc[test]["drug1"], clean.iloc[test]["drug2"])
                self.assertTrue(all(a not in train_drugs or b not in train_drugs for a, b in test_pairs))
            if mode == "scaffold":
                from rdkit import Chem
                from rdkit.Chem.Scaffolds import MurckoScaffold

                def scaffold(drug):
                    return MurckoScaffold.MurckoScaffoldSmiles(
                        mol=Chem.MolFromSmiles(drug), includeChirality=True
                    ) or "acyclic:" + drug

                train_groups = {scaffold(drug) for drug in (
                    set(clean.iloc[train]["drug1"]) | set(clean.iloc[train]["drug2"])
                )}
                test_pairs = zip(clean.iloc[test]["drug1"], clean.iloc[test]["drug2"])
                self.assertTrue(all(
                    scaffold(a) not in train_groups or scaffold(b) not in train_groups
                    for a, b in test_pairs
                ))

    def test_mlp_validation_stopping_and_random_forest_fit(self):
        rng = np.random.default_rng(5)
        X = csr_matrix(rng.normal(size=(120, 20)).astype(np.float32))
        y = np.tile(np.array([0, 1, 2]), 40)
        mlp = research._build_model("mlp", 5, 3, "none", (16,), 1e-5, 1e-3, 32)
        fitted, info = research._fit_model(
            mlp, "mlp", X[:90], y[:90], X[90:], y[90:], 3, 5, "none"
        )
        self.assertIn(info["epochs_run"], (1, 2, 3))
        self.assertEqual(fitted.predict_proba(X[90:]).shape, (30, 3))
        forest = research._build_model("randomforest", 5, 3, "balanced", (16,), 1e-5, 1e-3, 32)
        forest.fit(X[:90], y[:90])
        self.assertEqual(forest.predict_proba(X[90:]).shape, (30, 3))

    def test_training_saves_reports_and_prediction_uses_training_features(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            research.MODEL_DIR = root / "models"
            research.DATA_DIR = root / "data"
            model_path = root / "research_model.joblib"
            saved_path = research.research_train_pipeline(
                source="demo", model_kind="logreg", split="scaffold",
                max_samples=600, epochs=2, seed=19, model_path=model_path,
                feature_set="all", class_weight="balanced", seeds=[19],
            )
            reports = root / "reports"
            for name in (
                "data_audit.json", "data_audit.csv", "data_audit_rows.csv",
                "molecular_descriptors.csv", "confusion_matrix.png",
                "class_performance.csv", "top_errors.csv",
                "calibration_curve.png", "calibration_metrics.json",
                "model_comparison.csv",
            ):
                self.assertTrue((reports / name).exists(), name)
            self.assertTrue((root / "experiments").exists())
            audit = json.loads((reports / "data_audit.json").read_text(encoding="utf-8"))
            self.assertGreater(audit["total_rows"], 0)
            predictor = Predictor(saved_path)
            result = predictor.predict_names("warfarin", "aspirin")
            self.assertIn(result["forward"]["confidence_level"], ("high", "medium", "low"))
            self.assertIn("abstain", result["forward"])
            self.assertTrue(result["reverse"]["top"])
            client = create_app(predictor).test_client()
            page = client.get("/")
            self.assertEqual(page.status_code, 200)
            page.close()
            self.assertEqual(client.get("/api/info").status_code, 200)
            self.assertEqual(client.post(
                "/api/predict", json={"drug_a": "warfarin", "drug_b": "aspirin"}
            ).status_code, 200)


if __name__ == "__main__":
    unittest.main()
