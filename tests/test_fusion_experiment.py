"""Thí nghiệm nhỏ trên dữ liệu giả. Không đọc tệp ADNI của dự án."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Fusion experiments require PyTorch.") from exc

from deepsurv_mlp.fusion.inputs import CLINICAL, MRI
from scripts.modeling import run_attention_ablation as ablation
from scripts.modeling import run_attention_analysis as analysis
from scripts.modeling import run_attention_test as heldout
from scripts.modeling import run_embedding_sensitivity as sensitivity
from scripts.modeling import run_final_attention as final
from scripts.modeling import run_fusion_experiment as exp
from scripts.modeling import run_regularized_attention as regularized


class FusionExperimentTest(unittest.TestCase):
    def test_known_survival_scores_and_follow_up_guard(self):
        train = SimpleNamespace(time=np.array([8., 24., 48.]), event=np.ones(3))
        risk = np.array([3., 2., 1.])
        perfect = (train.time[:, None] > exp.GRID).astype(float)
        scores = exp.score_predictions(train, train, risk, perfect)
        self.assertEqual(scores.pop("c_index"), 1)
        np.testing.assert_allclose(list(scores.values()), 0)
        flat = exp.score_predictions(train, train, risk, np.full_like(perfect, .5))
        self.assertAlmostEqual(flat["ibs_0_36m"], .25)
        train.time[-1] = 35
        with self.assertRaisesRegex(ValueError, "follow-up"):
            exp.score_predictions(train, train, risk, perfect)

    def test_fold_means_and_paired_differences(self):
        rows = []
        for model, offset in [("clinical", 0), ("early", .1)]:
            for fold, seed_values in [(1, (.5, .7)), (2, (.8, .8))]:
                for seed, value in enumerate(seed_values):
                    rows.append(dict(model=model, fold=fold, seed=seed,
                                     **{k: value + offset for k in exp.SCORES}))
        folds, seeds, summary = exp.summarize_runs(pd.DataFrame(rows))
        self.assertEqual((len(folds), len(seeds), len(summary)), (4, 4, 2))
        early = summary.set_index("model").loc["early"]
        self.assertAlmostEqual(early.c_index, .8)
        self.assertAlmostEqual(early.c_index_fold_sd, np.std([.7, .9], ddof=1))
        self.assertAlmostEqual(early.c_index_vs_clinical, .1)

    def test_weight_summary(self):
        stats = exp.summarize_weights(np.array([[.25, .75], [.55, .45]]))
        self.assertAlmostEqual(stats["mri_mean"], .6)
        self.assertEqual(stats["fraction_mri_over_half"], .5)
        with self.assertRaises(ValueError):
            exp.summarize_weights(np.array([[.5, .6]]))

    def _inputs(self, root, broken_test=False):
        rng = np.random.default_rng(9)
        columns = CLINICAL + MRI
        df = pd.DataFrame(rng.normal(size=(16, len(columns))), columns=columns)
        df["RID"] = [f"private-{i}" for i in range(len(df))]
        df["time"] = [8., 16., 26., 48.] * 4
        df["event"] = [1, 0, 1, 0] * 4
        if broken_test:
            df.loc[15, MRI[0]] = np.nan
        df.to_csv(root / "cohort.csv", index=False)
        split = df[["RID", "event"]].copy()
        split["fold"] = 1
        split["role"] = ["train"] * 8 + ["validation"] * 4 + ["test"] * 4
        split.to_csv(root / "manifest.csv", index=False)
        return ["--cohort", str(root / "cohort.csv"), "--manifest", str(root / "manifest.csv"),
                "--out", str(root), "--folds", "1", "--seeds", "2", "--max-epochs", "2"]

    def test_final_attention_matches_selected_step10_settings(self):
        config = final.load_config()
        self.assertEqual(config["folds"], [1, 2, 3, 4, 5])
        self.assertEqual(config["seeds"], [0, 1, 2, 3, 4])
        self.assertEqual(config["n_components"], 5)
        expected = dict(exp.TRAINING, fusion="residual", embedding_dim=8, hidden=[8],
                        device="cpu", max_epochs=500, patience=25, grad_clip=5.0,
                        batch_norm=False, attention_lambda=0.1, modality_dropout=0.2)
        self.assertEqual(config["model"], expected)

    def test_final_attention_replays_validation_without_test(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            self._inputs(root, broken_test=True)
            config = final.load_config()
            config.update(folds=[1], seeds=[0, 1])
            config["model"]["max_epochs"] = 2
            runs = final.run_validation(config, cohort=root / "cohort.csv",
                                        manifest=root / "manifest.csv")
            self.assertEqual(runs.seed.tolist(), [0, 1])
            self.assertEqual(runs.n_eval.tolist(), [4, 4])
            self.assertTrue(runs.evaluation.eq("validation").all())
            self.assertTrue(runs.best_epoch.between(1, 2).all())
            self.assertTrue(np.isfinite(runs[exp.SCORES]).all().all())
            self.assertNotIn("RID", runs)
            runs.iloc[::-1].to_csv(root / "runs.csv", index=False, float_format="%.10g")
            reference = pd.read_csv(root / "runs.csv")
            final.verify_runs(runs, reference)
            with self.assertRaises(AssertionError):
                final.verify_runs(runs, reference.iloc[:1])
            with self.assertRaises(ValueError):
                final.verify_runs(runs, pd.concat([reference, reference]))
            reference["c_index"] = reference["c_index"].astype(float)
            reference.loc[0, "c_index"] -= 0.01
            with self.assertRaises(AssertionError):
                final.verify_runs(runs, reference)

    def test_test_partition_rejects_missing_and_repeated_people(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.csv"
            df = pd.DataFrame({"RID": ["a", "b", "a", "b"], "fold": [1, 1, 2, 2],
                               "role": ["test", "train", "train", "test"]})
            df.to_csv(path, index=False)
            heldout.check_test_partition(path, [1, 2])
            for role in (["test", "train", "train", "train"], ["test", "train", "test", "test"]):
                df.assign(role=role).to_csv(path, index=False)
                with self.assertRaisesRegex(ValueError, "exactly once"):
                    heldout.check_test_partition(path, [1, 2])

    def test_final_test_uses_frozen_model_and_paired_controls(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            self._inputs(root)
            cohort, manifest = root / "cohort.csv", root / "manifest.csv"
            df = pd.read_csv(cohort)
            df = pd.concat([df, df.iloc[:4]], ignore_index=True)
            df["RID"] = [f"private-{i}" for i in df.index]
            df.to_csv(cohort, index=False)
            splits = []
            for i in range(5):
                roles = np.full(20, "train", dtype=object)
                roles[df.index // 4 == i] = "test"
                roles[df.index // 4 == (i + 1) % 5] = "validation"
                splits.append(df[["RID", "event"]].assign(fold=i + 1, role=roles))
            pd.concat(splits).to_csv(manifest, index=False)
            locked = final.load_config()
            locked["model"]["max_epochs"] = 2
            with patch.object(heldout, "load_config", return_value=locked):
                out = heldout.run_test(root / "out", cohort=cohort, manifest=manifest)
                with self.assertRaises(FileExistsError):
                    heldout.run_test(out, cohort=cohort, manifest=manifest)
            cfg = json.loads((out / "config.json").read_text())
            self.assertEqual((cfg["evaluation"], cfg["n_unique_evaluated"]), ("test", 20))
            opts = cfg["training_by_model"]
            self.assertEqual(dict(opts["residual"], fusion="residual"), locked["model"])
            self.assertEqual(opts["early"], dict(opts["residual"], attention_lambda=0.,
                                                 modality_dropout=0.))
            self.assertEqual(opts["clinical"], opts["mri"])
            self.assertNotIn("embedding_dim", opts["mri"])
            runs = pd.read_csv(out / "metrics_per_run.csv")
            self.assertEqual(len(runs), 100)
            self.assertTrue(runs.evaluation.eq("test").all())
            self.assertEqual(set(runs.model), {"clinical", "mri", "early", "residual"})
            self.assertTrue(runs.epochs.eq(2).all())
            self.assertTrue(runs.n_eval.eq(4).all())
            self.assertTrue(runs.events_eval.eq(2).all())
            paired = pd.read_csv(out / "paired_summary.csv").set_index("reference")
            means = runs.groupby("model").c_index.mean()
            self.assertEqual(set(paired.index), {"clinical", "mri", "early"})
            for ref in paired.index:
                self.assertAlmostEqual(paired.loc[ref, "delta_c_index"], means.residual - means[ref])
            self.assertTrue((out / "performance.png").is_file())
            self.assertIn("Residual Attention", (out / "REPORT.md").read_text(encoding="utf-8"))
            for file in out.iterdir():
                self.assertNotIn(b"private-", file.read_bytes())

    def test_paired_ablation_matches_fold_and_seed_not_row_order(self):
        rows = []
        for fold in [1, 2]:
            for seed in [0, 1]:
                for method in ablation.NAMES:
                    x = .2 * fold + .03 * seed
                    row = dict(model=method, fold=fold, seed=seed, **dict.fromkeys(exp.SCORES, x))
                    if method == "attention":
                        row["c_index"] += .1 if fold == 1 else -.05
                        row["ibs_0_36m"] -= .01
                    rows.append(row)
        runs = pd.DataFrame(rows).sample(frac=1, random_state=3)
        deltas = ablation.paired_deltas(runs)
        _, summary = ablation.summarize_pairs(deltas)
        row = summary.set_index(["model", "reference"]).loc[("attention", "global_weighted")]
        self.assertAlmostEqual(row.delta_c_index, .025)
        self.assertAlmostEqual(row.delta_ibs_0_36m, -.01)
        self.assertEqual(row.c_index_wins, 1)
        self.assertEqual(row.ibs_0_36m_wins, 2)
        with self.assertRaises(ValueError):
            ablation.paired_deltas(runs.iloc[1:])
        with self.assertRaises(ValueError):
            ablation.paired_deltas(pd.concat([runs, runs.iloc[:1]]))

    def test_ablation_uses_validation_only_with_balanced_controls(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            args = ablation.parse_args(self._inputs(Path(tmp), broken_test=True))
            out = ablation.run_ablation(args)
            runs = pd.read_csv(out / "metrics_per_run.csv")
            self.assertEqual(set(runs.model), set(ablation.NAMES))
            self.assertTrue((runs.evaluation == "validation").all())
            self.assertEqual(len(runs), 10)
            w = pd.read_csv(out / "fusion_weights.csv")
            self.assertEqual(len(w), 8)
            self.assertTrue((w.loc[w.model == "mean", "mri_mean"] == .5).all())
            self.assertTrue((w.loc[w.model == "global_weighted", "mri_sd"] == 0).all())
            self.assertEqual(len(pd.read_csv(out / "paired_deltas.csv")), 2 * len(ablation.PAIRS))
            self.assertTrue((out / "attention_deltas.png").is_file())
            for file in out.iterdir():
                self.assertNotIn(b"private-", file.read_bytes())
            args.evaluate = "test"
            with self.assertRaisesRegex(ValueError, "validation only"):
                ablation.run_ablation(args)

    def test_extended_ablation_compares_both_variants_on_validation(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            args = ablation.parse_args(self._inputs(Path(tmp), broken_test=True) + ["--extended"])
            out = ablation.run_ablation(args)
            runs = pd.read_csv(out / "metrics_per_run.csv")
            self.assertEqual(set(runs.model), {*ablation.NAMES, "additive", "residual"})
            self.assertTrue((runs.evaluation == "validation").all())
            self.assertEqual(len(runs), 14)
            w = pd.read_csv(out / "fusion_weights.csv")
            self.assertEqual(set(w.model), set(runs.model) - {"early"})
            self.assertEqual(len(w), 12)
            paired = pd.read_csv(out / "paired_deltas.csv")
            self.assertEqual(len(paired), 2 * len(ablation.EXTENDED_PAIRS))
            scores = runs.pivot(index="seed", columns="model", values="c_index")
            for method, ref in [("additive", "attention"), ("residual", "early")]:
                delta = paired[(paired.model == method) & (paired.reference == ref)]
                np.testing.assert_allclose(delta.sort_values("seed").delta_c_index,
                                           scores[method] - scores[ref], atol=1e-9)
            report = (out / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("Additive Attention", report)
            self.assertIn("Residual Attention", report)
            self.assertTrue((out / "attention_deltas.png").is_file())

    def test_attention_analysis_is_paired_and_validation_only(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            args = analysis.parse_args(self._inputs(Path(tmp), broken_test=True))
            out = analysis.run_analysis(args)
            cfg = json.loads((out / "config.json").read_text())
            self.assertEqual(cfg["evaluation"], "validation")
            self.assertEqual(cfg["n_fits"], 6)
            self.assertEqual(cfg["n_unique_evaluated"], 4)
            runs = pd.read_csv(out / "metrics_per_run.csv")
            self.assertEqual(set(runs.model), {"attention", "additive", "residual"})
            self.assertTrue((runs.evaluation == "validation").all())
            changes = pd.read_csv(out / "interventions_per_run.csv")
            self.assertEqual(len(changes), 18)
            self.assertEqual(set(changes.condition), {"uniform", "mask_mri", "mask_clinical"})
            paired = changes.merge(runs, on=["model", "fold", "seed"], suffixes=("", "_full"),
                                   validate="many_to_one")
            np.testing.assert_allclose(paired.c_index_drop, paired.c_index_full - paired.c_index,
                                       atol=1e-9)
            np.testing.assert_allclose(paired.ibs_increase, paired.ibs_0_36m - paired.ibs_0_36m_full,
                                       atol=1e-9)
            self.assertEqual(len(pd.read_csv(out / "seed_pairs.csv")), 3)
            self.assertEqual(len(pd.read_csv(out / "stability_by_fold.csv")), 3)
            self.assertEqual(len(pd.read_csv(out / "metrics_by_fold.csv")), 3)
            self.assertEqual(len(pd.read_csv(out / "interventions_by_fold.csv")), 9)
            self.assertEqual(len(pd.read_csv(out / "summary.csv")), 3)
            for name in ["weight_distribution", "seed_stability", "interventions"]:
                self.assertTrue((out / f"{name}.png").read_bytes().startswith(b"\x89PNG"))
            self.assertTrue((out / "REPORT.md").is_file())
            for file in out.iterdir():
                self.assertNotIn(b"private-", file.read_bytes())
            with self.assertRaises(FileExistsError):
                analysis.run_analysis(args)
            args.seeds = 1
            with self.assertRaisesRegex(ValueError, "two seeds"):
                analysis.run_analysis(args)
            args.evaluate = "test"
            with self.assertRaisesRegex(ValueError, "validation only"):
                analysis.run_analysis(args)

    def test_regularization_reuses_step8_and_pairs_all_four_settings(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            params = self._inputs(Path(tmp), broken_test=True)
            args = regularized.parse_args(params + ["--run-name", "step9"])
            out = regularized.run_experiment(args)
            config = json.loads((out / "config.json").read_text())
            self.assertEqual(config["n_fits"], 24)
            self.assertEqual(config["evaluation"], "validation")
            self.assertEqual(config["variants"]["combined"], {"attention_lambda": .1, "modality_dropout": .2})
            runs = pd.read_csv(out / "metrics_per_run.csv")
            self.assertTrue((runs.evaluation == "validation").all())
            self.assertEqual(len(runs.drop_duplicates(["model", "fold", "seed", "variant"])), 24)
            self.assertEqual(len(pd.read_csv(out / "paired_by_fold.csv")), 9)
            self.assertEqual(len(pd.read_csv(out / "seed_pairs.csv")), 12)
            self.assertEqual(len(pd.read_csv(out / "interventions_per_run.csv")), 72)
            _, old = analysis.collect_analysis(analysis.parse_args(params + ["--run-name", "step8"]))
            control = runs.loc[runs.variant == "control"].drop(columns="variant")
            pd.testing.assert_frame_equal(control, old["metrics_per_run"], check_dtype=False, atol=1e-8)
            for path in out.iterdir():
                self.assertNotIn(b"private-", path.read_bytes())
            self.assertTrue((out / "changes.png").is_file())
            self.assertTrue((out / "REPORT.md").is_file())
            with self.assertRaises(FileExistsError):
                regularized.run_experiment(args)
            args.evaluate = "test"
            with self.assertRaisesRegex(ValueError, "validation only"):
                regularized.run_experiment(args)

    def test_embedding_sensitivity_uses_the_same_folds_and_seeds(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            args = sensitivity.parse_args(self._inputs(Path(tmp), broken_test=True))
            out = sensitivity.run_sensitivity(args)
            cfg = json.loads((out / "config.json").read_text())
            self.assertEqual(cfg["evaluation"], "validation")
            self.assertEqual(cfg["training"]["attention_lambda"], .1)
            self.assertEqual(cfg["training"]["modality_dropout"], .2)
            self.assertEqual(cfg["embedding_dims"], [4, 8, 16])
            self.assertEqual(cfg["n_fits"], 6)
            runs = pd.read_csv(out / "metrics_per_run.csv")
            self.assertEqual(set(runs.width), {4, 8, 16})
            self.assertTrue((runs.evaluation == "validation").all())
            self.assertEqual(len(pd.read_csv(out / "seed_pairs.csv")), 3)
            delta = pd.read_csv(out / "paired_per_run.csv")
            self.assertTrue((delta.loc[delta.width == 8, "delta_c_index"] == 0).all())
            for f in out.iterdir():
                self.assertNotIn(b"private-", f.read_bytes())
            with self.assertRaises(FileExistsError):
                sensitivity.run_sensitivity(args)
            args.evaluate = "test"
            with self.assertRaisesRegex(ValueError, "validation"):
                sensitivity.run_sensitivity(args)

    def test_width_deltas_follow_the_keys_and_reject_incomplete_pairs(self):
        rows, stability = [], []
        for fold in (1, 2):
            for width in (4, 8, 16):
                stability.append(dict(fold=fold, width=width, mean_person_sd=.01 * width,
                                      rho_weight=.03 * width + .02 * fold))
                for seed in (0, 1):
                    x = .2 * fold + .05 * seed + .01 * width
                    rows.append(dict(fold=fold, width=width, seed=seed, **dict.fromkeys(exp.SCORES, x)))
        frame = pd.DataFrame(rows).sample(frac=1, random_state=4)
        stats = pd.DataFrame(stability).sample(frac=1, random_state=5)
        paired, folds, summary = sensitivity.summarize(frame, stats)
        np.testing.assert_allclose(paired.delta_c_index, (paired.width - 8) * .01, atol=1e-10)
        np.testing.assert_allclose(folds.delta_rho_weight, (folds.width - 8) * .03, atol=1e-10)
        self.assertEqual(summary.set_index("width").loc[16, "c_higher_folds"], 2)
        for bad in (frame.iloc[1:], pd.concat([frame, frame.iloc[:1]])):
            with self.assertRaises(ValueError):
                sensitivity.summarize(bad, stats)
        with self.assertRaises(ValueError):
            sensitivity.summarize(frame, stats.iloc[1:])

    def test_validation_artifacts_are_aggregate_only_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            args = exp.parse_args(self._inputs(Path(tmp), broken_test=True))
            out = exp.run_experiment(args)
            cfg = json.loads((out / "config.json").read_text())
            self.assertEqual(cfg["evaluation"], "validation")
            self.assertEqual(cfg["n_fits"], 10)
            self.assertEqual(cfg["n_unique_evaluated"], 4)
            results = pd.read_csv(out / "metrics_per_run.csv")
            self.assertEqual(len(results.drop_duplicates(["model", "fold", "seed"])), 10)
            self.assertEqual(len(pd.read_csv(out / "fusion_weights.csv")), 4)
            self.assertEqual(len(pd.read_csv(out / "learning_curves.csv")), 20)
            for name in ["performance", "fusion_weights", "learning_curves"]:
                self.assertTrue((out / f"{name}.png").read_bytes().startswith(b"\x89PNG"))
            for file in out.iterdir():
                self.assertNotIn(b"private-", file.read_bytes())
            with self.assertRaises(FileExistsError):
                exp.run_experiment(args)

    def test_changing_evaluation_target_does_not_change_training(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(exp, "write_report"):
            args = self._inputs(Path(tmp))
            runs = []
            for role in ["validation", "test"]:
                out = exp.run_experiment(exp.parse_args(args + ["--evaluate", role, "--run-name", role]))
                runs.append(pd.read_csv(out / "learning_curves.csv"))
                metrics = pd.read_csv(out / "metrics_per_run.csv")
                self.assertTrue((metrics.evaluation == role).all())
            pd.testing.assert_frame_equal(*runs)


if __name__ == "__main__":
    unittest.main()
