import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate = load("gate_norm_train", HERE / "train_gate.py")


class GateNormTest(unittest.TestCase):
    def test_hardcoded_splits_are_14_unique_matches(self):
        all_matches = [m for split in ("train", "val", "test") for m in gate.SPLITS[split]]
        self.assertEqual({k: len(v) for k, v in gate.SPLITS.items()},
                         {"train": 9, "val": 3, "test": 2})
        self.assertEqual(len(set(all_matches)), 14)
        self.assertEqual(tuple(all_matches), gate.USABLE_MATCHES)

    def test_sample_indices_caps_at_four_and_unique(self):
        self.assertEqual(gate.sample_indices(0), [])
        self.assertEqual(gate.sample_indices(1), [0])
        self.assertEqual(gate.sample_indices(5), [0, 1, 3, 4])
        self.assertEqual(gate.sample_indices(6), [0, 2, 3, 5])
        for n in range(1, 20):
            indices = gate.sample_indices(n)
            self.assertLessEqual(len(indices), 4)
            self.assertEqual(len(set(indices)), len(indices))
            self.assertEqual(indices, sorted(indices))
            self.assertEqual((indices[0], indices[-1]), (0, n - 1))

    def test_normalize_batch_per_image_per_channel(self):
        raw = torch.randint(0, 256, (3, 3, 16, 16), dtype=torch.uint8).float() / 255.0
        out = gate.normalize_batch(raw)
        self.assertEqual(out.shape, raw.shape)
        mean = out.mean(dim=(-2, -1))
        self.assertTrue(torch.allclose(mean, torch.zeros_like(mean), atol=1e-4))
        std_in = raw.var(dim=(-2, -1), unbiased=False).sqrt()
        std_out = out.std(dim=(-2, -1), unbiased=False)
        self.assertTrue(torch.allclose(std_out, std_in / (std_in + 1e-3), atol=1e-4))
        const = torch.full((1, 3, 8, 8), 0.4)
        self.assertTrue(torch.allclose(gate.normalize_batch(const), torch.zeros_like(const), atol=1e-4))
        # Per-channel, not global: a channel offset cancels independently.
        shifted = raw.clone()
        shifted[:, 1] += 0.2
        self.assertTrue(torch.allclose(gate.normalize_batch(shifted)[:, 1],
                                       gate.normalize_batch(raw)[:, 1], atol=1e-5))

    def test_augment_and_normalize_is_deterministic_and_normalized(self):
        images = torch.randint(0, 256, (4, 8, 8, 3), dtype=torch.uint8)
        torch.manual_seed(17)
        first = gate.augment_and_normalize(images)
        torch.manual_seed(17)
        second = gate.augment_and_normalize(images)
        self.assertEqual(tuple(first.shape), (4, 3, 8, 8))
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.isfinite(first).all())
        mean = first.mean(dim=(-2, -1))
        self.assertTrue(torch.allclose(mean, torch.zeros_like(mean), atol=1e-4))

    def test_plan_rows_cleans_groups_caps_and_keeps_rm_separate(self):
        def row(match, half, frame, camera, replay, second=None):
            return {
                "match": match, "half": half, "dir": f"{match}__{half}",
                "frame": str(frame), "second": str(frame if second is None else second),
                "camera_angle": camera, "replay": replay,
            }

        rows = [row("T", "1", i, "Main camera center", "real-time") for i in range(6)]
        rows += [row("T", "1", 6 + i, "Close-up player or field referee", "real-time")
                 for i in range(3)]
        rows += [row("T", "1", 9, "", ""), row("T", "1", 10, "", "")]
        rows += [row("T", "1", 11 + i, "Main camera left", "replay") for i in range(2)]
        rows += [row("T", "1", 13 + i, "Main camera right", "other") for i in range(2)]
        rows += [row("T", "2", 0, "Main camera right", "real-time")]
        rows += [row("V", "1", i, "Main camera center", "real-time") for i in range(2)]
        rows += [row("X", "1", i, "Main camera center", "real-time") for i in range(3)]
        rows += [row("MISSING", "1", 0, "Main camera center", "real-time")]
        rows += [
            row("RM", gate.RM_HALF, 599, "Main camera center", "real-time", second=599),
            row("RM", gate.RM_HALF, 600, "Main camera center", "real-time", second=600),
            row("RM", gate.RM_HALF, 700, "", "", second=700),
            row("RM", gate.RM_HALF, 899, "Other", "other", second=899),
            row("RM", gate.RM_HALF, 900, "Main camera center", "real-time", second=900),
            row("RM", "2_720p.mkv", 600, "Main camera center", "real-time", second=600),
        ]
        rows.reverse()
        plans, rm_rows, missed = gate.plan_rows(
            rows, {"T": "train", "V": "val", "X": "test"},
            usable=("T", "V", "MISSING"), rm_match="RM")

        self.assertEqual([entry["label"] for entry in plans["train"]],
                         [1, 1, 1, 1, 0, 0, 0, 0, 0, 1])
        shots = [entry["shot"] for entry in plans["train"]]
        self.assertEqual(len(shots), 10)
        self.assertEqual(len(set(shots[:4])), 1)
        self.assertEqual(len(set(shots)), 4)
        self.assertEqual([entry["label"] for entry in plans["val"]], [1, 1])
        self.assertEqual(plans["test"], [])
        self.assertEqual(missed, ["MISSING"])
        self.assertTrue(set(shots).isdisjoint({e["shot"] for e in plans["val"]}))
        self.assertEqual(sorted(int(r["second"]) for r in rm_rows), [600, 700, 899])

    def test_auc_ties_single_class_and_shot_metrics(self):
        self.assertAlmostEqual(gate.auc([0.1, 0.9, 0.8, 0.2], [0, 1, 1, 0]), 1.0)
        self.assertAlmostEqual(gate.auc([0.5, 0.5], [0, 1]), 0.5)
        self.assertTrue(np.isnan(gate.auc([0.1, 0.2], [1, 1])))
        scores = np.array([0.1, 0.9, 0.8, 0.2])
        labels = np.array([0, 1, 0, 1], np.float32)
        shots = np.array([0, 1, 0, 1], np.int32)
        self.assertAlmostEqual(gate.metrics(scores, labels)["auc"], 0.75)
        shot = gate.metrics(scores, labels, shots)
        self.assertAlmostEqual(shot["auc"], 1.0)
        self.assertEqual(shot["shot_count"], 2)
        with self.assertRaises(ValueError):
            gate.metrics(scores[:2], labels)

    def test_threshold_metrics_and_rm_labels(self):
        table = gate.threshold_metrics([0.2, 0.6, 0.8, 0.05], [1, 1, 0, 0], (0.1, 0.5))
        low, high = table["0.1"], table["0.5"]
        self.assertAlmostEqual(low["precision"], 2 / 3)
        self.assertAlmostEqual(low["recall"], 1.0)
        self.assertAlmostEqual(low["f1"], 0.8)
        self.assertEqual(high["tp"], 1)
        self.assertEqual(high["fp"], 1)
        self.assertAlmostEqual(high["precision"], 0.5)
        self.assertAlmostEqual(high["recall"], 0.5)

        seconds = np.arange(600, 900)
        labels = gate.rm_labels(seconds)
        self.assertEqual(labels.shape, (300,))
        self.assertEqual(int(labels.sum()), 228)
        self.assertEqual(int((1 - labels).sum()), 72)
        picked = gate.rm_labels([600, 631, 632, 635, 636, 899]).tolist()
        self.assertEqual(picked, [1.0, 1.0, 0.0, 0.0, 1.0, 1.0])

    def test_augmentation_spec_matches_implementation_order(self):
        spec = gate.AUGMENTATION_SPEC
        self.assertEqual(spec["horizontal_flip"], 0.5)
        self.assertEqual(spec["random_grayscale_luminance"], 0.3)
        self.assertEqual(spec["random_gamma"]["probability"], 0.7)
        self.assertEqual(spec["random_gamma"]["range"], [0.4, 2.2])
        self.assertEqual(spec["random_exposure_gain"]["probability"], 0.5)
        self.assertEqual(spec["random_exposure_gain"]["range"], [0.5, 1.8])
        self.assertEqual(spec["random_per_channel_gamma"]["probability"], 0.3)
        self.assertEqual(spec["random_per_channel_gamma"]["range"], [0.6, 1.7])
        self.assertEqual(spec["random_channel_permutation"], 0.2)
        self.assertEqual(spec["gaussian_noise_std"], 0.02)
        self.assertEqual(spec["gaussian_noise_probability"], 0.3)
        order = spec["order"]
        markers = ["horizontal_flip", "random_grayscale_luminance", "random_gamma",
                   "random_exposure_gain", "random_per_channel_gamma",
                   "random_channel_permutation", "gaussian_noise"]
        positions = [order.index(marker) for marker in markers]
        self.assertEqual(positions, sorted(positions))

    def test_photo_augmentation_changes_pixels_deterministically(self):
        images = torch.randint(0, 256, (64, 8, 8, 3), dtype=torch.uint8)
        torch.manual_seed(17)
        first = gate.augment_and_normalize(images)
        torch.manual_seed(17)
        second = gate.augment_and_normalize(images)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.isfinite(first).all())
        mean = first.mean(dim=(-2, -1))
        self.assertTrue(torch.allclose(mean, torch.zeros_like(mean), atol=1e-4))
        plain = gate.normalize_batch(images.permute(0, 3, 1, 2).float() / 255.0)
        # Strong effective augmentation visibly alters most samples.
        changed = (first - plain).abs().mean(dim=(1, 2, 3)) > 0.05
        self.assertGreater(int(changed.sum()), 40)

    def test_laliga_oversampling_weights_and_deterministic_sampling(self):
        matches = np.array([
            "spain_laliga__a", "spain_laliga__b", "england_epl__c", "england_epl__d",
        ])
        weights = gate.train_row_weights(matches)
        self.assertEqual(weights.tolist(), [2.0, 2.0, 1.0, 1.0])
        torch.manual_seed(17)
        gen_a = torch.Generator().manual_seed(17)
        gen_b = torch.Generator().manual_seed(17)
        idx_a = gate.sample_train_indices(weights, 8, gen_a)
        idx_b = gate.sample_train_indices(weights, 8, gen_b)
        self.assertTrue(torch.equal(idx_a, idx_b))
        self.assertEqual(tuple(idx_a.shape), (8,))

        big = np.array(["spain_laliga__a"] * 30 + ["england_epl__c"] * 30)
        w = gate.train_row_weights(big)
        gen = torch.Generator().manual_seed(17)
        idx = gate.sample_train_indices(w, 60000, gen)
        laliga_fraction = float((idx < 30).float().mean())
        self.assertAlmostEqual(laliga_fraction, 2.0 / 3.0, delta=0.02)

    def test_per_match_test_metrics_at_fixed_threshold(self):
        scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.6, 0.1, 0.55])
        labels = np.array([1, 1, 0, 1, 0, 0, 0, 1], np.float32)
        shots = np.array([10, 10, 11, 12, 12, 12, 13, 13], np.int32)
        matches = np.array(["A", "A", "A", "A", "A", "B", "B", "B"])
        overall, per_match = gate.test_metrics_at_threshold(
            scores, labels, shots, matches, threshold=0.4)
        # Shots: 10 -> mean 0.85 label 1; 11 -> 0.7 label 0; 12 -> mean 0.35 label 1;
        # 13 -> mean 0.325 label 1.
        self.assertEqual(overall["shot_count"], 4)
        self.assertEqual((overall["tp"], overall["fp"], overall["fn"]), (1, 1, 2))
        self.assertAlmostEqual(overall["precision"], 0.5)
        self.assertAlmostEqual(overall["recall"], 1 / 3)
        self.assertEqual(set(per_match), {"A", "B"})
        a = per_match["A"]
        self.assertEqual((a["tp"], a["fp"], a["fn"], a["shot_count"]), (1, 1, 1, 3))
        self.assertAlmostEqual(a["f1"], 0.5)
        b = per_match["B"]
        self.assertEqual((b["tp"], b["fp"], b["fn"], b["shot_count"]), (0, 0, 1, 1))
        self.assertEqual((b["precision"], b["recall"], b["f1"]), (0.0, 0.0, 0.0))
        self.assertEqual(set(a), {"precision", "recall", "f1", "tp", "fp", "fn", "shot_count"})
        with self.assertRaises(ValueError):
            gate.test_metrics_at_threshold(scores[:2], labels, shots, matches)


if __name__ == "__main__":
    unittest.main()
