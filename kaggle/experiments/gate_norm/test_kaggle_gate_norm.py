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


if __name__ == "__main__":
    unittest.main()
