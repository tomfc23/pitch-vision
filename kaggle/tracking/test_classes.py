import json
import subprocess
import unittest
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory

from classes.train import stage
from alignment.check import score


class AlignmentTest(unittest.TestCase):
    def test_one_action_and_two_replays_keep_their_own_boxes(self):
        from build_class_dataset import annotated_instants
        action = {"imageMetadata": {"half": 1, "position": "401"}, "bboxes": ["live"]}
        replay = {"imageMetadata": {"half": 1, "position": "401", "replayPosition": "5000"},
                  "bboxes": ["angle one"]}
        other = {"imageMetadata": {"half": 1, "position": "401", "replayPosition": 8000},
                 "bboxes": ["angle two"]}
        source = {"actions": {"a": action}, "replays": {"r": replay, "s": other}}
        self.assertEqual(annotated_instants(source),
                         {("1", 401): action, ("1", 5000): replay, ("1", 8000): other})
        other["imageMetadata"]["replayPosition"] = 5000
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            annotated_instants(source)
        del other["imageMetadata"]["replayPosition"]
        with self.assertRaisesRegex(ValueError, "replayPosition"):
            annotated_instants(source)

    def test_annotated_instants_snap_25fps_decode_time_to_interval_start(self):
        from build_class_dataset import frame_start_ms
        self.assertEqual(frame_start_ms(401), 400)
        self.assertEqual(frame_start_ms(5000), 5000)
        self.assertEqual(frame_start_ms(4039), 4000)
        self.assertEqual(frame_start_ms(0), 0)

    def test_replay_clock_and_half_are_distinct_from_image_time(self):
        from alignment.check import candidates
        entry = {"imageMetadata": {"half": "1", "position": "401"},
                 "replayPosition": "5000", "replayStart": 4500, "replayStop": 6000}
        times = candidates(entry)
        self.assertEqual(times["previous"], 400)
        self.assertEqual(times["current"], 440)
        self.assertEqual(times["next"], 480)
        self.assertEqual(times["replayPosition"], 5000)
        self.assertEqual(times["midpoint"], 5250)
        self.assertGreaterEqual(min(times.values()), 0)

    def test_pool_people_once_exclude_ball_and_apply_confidence(self):
        truth = np.array([[0, 0, 2, 2, 1], [4, 4, 6, 6, 2], [7, 7, 8, 8, 7]])
        pred = np.array([[0, 0, 1, 2, .6, 0], [0, 0, 1, 2, .5, 0],
                         [4, 4, 6, 6, .1, 2], [4, 4, 6, 6, .9, 7]])
        self.assertEqual(score(truth, pred, .25), (2, 2, 1, 0))
        self.assertEqual(score(truth, pred, .05), (2, 3, 2, 1))
        self.assertEqual(score(truth, pred[:0], .05), (2, 0, 0, 0))


class MatchSplitTest(unittest.TestCase):
    def test_halves_stay_together_and_missing_labels_fail(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tree in ("images", "labels"):
                (root / tree).mkdir()
            splits = {"train": [{"prefix": "a__b"}], "val": [{"prefix": "c"}],
                      "test": [{"prefix": "d"}]}
            for stem in ("a__b__h1__1", "a__b__h2__2", "c__h1__3", "d__h2__4"):
                (root / "images" / f"{stem}.jpg").touch()
                (root / "labels" / f"{stem}.txt").write_text("0 .5 .5 .1 .1\n")
            out = root / "out"
            self.assertEqual(stage(root, splits, out), {"train": 2, "val": 1, "test": 1})
            self.assertEqual({p.stem for p in (out / "images/train").iterdir()},
                             {"a__b__h1__1", "a__b__h2__2"})
            label = root / "labels/d__h2__4.txt"
            self.assertTrue((out / "labels/test" / label.name).samefile(label))
            label.unlink()
            with self.assertRaises(ValueError):
                stage(root, splits, root / "broken")


class LocalBuildTest(unittest.TestCase):
    def test_frame_index_survives_missing_video_timestamps(self):
        from build_class_dataset import local_build
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            match = self.write_match(source, "gap", ms=123, video=False)
            (source / "matches.json").write_text(json.dumps({"splits": {"val": [match]}}))
            # Drop frames 1 and 2. Decoded index 3 is now original frame 5.
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc2=size=64x64:rate=25:duration=1",
                            "-vf", r"select=not(between(n\,1\,2))", "-fps_mode", "passthrough",
                            "-c:v", "ffv1", str(source / match["halves"][0])], check=True)
            local_build(source, source / "out")
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(source / match["halves"][0]),
                            "-vf", r"select=eq(n\,3)", "-frames:v", "1", "-q:v", "2",
                            str(source / "expected.jpg")], check=True)
            self.assertEqual((source / "out/images/gap__h1__00000123.jpg").read_bytes(),
                             (source / "expected.jpg").read_bytes())

    @staticmethod
    def make_video(path):
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi",
             "-i", "color=c=black:s=64x64:r=25", "-frames:v", "25",
             "-c:v", "mpeg4", "-y", str(path)], check=True)

    @staticmethod
    def write_match(source, prefix, half=1, ms=80, video=True):
        video_path = source / f"{prefix}__{half}_720p.mkv"
        if video:
            LocalBuildTest.make_video(video_path)
        cameras = {"actions": {"a": {
            "imageMetadata": {"half": half, "position": str(ms), "width": 64, "height": 64},
            "bboxes": [{"class": "Player team left",
                        "points": {"x1": 8, "y1": 8, "x2": 24, "y2": 24}}]}}}
        (source / f"{prefix}__Labels-v3.json").write_text(json.dumps(cameras))
        return {"prefix": prefix, "halves": [video_path.name],
                "labels": {"Labels-v3.json": f"{prefix}__Labels-v3.json"}}

    def test_local_build_uses_subset_manifest_and_leaves_no_kaggle_files(self):
        from build_class_dataset import local_build
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            match = self.write_match(source, "a__b")
            manifest = {"splits": {"train": [match], "val": [], "test": []}}
            (source / "matches.json").write_text(json.dumps(manifest))
            out = Path(tmp) / "new"
            summary = local_build(source, out)
            self.assertEqual(summary["frames"], 1)
            self.assertEqual({p.name for p in (out / "images").iterdir()}, {"a__b__h1__00000080.jpg"})
            self.assertEqual({p.name for p in (out / "labels").iterdir()}, {"a__b__h1__00000080.txt"})
            self.assertTrue((out / "labels/a__b__h1__00000080.txt").read_text().startswith("0 "))
            self.assertEqual({p.name for p in out.iterdir()},
                             {"images", "labels", "dataset_summary.json", "data.yaml", "train.txt"})
            self.assertEqual((out / "train.txt").read_text(), "./images/a__b__h1__00000080.jpg\n")
            yaml = (out / "data.yaml").read_text()
            self.assertIn(f"path: {out.resolve()}", yaml)
            self.assertIn("train: train.txt\n", yaml)
            self.assertNotIn("val:", yaml)
            self.assertNotIn("test:", yaml)
            self.assertIn("  0: Player team left\n", yaml)
            self.assertEqual(json.loads((out / "dataset_summary.json").read_text()), summary)

    def test_per_split_lists_only_present_splits(self):
        from build_class_dataset import local_build
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            train = self.write_match(source, "a__b", ms=80)
            val = self.write_match(source, "c__d", half=2, ms=120)
            manifest = {"splits": {"train": [train], "val": [val]}}
            (source / "matches.json").write_text(json.dumps(manifest))
            out = Path(tmp) / "new"
            local_build(source, out)
            self.assertEqual((out / "train.txt").read_text(), "./images/a__b__h1__00000080.jpg\n")
            self.assertEqual((out / "val.txt").read_text(), "./images/c__d__h2__00000120.jpg\n")
            self.assertFalse((out / "test.txt").exists())
            yaml = (out / "data.yaml").read_text()
            self.assertIn("train: train.txt\nval: val.txt\n", yaml)
            self.assertNotIn("test:", yaml)

    def test_duplicate_prefix_and_unknown_split_are_rejected(self):
        from build_class_dataset import local_build
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            first = self.write_match(source, "a__b")
            second = self.write_match(source, "a__b", ms=120)
            for splits in ({"train": [first], "val": [second]}, {"holdout": [first]}):
                (source / "matches.json").write_text(json.dumps({"splits": splits}))
                out = Path(tmp) / "new"
                with self.assertRaises(ValueError):
                    local_build(source, out)
                self.assertFalse(out.exists())

    def test_unsafe_prefix_half_and_label_paths_are_rejected(self):
        from build_class_dataset import local_build
        with TemporaryDirectory() as tmp:
            for case in ("prefix", "half", "label", "halves"):
                source = Path(tmp) / f"source-{case}"
                source.mkdir()
                match = self.write_match(source, "a__b")
                if case == "prefix":
                    match["prefix"] = "../escape"
                elif case == "half":
                    label = source / "a__b__Labels-v3.json"
                    cameras = json.loads(label.read_text())
                    cameras["actions"]["a"]["imageMetadata"]["half"] = "../1"
                    label.write_text(json.dumps(cameras))
                elif case == "label":
                    match["labels"]["Labels-v3.json"] = "../a__b__Labels-v3.json"
                else:
                    match["halves"] = ["../escape.mkv"]
                (source / "matches.json").write_text(json.dumps({"splits": {"train": [match]}}))
                out = Path(tmp) / f"new-{case}"
                with self.assertRaises(ValueError):
                    local_build(source, out)
                self.assertFalse(out.exists())

    def test_partial_input_fails_without_leaving_output(self):
        from build_class_dataset import main
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            match = self.write_match(source, "a__b")
            missing = self.write_match(source, "c__d", video=False)
            manifest = {"splits": {"train": [match, missing]}}
            (source / "matches.json").write_text(json.dumps(manifest))
            out = Path(tmp) / "new"
            with self.assertRaises(SystemExit):
                main(["--source", str(source), "--output", str(out)])
            self.assertFalse(out.exists())

    def test_existing_output_is_not_overwritten(self):
        from build_class_dataset import local_build
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            match = self.write_match(source, "a__b")
            (source / "matches.json").write_text(json.dumps({"splits": {"train": [match]}}))
            out = Path(tmp) / "existing"
            out.mkdir()
            (out / "keep").write_text("x")
            with self.assertRaisesRegex(ValueError, "already exists"):
                local_build(source, out)
            self.assertEqual((out / "keep").read_text(), "x")
