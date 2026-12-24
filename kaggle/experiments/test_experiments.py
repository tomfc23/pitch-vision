import importlib.util
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, HERE / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


roles = load("roles_train", "roles/train.py")
ball = load("ball_train", "ball/train.py")
teams = load("teams_bench", "teams/bench.py")


class RoleLabelTest(unittest.TestCase):
    def test_role_mapping_and_unknown_values(self):
        self.assertEqual(roles.role_class(" player team left;10"), 0)
        self.assertEqual(roles.role_class("goalkeepers team left;y"), 1)
        self.assertEqual(roles.role_class("goalkeeper team right;X"), 1)
        self.assertEqual(roles.role_class("referee;main"), 2)
        self.assertEqual(roles.role_class("other;coach"), 3)
        self.assertEqual(roles.role_class("ball;1"), 4)
        self.assertIsNone(roles.role_class("mascot;1"))

    def test_gameinfo_gt_join_normalises_and_filters(self):
        roles_map = roles.parse_gameinfo(
            "[Sequence]\nnum_tracklets=3\n"
            "trackletID_1= player team left;10\n"
            "trackletID_2= ball;1\n"
            "trackletID_3= referee;main\n")
        gt = "\n".join([
            "1,1,100,200,50,100,1,-1,-1,-1",
            "1,2,10,10,8,6,1,-1,-1,-1",
            "1,3,0,0,10,10,0,-1,-1,-1",
            "1,99,0,0,10,10,1,-1,-1,-1",
            "1,1,5000,5000,50,50,1,-1,-1,-1",
            "2,3,192,108,96,216,1,-1,-1,-1",
        ])
        frames = roles.convert_gt(gt, roles_map, 1920, 1080)
        self.assertEqual(sorted(frames), [1, 2])
        self.assertEqual(len(frames[1]), 2)
        self.assertAlmostEqual(float(frames[1][0].split()[1]), 125 / 1920, places=5)
        self.assertEqual(frames[2][0].split()[0], "2")

    def test_broadcast_classes_collapse_to_five_roles(self):
        text = "0 .5 .5 .1 .1\n1 .5 .5 .1 .1\n2 .5 .5 .1 .1\n3 .5 .5 .1 .1\n" \
               "4 .5 .5 .1 .1\n5 .5 .5 .1 .1\n6 .5 .5 .1 .1\n7 .5 .5 .1 .1\n"
        out = roles.convert_broadcast_labels(text).splitlines()
        self.assertEqual([int(row.split()[0]) for row in out], [0, 0, 1, 1, 2, 2, 3, 4])


class BallLabelTest(unittest.TestCase):
    def test_ball_label_keeps_only_class_seven(self):
        self.assertEqual(ball.ball_label("0 .1 .2 .03 .04\n7 .5 .5 .01 .01\n"), "0 .5 .5 .01 .01\n")
        self.assertEqual(ball.ball_label("0 .1 .2 .03 .04\n"), "")

    def test_nms_and_ap(self):
        boxes = [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]]
        keep = ball.nms(boxes, [0.9, 0.8, 0.7], 0.5)
        self.assertEqual(keep, [0, 2])
        gt = {"a": [[0, 0, 10, 10]], "b": [[20, 20, 30, 30]]}
        preds = {"a": [(0.9, [0, 0, 10, 10]), (0.4, [1, 1, 11, 11])],
                 "b": [(0.8, [20, 20, 30, 30]), (0.2, [80, 80, 90, 90])]}
        self.assertAlmostEqual(ball.average_precision(gt, preds), 1.0, places=6)
        self.assertAlmostEqual(ball.average_precision(gt, {"a": [], "b": []}), 0.0)
        op = ball.operating_point(gt, preds)
        self.assertEqual((op["tp"], op["fp"], op["f1"]), (2, 0, 1.0))

    def test_four_tiles_cover_the_broadcast_frame(self):
        tiles = ball.tile_boxes(1280, 720)
        self.assertEqual(tiles, [(0, 0, 704, 400), (576, 0, 1280, 400),
                                 (0, 320, 704, 720), (576, 320, 1280, 720)])
        self.assertEqual(len(ball.tile_boxes(320, 200)), 1)


class TeamFeatureTest(unittest.TestCase):
    def test_torso_crop_geometry(self):
        crop = np.zeros((100, 50, 3), dtype=np.uint8)
        torso = teams.torso_rgb(crop)
        self.assertEqual(torso.shape, (50, 30, 3))

    def test_grass_filtered_rgb_feature(self):
        crop = np.zeros((100, 50, 3), dtype=np.uint8)
        crop[:] = (0, 180, 0)             # grass
        crop[35:55, 15:35] = (200, 10, 10)  # red jersey in torso
        feature = teams.rgb_feature(crop)
        self.assertAlmostEqual(float(feature[0]), 200 / 255, places=2)
        self.assertLess(float(feature[1]), 0.1)

    def test_cluster_mapping_and_tie_break(self):
        pred = np.array([0, 0, 1, 1, 1])
        labels = np.array([0, 0, 1, 1, 0])
        mapping = teams.cluster_to_label(pred, labels)
        self.assertEqual(mapping, {0: 0, 1: 1})
        mapping = teams.cluster_to_label(pred, np.array([0, 0, 0, 0, 0]))
        self.assertNotEqual(mapping[0], mapping[1])

    def test_goalkeeper_assigned_to_nearer_player_cluster(self):
        predictions = {"f": [100, 200, 900, 1000]}
        clusters = {"f": [0, 0, 1, 1]}
        mapping = {0: 0, 1: 1}
        gks = {"f": [(1050, 1), (120, 0), (500, 1)]}
        correct, total = teams.gk_correct(predictions, gks, mapping, clusters)
        self.assertEqual((correct, total), (2, 3))


if __name__ == "__main__":
    unittest.main()
