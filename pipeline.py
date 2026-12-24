"""Offline SoccerNet broadcast inference, one 25 fps half or uncut shot per call."""

import argparse
import json
import os
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from sklearn.cluster import KMeans

from gate import periodic
from gate.infer import TrackGate
from kaggle.experiments.teams_half.bench import rgb_feature
from tracking.tracker import make_tracker

ROLES = ["player", "goalkeeper", "referee", "staff", "ball"]
BALL_WEIGHTS = "yolo26s_ball_indexed.pt"
BALL_CONFIDENCE = 0.22557327151298523


def exclude_balls(boxes, roles, balls):
    # The single-class training set included ball tracklets. Preserve any
    # independently identified human, especially in a challenge for the ball.
    ball_boxes = np.vstack((balls[:, :4], roles[roles[:, 5] == 4, :4]))
    if not len(boxes) or not len(ball_boxes):
        return boxes
    humans = roles[roles[:, 5] != 4, :4]
    size = boxes[:, 2:4] - boxes[:, :2]
    compact = size.min(axis=1) >= .6 * size.max(axis=1)
    confirmed = (sv.box_iou_batch(boxes[:, :4], ball_boxes) >= .4).any(axis=1)
    protected = (sv.box_iou_batch(boxes[:, :4], humans) >= .5).any(axis=1)
    return boxes[~(compact & confirmed & ~protected)]


def match_roles(boxes, detections):
    """Assign each role detection to at most one tracked person by descending IoU."""
    result = [None] * len(boxes)
    humans = detections[detections[:, 5] != 4]
    if not len(boxes) or not len(humans):
        return result
    overlap = sv.box_iou_batch(boxes, humans[:, :4])
    used = set()
    for index in np.argsort(-overlap, axis=None):
        i, j = np.unravel_index(index, overlap.shape)
        if overlap[i, j] < .5:
            break
        if result[i] is None and j not in used:
            result[i] = ROLES[int(humans[j, 5])]
            used.add(j)
    return result


class Kits:
    def __init__(self):
        self.samples = []
        self.model = None

    def assign(self, frame, people):
        players, colors = [], []
        for p in people:
            p["team"] = None
            if p["role"] == "player":
                x, y, right, bottom = map(int, p["xyxy"])
                crop = frame[max(y, 0):bottom, max(x, 0):right]
                if min(crop.shape[:2]) >= 3:
                    players.append(p)
                    colors.append(rgb_feature(crop[:, :, ::-1]))
        if not players:
            return
        # shortcut: freeze the first fit for stable IDs; revisit with full-half benchmarks.
        if self.model is None:
            self.samples.extend(colors)
            self.samples = self.samples[-200:]
            if len(self.samples) < 20 or len(np.unique(self.samples, axis=0)) < 2:
                return
            self.model = KMeans(n_clusters=2, n_init=10, random_state=0).fit(self.samples)
        positions = [[], []]
        for p, cluster in zip(players, self.model.predict(colors)):
            p["team"] = int(cluster)
            positions[cluster].append(sum(p["xyxy"][::2]) / 2)
        if all(positions):
            centers = np.array([np.mean(xs) for xs in positions])
            for p in people:
                if p["role"] == "goalkeeper":
                    distances = abs(centers - sum(p["xyxy"][::2]) / 2)
                    if distances[0] != distances[1]:
                        p["team"] = int(distances.argmin())


def video_frames(path):
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened() or not np.isclose(video.get(cv2.CAP_PROP_FPS), 25):
            raise ValueError(f"Expected readable 25 fps video: {path}")
        count = 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            count += 1
            yield frame
        if not count or count + 10 < video.get(cv2.CAP_PROP_FRAME_COUNT):
            raise ValueError(f"Empty or truncated video after {count} frames: {path}")
    finally:
        video.release()


def process(frames, ends_ms, gate, detect, ball_threshold=None):
    kits = Kits()

    def emit(shot, index, frame, tracker):
        boxes, roles, balls = detect(frame)
        if ball_threshold is None:
            track_balls = output_balls = balls
        else:
            track_balls = balls[balls[:, 4] >= max(.17, ball_threshold)]
            kept = balls[balls[:, 4] >= ball_threshold]
            output_balls = kept[[kept[:, 4].argmax()]] if len(kept) else kept
        boxes = exclude_balls(boxes, roles, track_balls)
        tracks = tracker.update_with_detections(sv.Detections(
            xyxy=boxes[:, :4], confidence=boxes[:, 4], class_id=boxes[:, 5].astype(int)))
        matched = match_roles(tracks.xyxy, roles)
        people = [dict(id=int(tid), xyxy=box.tolist(), role=role)
                  for tid, box, role in zip(tracks.tracker_id, tracks.xyxy, matched)]
        kits.assign(frame, people)
        return dict(frame=index, shot=shot, people=people,
                    balls=[dict(xyxy=b[:4].tolist(), confidence=float(b[4])) for b in output_balls])

    for _, segment in groupby(periodic.segments(frames, ends_ms, gate),
                              lambda item: item[0]):
        tracker = make_tracker()
        for _, shot, index, frame in segment:
            yield emit(shot, index, frame, tracker)


def detectors(root):
    # YOLO uses strict >; validation and process include scores equal to the cutoff.
    ball_confidence = float(np.nextafter(np.float32(BALL_CONFIDENCE), np.float32(0)))
    os.environ["YOLO_OFFLINE"] = "1"
    from ultralytics import YOLO

    specs = [
        (Path(root) / "yolo26s_person.pt", ["person"], 960, .05),
        (Path(root) / "yolo26s_role5_broadcast.pt", ROLES, 1280, .25),
        (Path(root) / BALL_WEIGHTS, ["ball"], 1280, ball_confidence),
    ]
    for path, _, _, _ in specs:
        if not path.is_file():
            raise FileNotFoundError(path)
    models = []
    for path, classes, size, confidence in specs:
        model = YOLO(str(path))
        if list(model.names.values()) != classes:
            raise ValueError(f"Unexpected classes for {path}: {model.names}")
        models.append((model, size, confidence))

    def detect(frame):
        return [model.predict(frame, imgsz=size, conf=conf, verbose=False)[0].boxes.data.cpu().numpy()
                for model, size, conf in models]
    return detect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--cameras", type=Path)
    parser.add_argument("--half", choices=["1", "2"])
    args = parser.parse_args()
    if bool(args.half) != bool(args.cameras):
        parser.error("Supply both --cameras and --half for a full half")
    ends = []
    if args.cameras:
        annotations = json.loads(args.cameras.read_text())["annotations"]
        ends = sorted({int(a["position"]) for a in annotations
                       if a["gameTime"].startswith(args.half + " -")})
        if not ends or ends[0] < 0:
            parser.error("Missing or invalid shot ends for this half")
    gate = TrackGate(args.weights / "track_gate_v2_normalized.pt", normalize=True)
    detect = detectors(args.weights)
    with args.output.open("x") as output:
        for row in process(video_frames(args.video), ends, gate, detect,
                           ball_threshold=BALL_CONFIDENCE):
            print(json.dumps(row, allow_nan=False), file=output)


if __name__ == "__main__":
    main()
