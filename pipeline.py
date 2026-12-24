"""Offline SoccerNet broadcast inference, one 25 fps half or uncut shot per call."""

import argparse
import inspect
import json
import os
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from gate import periodic
from gate.infer import TrackGate
from kits.features import rgb_feature
from tracking.tracker import make_tracker

ROLES = ["player", "goalkeeper", "referee", "staff", "ball"]
BALL_WEIGHTS = "yolo26s_ball_indexed.pt"
BALL_CONFIDENCE = 0.22557327151298523
ROLE_STRIDE = 5
BATCH_SIZE = 16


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


def _empty_roles():
    return np.empty((0, 6), dtype=np.float32)


def _call_detect(detect, frames, role_mask):
    """Call detect batched, falling back to per-frame callables used by clients."""
    try:
        signature = inspect.signature(detect)
    except (TypeError, ValueError):
        signature = None
    if signature is not None:
        try:
            signature.bind(frames, role_mask)
        except TypeError:
            pass
        else:
            return list(detect(frames, role_mask))
        parameters = list(signature.parameters.values())
        if parameters and parameters[0].name in ("frame", "image", "img"):
            outputs = []
            for frame, want in zip(frames, role_mask):
                boxes, roles, balls = detect(frame)
                outputs.append((boxes, roles if want else _empty_roles(), balls))
            return outputs
    outputs = detect(frames)
    if (isinstance(outputs, tuple) and len(outputs) == 3
            and all(isinstance(item, np.ndarray) for item in outputs)):
        return [(boxes, roles if want else _empty_roles(), balls)
                for (boxes, roles, balls), want in zip(
                    (detect(frame) for frame in frames), role_mask)]
    return list(outputs)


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


def process(frames, ends_ms, gate, detect, ball_threshold=None,
            batch_size=BATCH_SIZE, role_stride=ROLE_STRIDE):
    if batch_size < 1 or role_stride < 1:
        raise ValueError("batch_size and role_stride must be positive")

    def majority(shot, tid):
        counts = votes.get((shot, tid))
        return max(counts, key=counts.get) if counts else None

    def flush(tracker, items):
        role_mask = [index % role_stride == 0 for _, index, _ in items]
        results = _call_detect(detect, [frame for _, _, frame in items], role_mask)
        for (shot, index, frame), (boxes, roles, balls), want_roles in zip(
                items, results, role_mask):
            if not want_roles:
                roles = _empty_roles()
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
            for tid, role in zip(tracks.tracker_id, matched):
                if role is not None:
                    key = (shot, int(tid))
                    counts = votes.setdefault(key, {})
                    counts[role] = counts.get(role, 0) + 1
            people = []
            for tid, box in zip(tracks.tracker_id, tracks.xyxy):
                role = majority(shot, int(tid))
                kit_rgb = None
                if role == "player":
                    x, y, right, bottom = map(int, box)
                    crop = frame[max(y, 0):bottom, max(x, 0):right]
                    if min(crop.shape[:2]) >= 3:
                        kit_rgb = [float(v) for v in rgb_feature(crop[:, :, ::-1])]
                people.append(dict(id=int(tid), xyxy=box.tolist(), role=role,
                                   team=None, kit_rgb=kit_rgb))
            yield dict(frame=index, shot=shot, people=people,
                       balls=[dict(xyxy=b[:4].tolist(), confidence=float(b[4]))
                              for b in output_balls])

    for _, segment in groupby(periodic.segments(frames, ends_ms, gate),
                              lambda item: item[0]):
        tracker = make_tracker()
        votes = {}
        batch = []
        for _, shot, index, frame in segment:
            batch.append((shot, index, frame))
            if len(batch) >= batch_size:
                yield from flush(tracker, batch)
                batch = []
        if batch:
            yield from flush(tracker, batch)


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

    def predict(model, frames, size, conf):
        results = model.predict(frames, imgsz=size, conf=conf, verbose=False)
        arrays = []
        for result in results:
            data = result.boxes.data.cpu().numpy()
            arrays.append(data if data.size else np.empty((0, 6), dtype=np.float32))
        return arrays

    def detect(frames, role_mask=None):
        single = not isinstance(frames, (list, tuple))
        batch = [frames] if single else list(frames)
        if not batch:
            return []
        if role_mask is None:
            mask = [True] * len(batch)
        elif isinstance(role_mask, (bool, np.bool_)):
            mask = [bool(role_mask)] * len(batch)
        else:
            mask = [bool(value) for value in role_mask]
            if len(mask) != len(batch):
                raise ValueError("role_mask must match frames")
        columns = []
        for column, (model, size, conf) in enumerate(models):
            if column == 1:
                selected = [i for i, keep in enumerate(mask) if keep]
                column_arrays = [_empty_roles() for _ in batch]
                if selected:
                    predicted = predict(model, [batch[i] for i in selected], size, conf)
                    for i, data in zip(selected, predicted):
                        column_arrays[i] = data
                columns.append(column_arrays)
            else:
                columns.append(predict(model, batch, size, conf))
        results = [tuple(columns[column][i] for column in range(len(models)))
                   for i in range(len(batch))]
        return results[0] if single else results

    return detect


ROLE_COLORS = {
    "player": (0, 200, 0),
    "goalkeeper": (255, 255, 0),
    "referee": (0, 255, 255),
    "staff": (255, 0, 255),
    None: (160, 160, 160),
}


def _draw_row(frame, row):
    for person in row["people"]:
        x1, y1, x2, y2 = map(int, person["xyxy"])
        color = ROLE_COLORS.get(person.get("role"), ROLE_COLORS[None])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{person['id']} {person.get('role') or 'unknown'}"
        if isinstance(person.get("team"), int):
            label += f" T{person['team']}"
        cv2.putText(frame, label, (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
    for ball in row["balls"]:
        x1, y1, x2, y2 = map(int, ball["xyxy"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, f"ball {ball['confidence']:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 1, cv2.LINE_AA)


def annotate_video(video_path, rows_path, output_path):
    if output_path.exists():
        raise FileExistsError(output_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened() or not np.isclose(cap.get(cv2.CAP_PROP_FPS), 25):
        cap.release()
        raise ValueError(f"Expected readable 25 fps video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             25, (width, height))
    if not writer.isOpened():
        cap.release()
        raise ValueError(f"Could not write annotated video: {output_path}")
    with rows_path.open() as source:
        rows = (json.loads(line) for line in source)
        row = next(rows, None)
        index = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                while row is not None and row["frame"] < index:
                    row = next(rows, None)
                if row is not None and row["frame"] == index:
                    _draw_row(frame, row)
                    row = next(rows, None)
                writer.write(frame)
                index += 1
        except BaseException:
            output_path.unlink(missing_ok=True)
            raise
        finally:
            cap.release()
            writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--cameras", type=Path)
    parser.add_argument("--half", choices=["1", "2"])
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--role-stride", type=int, default=ROLE_STRIDE)
    parser.add_argument("--annotate", action="store_true",
                        help="write <video>_annotated.mp4 next to the input video")
    args = parser.parse_args()
    if bool(args.half) != bool(args.cameras):
        parser.error("Supply both --cameras and --half for a full half")
    if args.batch_size < 1 or args.role_stride < 1:
        parser.error("--batch-size and --role-stride must be positive")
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
                           ball_threshold=BALL_CONFIDENCE,
                           batch_size=args.batch_size, role_stride=args.role_stride):
            print(json.dumps(row, allow_nan=False), file=output)
    if args.annotate:
        annotate_video(args.video, args.output,
                       args.video.with_name(f"{args.video.stem}_annotated.mp4"))


if __name__ == "__main__":
    main()
