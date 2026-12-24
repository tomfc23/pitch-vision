"""Private Kaggle GPU end-to-end full-half run for Manchester United-Arsenal h1."""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import cv2

WORK = Path('/kaggle/working')
REPO = WORK / 'repo'
source_repo = next(Path('/kaggle/input').rglob('pipeline.py')).parent
if REPO.exists():
    shutil.rmtree(REPO)
shutil.copytree(source_repo, REPO)
os.chdir(REPO)

subprocess.run([
    sys.executable, '-m', 'pip', 'install', '-q',
    'numpy<2', 'ultralytics==8.4.250', 'supervision==0.24.0', 'scikit-learn'
], check=True)

video_name = 'england_epl__2014-2015__2015-05-17_-_18-00_Manchester_United_1_-_1_Arsenal__1_720p.mkv'
camera_name = 'england_epl__2014-2015__2015-05-17_-_18-00_Manchester_United_1_-_1_Arsenal__Labels-cameras.json'
inputs = Path('/kaggle/input')
video = next(inputs.rglob(video_name))
camera = next(inputs.rglob(camera_name))
print('video', video, 'camera', camera, flush=True)

cap = cv2.VideoCapture(str(video))
source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()

indexed = WORK / 'indexed.jsonl'
tracked = WORK / 'tracked.jsonl'
t0 = time.monotonic()
subprocess.run([
    sys.executable, 'pipeline.py', str(video), str(indexed),
    '--weights', 'weights', '--cameras', str(camera), '--half', '1'
], check=True)
pipeline_seconds = time.monotonic() - t0

t1 = time.monotonic()
result = subprocess.run([
    sys.executable, 'possession.py', str(indexed), str(tracked),
    '--frames', str(source_frames)
], check=True, capture_output=True, text=True)
possession_seconds = time.monotonic() - t1
possession = json.loads(result.stdout)

frames = 0
first_frame = last_frame = None
shots = set()
people_frames = 0
people_total = 0
players_total = 0
players_with_team = 0
role_counts = Counter()
track_ids = set()
ball_frames = 0
possession_frames = 0
for line in tracked.open():
    row = json.loads(line)
    frames += 1
    if first_frame is None:
        first_frame = row['frame']
    last_frame = row['frame']
    shots.add(row['shot'])
    people = row['people']
    if people:
        people_frames += 1
    people_total += len(people)
    if row['balls']:
        ball_frames += 1
    if row.get('possession') is not None:
        possession_frames += 1
    for person in people:
        role = person['role']
        role_counts[str(role)] += 1
        track_ids.add((row['shot'], person['id']))
        if role == 'player':
            players_total += 1
            if person['team'] is not None:
                players_with_team += 1

with tracked.open('rb') as src, (WORK / 'tracked.jsonl.gz').open('wb') as raw:
    import gzip
    with gzip.GzipFile(fileobj=raw, mode='wb', compresslevel=6) as dst:
        shutil.copyfileobj(src, dst)

summary = {
    'match': 'england_epl__2014-2015__2015-05-17_-_18-00_Manchester_United_1_-_1_Arsenal',
    'half': 1,
    'source_frames': source_frames,
    'pipeline_seconds': pipeline_seconds,
    'pipeline_frames_per_second': source_frames / pipeline_seconds,
    'possession_seconds': possession_seconds,
    'accepted_frames': frames,
    'accepted_seconds': frames / 25,
    'accepted_shot_segments': len(shots),
    'accepted_first_frame': first_frame,
    'accepted_last_frame': last_frame,
    'frames_with_ball': ball_frames,
    'ball_detection_rate': ball_frames / frames if frames else 0,
    'people_frames': people_frames,
    'people_total': people_total,
    'people_per_accepted_frame': people_total / frames if frames else 0,
    'unique_track_ids': len(track_ids),
    'role_counts': dict(role_counts),
    'players_total': players_total,
    'players_with_team': players_with_team,
    'player_team_assignment_rate': players_with_team / players_total if players_total else 0,
    'possession_frames': possession_frames,
    'possession': possession,
    'indexed_bytes': indexed.stat().st_size,
    'tracked_jsonl_bytes': tracked.stat().st_size,
    'tracked_gzip_bytes': (WORK / 'tracked.jsonl.gz').stat().st_size,
    'output_seconds': frames / 25,
    'skipped_seconds': source_frames / 25 - frames / 25,
    'gpu': str(__import__('torch').cuda.is_available()),
}
(WORK / 'results.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2), flush=True)
