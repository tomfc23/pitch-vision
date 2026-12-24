"""Touch-to-possession assignment over tracked rows.

Touch detection:
- A claim requires an ``observed`` ball center within ``REACH * height`` of
  the bottom midpoint of exactly one nearby person, with ``role == "player"``
  and integer ``team`` in {0, 1}. Invalid or ambiguous frames veto claims.
- Three consecutive claims (frame+1, same shot) establish a touch.
  ``interpolated`` ball frames preserve an active run when they still
  support the same claim, but never start a run or increment its count.
  Missing balls and other non-observed sources clear the touch run.

Team possession:
- An established touch sets the team in possession. Same-team touches
  (passes) keep possession and update the last touch player id; an opposing
  team's established touch flips possession.
- Possession resets to ``None`` on a shot change or when the ball is
  missing for more than ``MAX_POSSESSION_GAP`` consecutive rows.

Output schema:
- Each yielded row is a shallow copy of the input row (inputs are not
  mutated) with ``possession`` set to ``{"id": <last touch player id>,
  "team": 0 | 1}`` while team possession is active, otherwise ``None``.
- ``possession["team"]`` is always the team currently in possession;
  ``possession["id"]`` is the player id of the most recent established touch.
"""

import math

REACH = .35
REQUIRED = 3
MAX_POSSESSION_GAP = 50


def _near_people(center, people):
    bx, by = center
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (bx, by)):
        return None
    near = []
    for p in people:
        xyxy = p["xyxy"]
        if len(xyxy) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in xyxy):
            continue
        x1, y1, x2, y2 = xyxy
        height = y2 - y1
        if height <= 0:
            continue
        if math.dist((bx, by), ((x1 + x2) / 2, y2)) <= REACH * height:
            near.append(p)
    return near


def _claim(ball, people):
    near = _near_people(ball.get("center"), people)
    if near is None or len(near) != 1:
        return None
    p = near[0]
    team = p.get("team")
    if p.get("role") == "player" and type(team) is int and team in (0, 1):
        return (p["id"], team)
    return None


def assign(rows):
    last_frame = None
    last_shot = None
    candidate = None  # (id, team)
    count = 0
    team = None
    holder = None
    missing = 0
    for row in rows:
        out = dict(row)
        ball = row.get("ball_track")
        if last_shot is not None and row["shot"] != last_shot:
            team = holder = None
            candidate, count = None, 0
            missing = 0
        consecutive = (last_frame is not None
                       and row["frame"] == last_frame + 1
                       and row["shot"] == last_shot)
        last_frame, last_shot = row["frame"], row["shot"]

        if ball is None:
            candidate, count = None, 0
            missing += 1
            if missing > MAX_POSSESSION_GAP:
                team = holder = None
        else:
            missing = 0
            source = ball.get("source")
            if source == "observed":
                claim = _claim(ball, row.get("people", []))
                if claim is not None and consecutive and claim == candidate:
                    count += 1
                elif claim is not None:
                    candidate, count = claim, 1
                else:
                    candidate, count = None, 0
                if claim is not None and count >= REQUIRED:
                    team, holder = claim[1], claim[0]
            elif source == "interpolated":
                claim = _claim(ball, row.get("people", []))
                if claim is None or claim != candidate or not consecutive:
                    candidate, count = None, 0
            else:
                candidate, count = None, 0

        out["possession"] = None if team is None else {"id": holder, "team": team}
        yield out
