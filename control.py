"""Conservative possession assignment over tracked rows."""

import math

REACH = .35
REQUIRED = 3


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


def assign(rows):
    last_frame = None
    last_shot = None
    candidate = None  # (id, team)
    count = 0
    for row in rows:
        out = dict(row)
        ball = row.get("ball_track")
        consecutive = (last_frame is not None
                       and row["frame"] == last_frame + 1
                       and row["shot"] == last_shot)
        last_frame, last_shot = row["frame"], row["shot"]

        possession = None
        if ball is not None and ball.get("source") == "observed":
            near = _near_people(ball.get("center"), row.get("people", []))
            claim = None
            if near is not None and len(near) == 1:
                p = near[0]
                team = p.get("team")
                if (p.get("role") == "player"
                        and type(team) is int and team in (0, 1)):
                    claim = (p["id"], team)
            if claim is not None and consecutive and claim == candidate:
                count += 1
            elif claim is not None:
                candidate, count = claim, 1
            else:
                candidate, count = None, 0
            if claim is not None and count >= REQUIRED:
                possession = {"id": claim[0], "team": claim[1]}
        else:
            candidate, count = None, 0
        out["possession"] = possession
        yield out
