import io
import json

import numpy as np

def _rows():
    return [dict(
        frame=frame, shot=0, balls=[],
        people=[
            dict(id=1, role="player", team=None, xyxy=[10, 0, 30, 20],
                 kit_rgb=[.9, .1, .1]),
            dict(id=2, role="player", team=None, xyxy=[110, 0, 130, 20],
                 kit_rgb=[.1, .1, .9]),
            dict(id=3, role="goalkeeper", team=None, xyxy=[15, 0, 35, 20],
                 kit_rgb=None),
            dict(id=4, role="referee", team=None, xyxy=[20, 0, 40, 20],
                 kit_rgb=None),
        ]) for frame in range(3)]

def test_offline_full_half_clustering_assigns_players_goalkeeper_and_referee():
    from possession import assign_kits

    rows = assign_kits(_rows())
    for row in rows:
        a, b, keeper, referee = row["people"]
        assert {a["team"], b["team"]} == {0, 1}
        assert keeper["team"] == a["team"]
        assert referee["team"] is None

def test_analyze_assigns_teams_before_control_and_counts_assigned_team():
    from possession import analyze

    rows = []
    ball = dict(xyxy=[106, 396, 114, 404], confidence=.9)
    for frame in range(4):
        rows.append(dict(frame=frame, shot=0, balls=[ball], people=[
            dict(id=1, role="player", team=None, xyxy=[100, 300, 120, 400],
                 kit_rgb=[.9, .1, .1]),
            dict(id=2, role="player", team=None, xyxy=[500, 300, 520, 400],
                 kit_rgb=[.1, .1, .9]),
            dict(id=3, role="goalkeeper", team=None, xyxy=[15, 0, 35, 20],
                 kit_rgb=None),
        ]))
    output = io.StringIO()
    counts = analyze(rows, output, frames=4)
    result = [json.loads(line) for line in output.getvalue().splitlines()]
    a, b, keeper = result[0]["people"]
    assert {a["team"], b["team"]} == {0, 1}
    assert keeper["team"] == a["team"]
    assert result[-1]["possession"] == {"id": 1, "team": a["team"]}
    assert counts["teams"][a["team"]] >= 1
    assert all(isinstance(v, float) for v in result[0]["people"][0]["kit_rgb"])
    np.testing.assert_allclose(result[0]["people"][0]["kit_rgb"], [.9, .1, .1])
