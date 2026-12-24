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


def test_equal_keeper_distances_leave_team_unset():
    from possession import assign_kits

    rows = _rows()
    rows[0]["people"][2]["xyxy"] = [60, 0, 80, 20]  # midpoint of cluster centers
    rows = assign_kits(rows)
    assert rows[0]["people"][2]["team"] is None


def test_insufficient_or_single_color_and_legacy_rows_are_safe():
    from possession import assign_kits

    assert assign_kits([]) == []
    rows = [dict(frame=0, shot=0, balls=[], people=[
        dict(id=1, role="player", team=None, xyxy=[0, 0, 10, 20],
             kit_rgb=[.5, .5, .5]),
        dict(id=2, role="player", team=1, xyxy=[20, 0, 30, 20]),
        dict(id=3, role="goalkeeper", team=0, xyxy=[30, 0, 40, 20]),
    ])]
    rows = assign_kits(rows)
    assert [p["team"] for p in rows[0]["people"]] == [None, 1, 0]

    duplicate = [dict(frame=0, shot=0, balls=[], people=[
        dict(id=1, role="player", team=None, xyxy=[0, 0, 10, 20],
             kit_rgb=[.5, .5, .5]),
        dict(id=2, role="player", team=None, xyxy=[20, 0, 30, 20],
             kit_rgb=[.5, .5, .5]),
    ])]
    duplicate = assign_kits(duplicate)
    assert [p["team"] for p in duplicate[0]["people"]] == [None, None]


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
