import pytest

from control import assign


def person(pid, box, role="player", team=0):
    return dict(id=pid, xyxy=box, role=role, team=team)


def tracked(frame, center, source="observed", people=None, shot=0):
    return dict(frame=frame, shot=shot, people=[] if people is None else people,
                balls=[], ball_track=None if center is None else
                {"center": list(center), "source": source})


# Person box [100,100,120,200]: bottom midpoint (110, 200), height 100,
# reach .35 * 100 = 35. Ball centre (110, 170) is within reach.
PERSON = [100, 100, 120, 200]
NEAR = (110, 170)


def test_requires_three_consecutive_observed_frames_team_zero():
    rows = [tracked(i, NEAR, people=[person(7, PERSON, team=0)]) for i in range(4)]
    out = list(assign(rows))
    assert [r["possession"] for r in out[:3]] == [None, None, {"id": 7, "team": 0}]
    assert out[3]["possession"] == {"id": 7, "team": 0}
    assert all("possession" not in r for r in rows)


def test_team_one_supported():
    rows = [tracked(i, NEAR, people=[person(9, PERSON, team=1)]) for i in range(3)]
    out = list(assign(rows))
    assert [r["possession"] for r in out] == [None, None, {"id": 9, "team": 1}]


@pytest.mark.parametrize("team", [None, 2, "0", True])
def test_unknown_or_invalid_team_cannot_claim(team):
    rows = [tracked(i, NEAR, people=[person(7, PERSON, team=team)]) for i in range(4)]
    out = list(assign(rows))
    assert all(r["possession"] is None for r in out)


@pytest.mark.parametrize("role", ["goalkeeper", "referee", "staff", None])
def test_only_player_role_can_claim(role):
    rows = [tracked(i, NEAR, people=[person(7, PERSON, role=role, team=0)]) for i in range(4)]
    out = list(assign(rows))
    assert all(r["possession"] is None for r in out)


def test_reach_boundary_is_exactly_35_percent_of_height():
    rows = [tracked(i, (110, 165), people=[person(7, PERSON)]) for i in range(3)]
    assert list(assign(rows))[-1]["possession"] == {"id": 7, "team": 0}

    rows = [tracked(i, (110, 164.9), people=[person(7, PERSON)]) for i in range(3)]
    assert list(assign(rows))[-1]["possession"] is None

    # Zero or negative height has no valid reach.
    for box in ([100, 100, 120, 100], [100, 100, 120, 90]):
        rows = [tracked(i, (110, 100), people=[person(7, box)]) for i in range(3)]
        assert list(assign(rows))[-1]["possession"] is None


def test_second_person_in_reach_vetoes_even_unknown_role():
    for other in [
        person(8, [104, 100, 124, 200], role=None, team=None),
        person(8, [104, 100, 124, 200], role="referee", team=None),
        person(8, [104, 100, 124, 200], role="player", team=1),
     ]:
        rows = [tracked(i, NEAR, people=[person(7, PERSON), other]) for i in range(4)]
        assert all(r["possession"] is None for r in list(assign(rows)))


def test_second_person_outside_reach_does_not_veto():
    far = person(8, [300, 100, 320, 200], role=None, team=None)
    rows = [tracked(i, NEAR, people=[person(7, PERSON), far]) for i in range(3)]
    assert list(assign(rows))[-1]["possession"] == {"id": 7, "team": 0}


def test_missing_or_ambiguous_evidence_resets():
    seq = [
        tracked(0, NEAR, people=[person(7, PERSON)]),
        tracked(1, NEAR, people=[person(7, PERSON)]),
        tracked(2, None, people=[person(7, PERSON)]),  # missing ball
        tracked(3, NEAR, people=[person(7, PERSON)]),
        tracked(4, NEAR, people=[person(7, PERSON)]),
        tracked(5, NEAR, people=[person(7, PERSON)]),
    ]
    out = list(assign(seq))
    assert [r["possession"] for r in out] == [
        None, None, None, None, None, {"id": 7, "team": 0}]


def test_interpolated_maintains_run_but_never_credits():
    seq = [tracked(0, NEAR, people=[person(7, PERSON)]),
           tracked(1, NEAR, people=[person(7, PERSON)]),
           tracked(2, NEAR, source="interpolated", people=[person(7, PERSON)]),
           tracked(3, NEAR, people=[person(7, PERSON)]),
           tracked(4, NEAR, people=[person(7, PERSON)]),
           tracked(5, NEAR, people=[person(7, PERSON)])]
    out = list(assign(seq))
    # Interpolated frame preserves the two-frame run without incrementing it.
    assert all(r["possession"] is None for r in out[:3])
    assert out[3]["possession"] == {"id": 7, "team": 0}
    assert out[4]["possession"] == {"id": 7, "team": 0}
    assert out[5]["possession"] == {"id": 7, "team": 0}

    # Three interpolated frames are never credited.
    rows = [tracked(i, NEAR, source="interpolated", people=[person(7, PERSON)]) for i in range(3)]
    assert all(r["possession"] is None for r in list(assign(rows)))

    # An interpolated frame cannot advance a one-frame run to a touch.
    seq = [tracked(0, NEAR, people=[person(7, PERSON)]),
           tracked(1, NEAR, source="interpolated", people=[person(7, PERSON)]),
           tracked(2, NEAR, source="interpolated", people=[person(7, PERSON)])]
    assert all(r["possession"] is None for r in list(assign(seq)))


def test_cut_frame_gap_and_identity_or_team_change_reset():
    rows = [tracked(i, NEAR, people=[person(7, PERSON)]) for i in range(3)]
    rows.append(tracked(3, NEAR, shot=1, people=[person(7, PERSON)]))  # cut
    rows.append(tracked(4, NEAR, shot=1, people=[person(7, PERSON)]))
    rows.append(tracked(6, NEAR, shot=1, people=[person(7, PERSON)]))  # source gap
    out = list(assign(rows))
    assert out[2]["possession"] == {"id": 7, "team": 0}
    assert out[3]["possession"] is None  # cut resets, count 1
    assert out[4]["possession"] is None  # count 2
    assert out[5]["possession"] is None  # frame gap resets, count 1

    changed = [
        tracked(0, NEAR, people=[person(7, PERSON)]),
        tracked(1, NEAR, people=[person(7, PERSON)]),
        tracked(2, NEAR, people=[person(8, PERSON)]),
        tracked(3, NEAR, people=[person(8, PERSON)]),
        tracked(4, NEAR, people=[person(8, PERSON, team=1)]),
        tracked(5, NEAR, people=[person(8, PERSON, team=1)]),
        tracked(6, NEAR, people=[person(8, PERSON, team=1)]),
    ]
    out = list(assign(changed))
    assert out[2]["possession"] is None
    assert out[4]["possession"] is None
    assert out[6]["possession"] == {"id": 8, "team": 1}


def test_original_tracked_rows_not_mutated_and_kept_untouched():
    row = tracked(0, NEAR, people=[person(7, PERSON)])
    row["extra"] = 5
    out = list(assign([row]))
    assert out[0] is not row
    assert out[0]["extra"] == 5
    assert out[0]["possession"] is None
    assert "possession" not in row


def test_pass_between_teammates_keeps_possession_and_updates_id():
    rows = [tracked(i, NEAR, people=[person(7, PERSON, team=0)]) for i in range(3)]
    rows += [tracked(i, NEAR, people=[person(8, PERSON, team=0)]) for i in range(3, 6)]
    out = list(assign(rows))
    assert out[2]["possession"] == {"id": 7, "team": 0}
    # During the new touch run, team possession holds with the old last touch.
    assert out[3]["possession"] == {"id": 7, "team": 0}
    assert out[4]["possession"] == {"id": 7, "team": 0}
    assert out[5]["possession"] == {"id": 8, "team": 0}


def test_turnover_to_opponent_flips_possession_on_established_touch():
    rows = [tracked(i, NEAR, people=[person(7, PERSON, team=0)]) for i in range(3)]
    rows += [tracked(i, NEAR, people=[person(8, PERSON, team=1)]) for i in range(3, 6)]
    out = list(assign(rows))
    assert out[2]["possession"] == {"id": 7, "team": 0}
    assert out[3]["possession"] == {"id": 7, "team": 0}
    assert out[4]["possession"] == {"id": 7, "team": 0}
    assert out[5]["possession"] == {"id": 8, "team": 1}


def test_shot_cut_resets_maintained_possession():
    rows = [tracked(i, NEAR, people=[person(7, PERSON, team=0)]) for i in range(3)]
    rows += [tracked(i, NEAR, shot=1, people=[person(7, PERSON, team=0)]) for i in range(3, 6)]
    out = list(assign(rows))
    assert out[2]["possession"] == {"id": 7, "team": 0}
    assert [r["possession"] for r in out[3:5]] == [None, None]
    assert out[5]["possession"] == {"id": 7, "team": 0}


def test_missing_ball_gap_holds_up_to_limit_then_resets():
    rows = [tracked(i, NEAR, people=[person(7, PERSON, team=0)]) for i in range(3)]
    # Frames 3..52 are 50 missing frames: possession holds.
    rows += [tracked(i, None, people=[person(7, PERSON, team=0)]) for i in range(3, 53)]
    # Frame 53 is the 51st missing frame: possession resets.
    rows += [tracked(53, None, people=[person(7, PERSON, team=0)])]
    out = list(assign(rows))
    assert out[2]["possession"] == {"id": 7, "team": 0}
    assert all(r["possession"] == {"id": 7, "team": 0} for r in out[3:53])
    assert out[53]["possession"] is None


def test_interpolated_ball_keeps_team_possession():
    rows = [tracked(i, NEAR, people=[person(7, PERSON, team=0)]) for i in range(3)]
    rows += [tracked(i, NEAR, source="interpolated", people=[]) for i in range(3, 5)]
    out = list(assign(rows))
    assert out[2]["possession"] == {"id": 7, "team": 0}
    assert out[3]["possession"] == {"id": 7, "team": 0}
    assert out[4]["possession"] == {"id": 7, "team": 0}
