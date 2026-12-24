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

def test_second_person_in_reach_vetoes_even_unknown_role():
    for other in [
        person(8, [104, 100, 124, 200], role=None, team=None),
        person(8, [104, 100, 124, 200], role="referee", team=None),
        person(8, [104, 100, 124, 200], role="player", team=1),
     ]:
        rows = [tracked(i, NEAR, people=[person(7, PERSON), other]) for i in range(4)]
        assert all(r["possession"] is None for r in list(assign(rows)))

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

def test_pass_between_teammates_keeps_possession_and_updates_id():
    rows = [tracked(i, NEAR, people=[person(7, PERSON, team=0)]) for i in range(3)]
    rows += [tracked(i, NEAR, people=[person(8, PERSON, team=0)]) for i in range(3, 6)]
    out = list(assign(rows))
    assert out[2]["possession"] == {"id": 7, "team": 0}
    # During the new touch run, team possession holds with the old last touch.
    assert out[3]["possession"] == {"id": 7, "team": 0}
    assert out[4]["possession"] == {"id": 7, "team": 0}
    assert out[5]["possession"] == {"id": 8, "team": 0}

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
