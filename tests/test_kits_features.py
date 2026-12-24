import numpy as np

from kits.features import rgb_feature
from possession import assign_kits

# HSV (36, 40, 200): the old green-dominance filter kept this pale pitch colour.
PITCH = np.array([194, 200, 169], np.uint8)
CLARET = np.array([120, 30, 50], np.uint8)
YELLOW = np.array([230, 210, 30], np.uint8)


def _torso_crop(jersey):
    crop = np.empty((40, 40, 3), np.uint8)
    crop[:] = PITCH
    crop[:, 15:25] = jersey
    return crop


def test_bright_yellow_torso_is_not_masked_and_pitch_is_removed():
    pure = rgb_feature(np.full((40, 40, 3), YELLOW, np.uint8))
    mixed = rgb_feature(_torso_crop(YELLOW))
    np.testing.assert_allclose(pure, YELLOW / 255, atol=.02)
    np.testing.assert_allclose(mixed, YELLOW / 255, atol=.02)

    claret_mixed = rgb_feature(_torso_crop(CLARET))
    np.testing.assert_allclose(claret_mixed, CLARET / 255, atol=.02)


def test_claret_vs_yellow_synthetic_crops_split_evenly_with_outlier_frames():
    dark = np.full((40, 40, 3), 20, np.uint8)
    bright = np.full((40, 40, 3), 245, np.uint8)
    tracks = [("claret", i) for i in range(5)] + [("yellow", i) for i in range(5)]
    rows = []
    for frame in range(5):
        people = []
        for j, (kind, _) in enumerate(tracks):
            if frame == 0:
                crop = dark
            elif frame == 1:
                crop = bright
            else:
                crop = _torso_crop(CLARET if kind == "claret" else YELLOW)
            people.append(dict(id=j + 1, role="player", team=None,
                               xyxy=[j * 20, 0, j * 20 + 10, 20],
                               kit_rgb=rgb_feature(crop).tolist()))
        rows.append(dict(frame=frame, shot=0, balls=[], people=people))

    out = assign_kits(rows)
    teams = {p["id"]: p["team"] for p in out[-1]["people"]}
    claret_teams = {teams[i] for i in range(1, 6)}
    yellow_teams = {teams[i] for i in range(6, 11)}
    assert len(claret_teams) == 1 and len(yellow_teams) == 1
    assert claret_teams != yellow_teams
    assert all(p["team"] == teams[p["id"]]
               for row in out for p in row["people"])


def test_white_vs_navy_with_neon_outlier_tracks_splits_cleanly():
    white = [.92, .92, .92]
    navy = [.06, .08, .22]
    neon = [.1, 1.0, .2]
    people = []
    for j, kit in enumerate([white] * 10 + [navy] * 10 + [neon] * 2):
        people.append(dict(id=j + 1, role="player", team=None,
                           xyxy=[j * 20, 0, j * 20 + 10, 20], kit_rgb=kit))
    rows = [dict(frame=frame, shot=0, balls=[],
                 people=[dict(p) for p in people]) for frame in range(2)]

    out = assign_kits(rows)
    teams = [p["team"] for p in out[0]["people"]]
    white_teams = set(teams[:10])
    navy_teams = set(teams[10:20])
    assert len(white_teams) == 1 and len(navy_teams) == 1
    assert white_teams != navy_teams
    counts = {t: teams.count(t) for t in (0, 1)}
    assert min(counts.values()) >= .4 * len(teams)
