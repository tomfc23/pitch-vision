import pytest


def test_weak_candidates_need_two_sided_support_inside_clip():
    from experiments.motion import temporal
    weak = (50, 20, .09)
    frames = [[(30, 20, .07)], [weak], [(70, 20, .06)], [], [(250, 20, .1)]]
    assert temporal(frames) == [[], [weak], [], [], []]
    assert temporal([[(100, 100, .2), (120, 80, .5)]]) == [[(120, 80, .5)]]


def test_scoring_separates_unknown_absent_and_duplicate_balls():
    from experiments.motion import score
    a = (10, 10, .4)
    truth = [[0, 10], [60, 10], [80, 10], None, [], [0, 10]]
    result = score(truth, [[a, a], [a], [], [a], [a], []])
    assert result == dict(visible=4, absent=1, unknown=1, hits=1, false_positives=3,
                          longest_miss=2)


def test_candidate_ceiling_separates_missing_boxes_from_selection_errors():
    from experiments.motion import evaluate
    frames = {"clip": [[(20, 20, .4), (70, 70, .08)], [], [(12, 12, .45)]]}
    results = evaluate(frames, {"clip": [[70, 70], [40, 40], [12, 12]]})
    assert results["all_005"]["hits"] == 2
    assert results["top1_005"]["hits"] == 1
    assert results["top1"]["hits"] == results["temporal"]["hits"] == 1


def test_low_threshold_control_keeps_one_unsupported_weak_ball():
    from experiments.motion import evaluate
    result = evaluate({"a": [[(16, 20, .07), (80, 90, .09)]]}, {"a": [[80, 90]]})
    assert result["top1_005"]["hits"] == 1
    assert result["top1_005"]["false_positives"] == 0
    assert result["temporal"]["hits"] == 0


def test_validation_windows_use_explicit_frame_indices_and_exclude_context():
    from experiments.motion import validation_windows
    assert list(validation_windows({"24732": [None, None, [30, 10], [], [], None, None]})) == [
        ("24732", 615, 7)]
    with pytest.raises(ValueError):
        list(validation_windows({"24732": [[], [], None, None]}))
