def test_fold_does_not_choose_cutoff_on_held_out_match():
    from experiments.candidate_experiments import cross_validate

    frames = {s: {"boxes": [[0, 0, 2, 2]]} for s in "ab"}
    predictions = {"a": [[0, 0, 2, 2, .3]], "b": [[0, 0, 2, 2, .8]]}
    scores = cross_validate([["a"], ["b"]], frames, predictions)
    assert [row["cutoff"] for row in scores["folds"]] == [.8, .3]
    assert (scores["tp"], scores["fp"], scores["fn"]) == (1, 0, 1)


def test_flip_fusion_preserves_unmatched_and_rewards_agreement():
    from experiments.candidate_experiments import fuse

    a = [[0, 0, 2, 2, .8], [20, 0, 22, 2, .6]]
    b = [[21, 0, 23, 2, .6], [40, 0, 42, 2, .4]]
    result = fuse(a, b)
    assert sorted(p[4] for p in result) == [.2, .4, .6]
    assert max(result, key=lambda x: x[4])[:4] == [20, 0, 22, 2]


def test_agreement_uses_nearby_detections_only():
    from experiments.candidate_experiments import agreement

    boxes = [[0, 0, 2, 2, .4], [30, 0, 32, 2, .2]]
    result = agreement(boxes, [[40, 0, 42, 2, .8]])
    assert result[0][4] == .02
    assert result[1][4] == .4


def test_second_detector_only_needed_for_borderline_scores():
    from experiments.candidate_experiments import needs_check

    assert not needs_check([])
    assert not needs_check([[0, 0, 1, 1, .009]])
    assert needs_check([[0, 0, 1, 1, .1]])
    assert not needs_check([[0, 0, 1, 1, .4]])
