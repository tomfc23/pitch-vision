import json

import pytest


def test_offline_summary_separates_unseen_and_unknown(tmp_path):
    from possession import main

    src, dst = tmp_path / "input", tmp_path / "output"
    person = dict(id=7, team=0, role="player", xyxy=[10, 10, 30, 70])
    ball = dict(xyxy=[18, 68, 22, 72], confidence=.7)
    rows = [dict(frame=i, shot=0, balls=[ball] if i != 4 else [], people=[person])
            for i in [1, 2, 3, 4, 5, 7]]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    args = [str(src), str(dst), "--frames", "10"]
    result = main(args)
    assert result == dict(processed=6, skipped=4, observed=5, interpolated=1,
                          missing=0, longest_gap=0, unknown=2, teams=[4, 0])
    output = [json.loads(line) for line in dst.read_text().splitlines()]
    assert [r["frame"] for r in output] == [1, 2, 3, 4, 5, 7]
    assert output[3]["possession"] == {"id": 7, "team": 0}
    assert output[3]["balls"] == []
    with pytest.raises(FileExistsError):
        main(args)


def test_bad_input_leaves_no_partial_output(tmp_path):
    from possession import main

    src, dst = tmp_path / "input", tmp_path / "output"
    row = json.dumps(dict(frame=3, shot=1, balls=[], people=[]))
    src.write_text(row + "\n" + row)
    with pytest.raises(ValueError, match="frame"):
        main([str(src), str(dst)])
    assert not dst.exists()
