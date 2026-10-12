import pytest

from eval.judge import JudgeScore, _parse_score


def test_parse_score_accepts_valid_json():
    score = _parse_score(
        '{"faithfulness": 5, "relevance": 4, "completeness": 3, '
        '"rationale": "Supported by the context."}'
    )

    assert score == JudgeScore(5, 4, 3, "Supported by the context.")
    assert score.overall == 4


def test_parse_score_rejects_out_of_range_values():
    with pytest.raises(ValueError, match="between 1 and 5"):
        _parse_score('{"faithfulness": 6, "relevance": 4, "completeness": 3}')


def test_parse_score_rejects_non_json():
    with pytest.raises(ValueError, match="non-JSON"):
        _parse_score("I cannot score this.")

