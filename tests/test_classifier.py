import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.classifier import NewsCredibilityClassifier  # noqa: E402

clf = NewsCredibilityClassifier()

REAL_TEXT = (
    "The finance ministry said tax collections rose 9 percent in the "
    "quarter, according to official data released on Monday. Officials "
    "added that the figures will be reviewed by the committee next week."
)
FAKE_TEXT = (
    "SHOCKING secret miracle cure banned by doctors!!! They do not want "
    "you to know this terrifying hidden truth, share before it is deleted!"
)


def test_real_style_text_scores_high():
    result = clf.analyze(REAL_TEXT)
    assert result["verdict"] == "Likely Real"
    assert result["credibility_score"] >= 65


def test_fake_style_text_scores_low():
    result = clf.analyze(FAKE_TEXT)
    assert result["verdict"] == "Likely Fake"
    assert result["credibility_score"] <= 35


def test_clickbait_detects_sensational_terms():
    result = clf.analyze(FAKE_TEXT)
    assert result["clickbait_score"] > 40
    assert "secret" in result["sensational_terms"]
    assert "miracle" in result["sensational_terms"]


def test_signal_words_explain_decision():
    fake = clf.analyze(FAKE_TEXT)
    assert fake["signals_toward_fake"]
    real = clf.analyze(REAL_TEXT)
    assert real["signals_toward_real"]


def test_probabilities_sum_to_one():
    result = clf.analyze(REAL_TEXT)
    total = result["probability_real"] + result["probability_fake"]
    assert abs(total - 1.0) < 0.001


def test_readability_counts_words():
    result = clf.analyze(REAL_TEXT)
    assert result["readability"]["word_count"] > 20
    assert result["readability"]["sentence_count"] == 2


def test_holdout_accuracy_is_reported_and_strong():
    assert clf.training_size >= 90
    assert clf.holdout_accuracy >= 0.8


def test_empty_text_rejected():
    try:
        clf.analyze("   ")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
