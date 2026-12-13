"""News credibility classifier: TF-IDF features + Logistic Regression.

The model is trained at startup on the bundled demonstration dataset.
Alongside the label it reports which words pushed the decision each way,
a clickbait score based on sensational language, and basic readability
statistics, so the result is explainable instead of a bare label.
"""

from __future__ import annotations

import re
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .training_data import TRAINING_DATA

SENSATIONAL_TERMS = {
    "shocking", "secret", "miracle", "banned", "exposed", "terrifying",
    "conspiracy", "hidden", "leaked", "forbidden", "magic", "cure",
    "aliens", "guaranteed", "speechless", "stunned", "furious",
    "whistleblower", "cover", "hoax", "faked", "mind", "control",
}


def _build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                    stop_words="english",
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000, C=4.0, random_state=42)),
        ]
    )


class NewsCredibilityClassifier:
    """Trains once at startup and serves predictions with explanations."""

    def __init__(self) -> None:
        texts = [t for t, _ in TRAINING_DATA]
        labels = [y for _, y in TRAINING_DATA]

        # Honest hold-out estimate before training the served model on all data.
        x_train, x_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )
        eval_model = _build_pipeline().fit(x_train, y_train)
        self.holdout_accuracy = round(
            float(accuracy_score(y_test, eval_model.predict(x_test))), 4
        )
        self.training_size = len(texts)

        self.pipeline = _build_pipeline().fit(texts, labels)
        self.vectorizer: TfidfVectorizer = self.pipeline.named_steps["tfidf"]
        self.model: LogisticRegression = self.pipeline.named_steps["clf"]

    def _signal_words(self, text: str, top_n: int = 6) -> tuple[list[dict], list[dict]]:
        """Words in the text that pushed the score toward real or fake.

        Contribution of a term = its TF-IDF weight in this text multiplied
        by the learned coefficient for the "real" class.
        """
        row = self.vectorizer.transform([text]).tocoo()
        feature_names = self.vectorizer.get_feature_names_out()
        coefficients = self.model.coef_[0]
        contributions = []
        for idx, value in zip(row.col, row.data):
            term = feature_names[idx]
            if " " in term:  # keep explanations to single readable words
                continue
            contributions.append((term, float(value * coefficients[idx])))
        toward_real = sorted(
            (c for c in contributions if c[1] > 0), key=lambda c: -c[1]
        )[:top_n]
        toward_fake = sorted(
            (c for c in contributions if c[1] < 0), key=lambda c: c[1]
        )[:top_n]
        fmt = lambda pairs: [
            {"word": w, "weight": round(abs(v), 4)} for w, v in pairs
        ]
        return fmt(toward_real), fmt(toward_fake)

    @staticmethod
    def _clickbait_score(text: str) -> tuple[int, list[str]]:
        words = re.findall(r"[A-Za-z]+", text)
        lowered = [w.lower() for w in words]
        found = sorted({w for w in lowered if w in SENSATIONAL_TERMS})
        caps_words = sum(1 for w in words if len(w) > 2 and w.isupper())
        caps_ratio = caps_words / len(words) if words else 0.0
        exclamations = text.count("!")
        score = (
            min(len(found), 6) * 10
            + min(caps_ratio, 0.3) * 100
            + min(exclamations, 5) * 6
        )
        return int(min(round(score), 100)), found

    @staticmethod
    def _readability(text: str) -> dict:
        sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
        words = re.findall(r"[A-Za-z']+", text)
        word_count = len(words)
        sentence_count = max(len(sentences), 1)
        avg_sentence_length = round(word_count / sentence_count, 1)
        long_words = sum(1 for w in words if len(w) > 6)
        return {
            "word_count": word_count,
            "sentence_count": sentence_count,
            "avg_sentence_length": avg_sentence_length,
            "long_word_ratio": round(long_words / word_count, 3) if word_count else 0.0,
        }

    def analyze(self, text: str) -> dict:
        text = text.strip()
        if not text:
            raise ValueError("text must not be empty")
        prob_real = float(self.pipeline.predict_proba([text])[0][1])
        credibility = int(round(prob_real * 100))
        if credibility >= 65:
            verdict = "Likely Real"
        elif credibility <= 35:
            verdict = "Likely Fake"
        else:
            verdict = "Uncertain"
        toward_real, toward_fake = self._signal_words(text)
        clickbait, sensational = self._clickbait_score(text)
        return {
            "verdict": verdict,
            "credibility_score": credibility,
            "probability_real": round(prob_real, 4),
            "probability_fake": round(1 - prob_real, 4),
            "clickbait_score": clickbait,
            "sensational_terms": sensational,
            "signals_toward_real": toward_real,
            "signals_toward_fake": toward_fake,
            "readability": self._readability(text),
            "word_frequency_top": [
                {"word": w, "count": c}
                for w, c in Counter(
                    re.findall(r"[a-z]{4,}", text.lower())
                ).most_common(5)
            ],
        }
