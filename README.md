# AI News Credibility Checker

A full-stack AI web app that reads a news headline or article and tells you
how credible it looks. Paste text, and the model returns a credibility
score out of 100, a verdict (Likely Real, Uncertain, or Likely Fake), the
exact words that pushed the decision each way, a clickbait score, and
readability statistics.

## How it works

- **Model:** TF-IDF features (word unigrams + bigrams, sublinear scaling,
  English stop words removed) feeding a Logistic Regression classifier,
  built with scikit-learn.
- **Training data:** 96 labeled examples bundled in
  `backend/app/training_data.py`, half written in neutral reporting style
  and half in sensational fake-news style. The model trains at startup, so
  there is no separate training step to run.
- **Honest accuracy:** before training the served model on all data, the
  app trains on an 80 percent split and measures accuracy on the held-out
  20 percent. On the bundled set that hold-out accuracy is **90 percent**.
  This is a demonstration dataset, so treat the score as a prompt to verify
  the source, not as proof that something is true or false.
- **Explainability:** for every prediction the API lists the words with
  the strongest pull toward "real" and toward "fake", computed as each
  word's TF-IDF weight in your text multiplied by its learned coefficient.
- **Clickbait score:** a transparent heuristic combining sensational terms
  (secret, miracle, banned, shocking, and similar), ALL-CAPS words, and
  exclamation marks.

## Project structure

```
ai-news-credibility-checker/
  backend/
    app/
      main.py            FastAPI app and routes
      classifier.py      TF-IDF + Logistic Regression model and scoring
      training_data.py   Bundled labeled dataset
  frontend/
    index.html           Single page UI
    style.css
    app.js               Calls the API and renders results
  tests/
    test_classifier.py   Model behaviour tests
    test_api.py          API endpoint tests
  examples/
    sample_requests.md   Ready to run curl commands
  requirements.txt
  LICENSE
```

## Run it locally

```bash
git clone https://github.com/Mohit333707/ai-news-credibility-checker.git
cd ai-news-credibility-checker
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd backend
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000 in your browser.

## API

| Method | Route                | What it does                              |
| ------ | -------------------- | ----------------------------------------- |
| GET    | `/api/health`        | Service status                            |
| GET    | `/api/model-info`    | Model type, training size, hold-out score |
| POST   | `/api/analyze`       | Analyze one text: `{"text": "..."}`       |
| POST   | `/api/analyze/batch` | Analyze up to 20 texts at once            |

Example response from `POST /api/analyze`:

```json
{
  "verdict": "Likely Fake",
  "credibility_score": 13,
  "probability_real": 0.1349,
  "probability_fake": 0.8651,
  "clickbait_score": 88,
  "sensational_terms": ["banned", "cure", "exposed", "miracle", "secret"],
  "signals_toward_real": [],
  "signals_toward_fake": [
    {"word": "secret", "weight": 0.2941},
    {"word": "terrifying", "weight": 0.1912}
  ],
  "readability": {
    "word_count": 23,
    "sentence_count": 2,
    "avg_sentence_length": 11.5,
    "long_word_ratio": 0.261
  }
}
```

Interactive API docs are available at http://127.0.0.1:8000/docs while the
server is running.

## Tests

```bash
python -m pytest tests -q
```

14 tests cover the classifier (real vs fake separation, clickbait
detection, signal words, probability sanity, hold-out accuracy) and the
API (health, model info, single and batch analysis, input validation,
frontend serving).

## Ideas to extend

- Swap the bundled dataset for a real labeled corpus such as LIAR or
  FakeNewsNet and retrain without changing the API.
- Add source reputation checks and reverse image search.
- Track score history per user with a small SQLite database.

## License

MIT, see [LICENSE](LICENSE).
