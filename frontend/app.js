const SAMPLES = {
  real:
    "The central bank kept interest rates unchanged on Friday, officials " +
    "said, after data showed inflation easing to 4.6 percent in the " +
    "quarter. Analysts surveyed by the agency expect growth to remain " +
    "steady, according to the report published this morning.",
  fake:
    "SHOCKING secret exposed!!! This miracle cure was banned because " +
    "doctors hate it and big companies do not want you to know the " +
    "terrifying truth. Share this before they delete it forever!!!",
};

const $ = (id) => document.getElementById(id);

$("sample-real").addEventListener("click", () => {
  $("news-text").value = SAMPLES.real;
});
$("sample-fake").addEventListener("click", () => {
  $("news-text").value = SAMPLES.fake;
});

function chips(el, items, cls) {
  el.innerHTML = items.length
    ? items
        .map((i) => `<span class="chip ${cls}">${i.word} (${i.weight})</span>`)
        .join("")
    : '<span class="muted">None found</span>';
}

$("analyze-btn").addEventListener("click", async () => {
  const text = $("news-text").value.trim();
  const errorEl = $("error");
  errorEl.hidden = true;
  if (text.length < 10) {
    errorEl.textContent = "Please paste at least a full headline (10+ characters).";
    errorEl.hidden = false;
    return;
  }
  $("analyze-btn").disabled = true;
  $("analyze-btn").textContent = "Analyzing...";
  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!res.ok) throw new Error(`API returned ${res.status}`);
    const data = await res.json();

    $("result").hidden = false;
    $("verdict").textContent = data.verdict;
    $("probabilities").textContent =
      `Real ${(data.probability_real * 100).toFixed(1)}% · ` +
      `Fake ${(data.probability_fake * 100).toFixed(1)}%`;
    $("credibility-score").textContent = data.credibility_score;
    const bar = $("credibility-bar");
    bar.style.width = `${data.credibility_score}%`;
    bar.style.background =
      data.credibility_score >= 65
        ? "var(--good)"
        : data.credibility_score <= 35
          ? "var(--bad)"
          : "var(--warn)";

    chips($("signals-real"), data.signals_toward_real, "real");
    chips($("signals-fake"), data.signals_toward_fake, "fake");

    $("clickbait-score").textContent = data.clickbait_score;
    $("sensational").textContent = data.sensational_terms.length
      ? `Sensational terms: ${data.sensational_terms.join(", ")}`
      : "No sensational terms detected.";

    const r = data.readability;
    $("readability").innerHTML = [
      `Words: ${r.word_count}`,
      `Sentences: ${r.sentence_count}`,
      `Avg sentence length: ${r.avg_sentence_length} words`,
      `Long word ratio: ${(r.long_word_ratio * 100).toFixed(0)}%`,
    ]
      .map((line) => `<li>${line}</li>`)
      .join("");
  } catch (err) {
    errorEl.textContent = `Something went wrong: ${err.message}`;
    errorEl.hidden = false;
  } finally {
    $("analyze-btn").disabled = false;
    $("analyze-btn").textContent = "Check credibility";
  }
});
