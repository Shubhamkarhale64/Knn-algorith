import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knn.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Valid input ranges (taken from the training data, with a little headroom)
CGPA_MIN, CGPA_MAX = 0.0, 10.0
IQ_MIN, IQ_MAX = 0, 250

# Edit these labels to match what class 0 / class 1 mean in your model
LABELS = {
    0: {"title": "Unlikely to be placed", "emoji": "😕", "tone": "bad"},
    1: {"title": "Likely to be placed", "emoji": "🎉", "tone": "good"},
}

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KNN Predictor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --bg1: #1e1b4b; --bg2: #4338ca; --bg3: #7c3aed;
    --card: rgba(255,255,255,.96); --ink: #1f2937; --muted: #6b7280;
    --primary: #6366f1; --primary-d: #4f46e5;
    --good: #059669; --good-bg: #d1fae5; --bad: #dc2626; --bad-bg: #fee2e2;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; min-height: 100vh; font-family: "Poppins", system-ui, sans-serif;
    color: var(--ink); display: flex; align-items: center; justify-content: center;
    padding: 24px 16px;
    background: linear-gradient(135deg, var(--bg1), var(--bg2) 55%, var(--bg3));
    background-attachment: fixed;
  }
  .card {
    width: 100%; max-width: 460px; background: var(--card); border-radius: 24px;
    padding: 36px 32px; box-shadow: 0 25px 60px rgba(0,0,0,.35);
    animation: rise .6s ease both;
  }
  @keyframes rise { from { opacity: 0; transform: translateY(24px); } to { opacity: 1; transform: none; } }
  .badge {
    width: 64px; height: 64px; border-radius: 18px; margin: 0 auto 16px;
    display: grid; place-items: center; font-size: 30px; color: #fff;
    background: linear-gradient(135deg, var(--primary), var(--bg3));
    box-shadow: 0 10px 24px rgba(99,102,241,.45);
  }
  h1 { margin: 0; text-align: center; font-size: 1.6rem; }
  .sub { text-align: center; color: var(--muted); font-size: .9rem; margin: 6px 0 26px; }
  label { display: block; font-weight: 500; font-size: .85rem; margin: 0 0 6px; }
  .field { margin-bottom: 18px; }
  input[type=number] {
    width: 100%; padding: 13px 16px; font: inherit; border: 2px solid #e5e7eb;
    border-radius: 12px; background: #f9fafb; transition: .2s;
  }
  input:focus { outline: none; border-color: var(--primary); background: #fff;
    box-shadow: 0 0 0 4px rgba(99,102,241,.15); }
  .hint { color: var(--muted); font-size: .75rem; margin-top: 4px; }
  button {
    width: 100%; padding: 14px; border: 0; border-radius: 12px; cursor: pointer;
    font: inherit; font-weight: 600; font-size: 1rem; color: #fff; margin-top: 4px;
    background: linear-gradient(135deg, var(--primary), var(--primary-d));
    box-shadow: 0 8px 20px rgba(79,70,229,.4); transition: transform .15s, box-shadow .15s;
  }
  button:hover { transform: translateY(-2px); box-shadow: 0 12px 26px rgba(79,70,229,.5); }
  button:active { transform: translateY(0); }
  .result { margin-top: 22px; padding: 18px; border-radius: 16px; text-align: center;
    animation: rise .4s ease both; }
  .result.good { background: var(--good-bg); color: var(--good); }
  .result.bad  { background: var(--bad-bg);  color: var(--bad); }
  .result.err  { background: #fef3c7; color: #92400e; }
  .result .emoji { font-size: 2rem; }
  .result .title { font-weight: 700; font-size: 1.15rem; margin-top: 4px; }
  .result .conf { font-size: .85rem; margin-top: 4px; opacity: .85; }
  .bar { height: 8px; border-radius: 99px; background: rgba(0,0,0,.1); margin-top: 10px; overflow: hidden; }
  .bar > div { height: 100%; background: currentColor; border-radius: 99px; }
  footer { text-align: center; color: var(--muted); font-size: .75rem; margin-top: 22px; }
</style>
</head>
<body>
  <main class="card">
    <div class="badge">🧠</div>
    <h1>KNN Predictor</h1>
    <p class="sub">Enter the details below to get an instant prediction.</p>

    <form method="post" action="/">
      <div class="field">
        <label for="cgpa">CGPA</label>
        <input id="cgpa" name="cgpa" type="number" step="0.01"
               min="{{ cgpa_min }}" max="{{ cgpa_max }}" placeholder="e.g. 7.5"
               value="{{ values.cgpa }}" required>
        <div class="hint">Between {{ cgpa_min }} and {{ cgpa_max }}</div>
      </div>
      <div class="field">
        <label for="iq">IQ</label>
        <input id="iq" name="iq" type="number" step="1"
               min="{{ iq_min }}" max="{{ iq_max }}" placeholder="e.g. 110"
               value="{{ values.iq }}" required>
        <div class="hint">Between {{ iq_min }} and {{ iq_max }}</div>
      </div>
      <button type="submit">Predict</button>
    </form>

    {% if error %}
      <div class="result err"><div class="emoji">⚠️</div><div class="title">{{ error }}</div></div>
    {% elif result %}
      <div class="result {{ result.tone }}">
        <div class="emoji">{{ result.emoji }}</div>
        <div class="title">{{ result.title }}</div>
        {% if result.confidence is not none %}
          <div class="conf">Confidence: {{ result.confidence }}%</div>
          <div class="bar"><div style="width: {{ result.confidence }}%"></div></div>
        {% endif %}
      </div>
    {% endif %}

    <footer>Powered by K-Nearest Neighbours · Flask</footer>
  </main>
</body>
</html>
"""


def predict(cgpa: float, iq: float) -> dict:
    # DataFrame with named columns matches how the model was trained
    X = pd.DataFrame([[cgpa, iq]], columns=["cgpa", "iq"])
    pred = int(model.predict(X)[0])
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        confidence = round(float(max(proba)) * 100, 1)
    info = LABELS.get(pred, {"title": f"Class {pred}", "emoji": "🔎", "tone": "good"})
    return {"prediction": pred, "confidence": confidence, **info}


def parse_inputs(source):
    try:
        cgpa = float(source.get("cgpa", ""))
        iq = float(source.get("iq", ""))
    except (TypeError, ValueError):
        raise ValueError("Please enter valid numbers for CGPA and IQ.")
    if not (CGPA_MIN <= cgpa <= CGPA_MAX):
        raise ValueError(f"CGPA must be between {CGPA_MIN} and {CGPA_MAX}.")
    if not (IQ_MIN <= iq <= IQ_MAX):
        raise ValueError(f"IQ must be between {IQ_MIN} and {IQ_MAX}.")
    return cgpa, iq


@app.route("/", methods=["GET", "POST"])
def index():
    result, error = None, None
    values = {"cgpa": "", "iq": ""}
    if request.method == "POST":
        values = {"cgpa": request.form.get("cgpa", ""), "iq": request.form.get("iq", "")}
        try:
            result = predict(*parse_inputs(request.form))
        except ValueError as e:
            error = str(e)
    return render_template_string(
        PAGE, result=result, error=error, values=values,
        cgpa_min=CGPA_MIN, cgpa_max=CGPA_MAX, iq_min=IQ_MIN, iq_max=IQ_MAX,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    try:
        return jsonify(predict(*parse_inputs(data)))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
