"""Streamlit demo of the final IMDB sentiment model: TF-IDF (1-2 grams) + Logistic Regression.

Everything that can be derived from the saved model (predictions, per-word contributions, top
features) is computed here. Figures that need the dataset or the other models of the notebook
(confusion matrix, model comparison, negation test, phrase counts) are copied from the notebook.
UI in English and Spanish; example reviews stay in English because the model only knows English.
"""

import html
import re
from collections import Counter
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "modelo_final_lr.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer_tfidf_final.pkl"
NOTEBOOK_FILE = "imdb_sentiment_analysis.ipynb"
GITHUB_URL = "https://github.com/diego-marteR/imdb-sentiment-analysis"

POS_RGB, NEG_RGB = (46, 125, 50), (198, 40, 40)
POS_HEX, NEG_HEX = "#2E7D32", "#C62828"

# key -> (short label, full text, expected label or None when there is no correct answer)
CLEAR_EXAMPLES = {
    "pos": ("Wonderful, superb",
            "This movie was absolutely wonderful, the acting was superb and I loved every minute.", "positive"),
    "neg": ("Worst film ever",
            "Worst film I have ever seen. A complete waste of time, boring and badly acted.", "negative"),
}
NEGATION_EXAMPLES = {
    "not_bad": ("not bad", "This movie is not bad.", None),
    "isnt_bad": ("isn't bad at all", "Honestly, this movie isn't bad at all.", "positive"),
    "dont_think": ("don't think it was good", "I don't think this movie was good.", "negative"),
    "not_good": ("not a good movie", "This was not a good movie.", "negative"),
    "mixed": ("not great, not terrible", "It wasn't great, but it wasn't terrible either.", None),
}
EXAMPLES = {**CLEAR_EXAMPLES, **NEGATION_EXAMPLES}
EXPECTED = {text: exp for _, text, exp in EXAMPLES.values()}
SPECIAL_NOTE = {"This movie is not bad.": "lukewarm",
                "It wasn't great, but it wasn't terrible either.": "mixed"}
NOT_BAD = NEGATION_EXAMPLES["not_bad"][1]
ISNT_BAD = NEGATION_EXAMPLES["isnt_bad"][1]
WONDERFUL = CLEAR_EXAMPLES["pos"][1]
CORPUS_ARTIFACTS = ["today", "especially"]

NEGATION_RE = re.compile(r"\b(?:not|no|never|nor|cannot)\b|\w+n['’]t\b", re.IGNORECASE)

# ---------------------------------------------------------------- figures from the notebook
# Saved model on the test split (notebook, section 10). Rows: actual, columns: predicted;
# order negative, positive.
CONFUSION = [[4381, 559], [421, 4556]]
METRICS = {"Accuracy": 0.9012, "Precision": 0.8907, "Recall": 0.9154, "F1": 0.9029}

# (model, representation, text, accuracy, F1); same 80/20 split. First row is the final model.
COMPARISON = [
    ("Logistic Regression", "TF-IDF (1,2)", "raw", 0.9012, 0.9029),
    ("Logistic Regression", "TF-IDF (1,2)", "cleaned", 0.9006, 0.9023),
    ("Logistic Regression", "TF-IDF (1,2)", "lemmatized", 0.8969, 0.8983),
    ("Linear SVM", "TF-IDF (1,2)", "lemmatized", 0.8942, 0.8951),
    ("Logistic Regression", "TF-IDF (1,1)", "lemmatized", 0.8927, 0.8945),
    ("Linear SVM", "TF-IDF (1,1)", "lemmatized", 0.8887, 0.8897),
    ("Naive Bayes", "TF-IDF (1,2)", "lemmatized", 0.8674, 0.8696),
    ("Logistic Regression", "Word2Vec (mean, 100d)", "lemmatized", 0.8629, 0.8643),
    ("Naive Bayes", "TF-IDF (1,1)", "lemmatized", 0.8613, 0.8620),
    ("Random Forest", "TF-IDF (1,2)", "lemmatized", 0.8589, 0.8597),
    ("Random Forest", "TF-IDF (1,1)", "lemmatized", 0.8537, 0.8543),
]

# Negation test (notebook, section 7): NB, LR, Linear SVM and RF on lemmatized TF-IDF (1,2).
# (sentence, expected, predictions in that model order)
NEGATION_TEST = [
    ("This movie isn't bad.", "positive", ["negative"] * 4),
    ("This movie is not bad.", "positive", ["negative"] * 4),
    ("not bad", "positive", ["negative"] * 4),
    ("I don't think this movie was good", "negative", ["positive"] * 4),
    ("This was not a good movie", "negative", ["negative", "negative", "negative", "positive"]),
]
NEGATION_MODELS = ["NB", "LR", "SVM", "RF"]

# Reviews containing each phrase and % positive (notebook, end of section 9, "¿El modelo o los
# datos?"), deduplicated dataset (49,582 reviews), lowercased text. "bad" is r"\bbad\b",
# "not bad" is r"\bnot bad\b"; the notebook uses this exact string for negated "good":
NEGATED_GOOD_RE = r"(?:\bnot|n't)\s+(?:very\s+|that\s+|so\s+|a\s+|really\s+|too\s+)?good\b"
PHRASES = [("bad", 11667, 25.26), ("not bad", 280, 35.71), ("negated_good", 1006, 22.47)]

TEXTS = {
    "en": {
        "title": "IMDB review sentiment classifier",
        "subtitle": "TF-IDF (1–2 grams) + Logistic Regression, trained on 39,665 IMDB reviews. "
                    "90.1% accuracy on 9,917 held-out reviews.",
        "date": "December 2026",
        "input": "Review (English)",
        "placeholder": "Write a review in English, e.g. The plot was thin, but I couldn't stop watching.",
        "analyze": "Analyze",
        "try": "Try an example:",
        "clear": "Clear",
        "negations": "Negations",
        "prediction": "Prediction",
        "sent": {"positive": "Positive", "negative": "Negative"},
        "sent_lower": {"positive": "positive", "negative": "negative"},
        "probability": "{} probability",
        "expected": "Expected: {}. {}",
        "correct": "Correct.", "incorrect": "Incorrect.",
        "legend": "Green pushes towards positive, red towards negative. "
                  "Hover over a word to see its contribution.",
        "note_negation": "Contains a negation ({}); the model scores words independently and often "
                         "misreads negations.",
        "note_lukewarm": "\"Not bad\" is closer to a 5–6/10, a rating the dataset excludes; 64.29% of "
                         "the reviews containing \"not bad\" are negative.",
        "note_mixed": "Mixed opinion; there is no correct label for this one.",
        "no_vocab": "None of these words are in the model's vocabulary. The model was trained on "
                    "English reviews.",
        "top5": "Top 5 features by absolute contribution",
        "feature": "Feature", "contribution": "Contribution",
        "tfidf": "TF-IDF", "coefficient": "Coefficient",
        "other": "Other features", "intercept": "Intercept",
        "decision": "Decision score (> 0 = positive)",
        "contrib_caption": "Contribution = TF-IDF value × coefficient.",
        "tabs": ["Metrics", "What it learned", "Limitations", "Notes"],
        "metrics_caption": "Test set, 9,917 reviews. Precision, recall and F1 for the positive class.",
        "confusion": "Confusion matrix (test set, 9,917 reviews)",
        "actual": "Actual {}", "predicted": "Predicted {}",
        "comparison": "Model comparison (same 80/20 split)",
        "cmp_cols": ["Model", "Representation", "Text", "Accuracy", "F1"],
        "final": " (final)",
        "text_kind": {"raw": "raw", "cleaned": "cleaned", "lemmatized": "lemmatized"},
        "mean": "mean",
        "top_pos": "20 most positive features", "top_neg": "20 most negative features",
        "artifacts": "\"today\" ({}) and \"especially\" ({}) rank high because of correlations in "
                     "the corpus, not because of their meaning.",
        "lim_intro": "Bag-of-words models add up independent word weights, so they cannot tell what "
                     "a negation applies to. In the notebook's negation test, 3 of 20 predictions "
                     "were correct (4 models × 5 sentences; Naive Bayes, Logistic Regression, "
                     "Linear SVM and Random Forest on TF-IDF 1–2).",
        "sentence": "Sentence", "expected_col": "Expected",
        "n_correct": "Correct (notebook models)", "app_model": "This app's model",
        "model_legend": "NB = Naive Bayes, LR = Logistic Regression, SVM = Linear SVM, "
                        "RF = Random Forest.",
        "app_model_note": "The four notebook models were trained on lemmatized text; this app's "
                          "model uses TF-IDF (1–2) on raw text and gets {} of 5 right on the same "
                          "sentences.",
        "breakdown": "Breakdown of \"This movie is not bad.\"",
        "breakdown_note": "The coefficient of \"bad\" ({}) is much larger in magnitude than that of "
                          "\"not bad\" ({}).",
        "not_bad_label": "In the notebook test, \"not bad\" was labelled positive; the demo treats "
                         "it as ambiguous (5–6/10).",
        "regex_note": "Negated good = reviews matching `{}` (lowercased text).",
        "confidence": "The model is more confident when it gets \"{}\" wrong ({}% negative) than "
                      "when it gets \"{}\" right ({}% positive).",
        "model_or_data": "Model or data?",
        "phrase_cols": ["Reviews containing", "Reviews", "% positive"],
        "negated_good": "negated good (not good, isn't very good…)",
        "model_or_data_text": "The dataset only contains reviews rated 1–4 (negative) or 7–10 "
                              "(positive); ratings 5–6 are excluded. \"Not bad\" appears mostly in "
                              "negative reviews (\"the acting was not bad, but…\"), so the model "
                              "learned it as less negative than \"bad\", not as positive. \"I don't "
                              "think this movie was good\" is a model error: it cannot link "
                              "\"don't\" to \"good\".",
        "notes": [
            "**Duplicates.** The dataset has 418 exact duplicates, removed before the train/test "
            "split. Without that step, 134 test reviews would be exact copies of training reviews.",
            "**Preprocessing.** Raw, cleaned and lemmatized text differ by at most 0.42 pp of "
            "accuracy, inside the 95% margin of error (±0.59 pp). The final model uses raw text, "
            "so inference needs no preprocessing.",
            "**Next step.** A Transformer (DistilBERT) that reads words in context.",
        ],
    },
    "es": {
        "title": "Clasificador de sentimiento de reseñas de IMDB",
        "subtitle": "TF-IDF (1–2 gramas) + Regresión Logística, entrenado con 39.665 reseñas de "
                    "IMDB. 90,1% de accuracy sobre 9.917 reseñas de test.",
        "date": "diciembre 2026",
        "input": "Reseña (en inglés)",
        "placeholder": "Escribe una reseña en inglés, p. ej. The plot was thin, but I couldn't stop watching.",
        "analyze": "Analizar",
        "try": "Prueba un ejemplo:",
        "clear": "Claras",
        "negations": "Negaciones",
        "prediction": "Predicción",
        "sent": {"positive": "Positiva", "negative": "Negativa"},
        "sent_lower": {"positive": "positiva", "negative": "negativa"},
        "probability": "{} de probabilidad",
        "expected": "Esperado: {}. {}",
        "correct": "Acierto.", "incorrect": "Fallo.",
        "legend": "Verde empuja hacia positiva, rojo hacia negativa. "
                  "Pasa el ratón por una palabra para ver su contribución.",
        "note_negation": "Contiene una negación ({}); el modelo puntúa cada palabra por separado y "
                         "suele fallar con las negaciones.",
        "note_lukewarm": "«Not bad» está más cerca de un 5–6/10, una nota que el dataset excluye; "
                         "el 64,29% de las reseñas que contienen «not bad» son negativas.",
        "note_mixed": "Opinión mixta; aquí no hay una etiqueta correcta.",
        "no_vocab": "Ninguna de estas palabras está en el vocabulario del modelo. El modelo se "
                    "entrenó con reseñas en inglés.",
        "top5": "Las 5 features con mayor contribución absoluta",
        "feature": "Feature", "contribution": "Contribución",
        "tfidf": "TF-IDF", "coefficient": "Coeficiente",
        "other": "Resto de features", "intercept": "Intercepto",
        "decision": "Puntuación de decisión (> 0 = positiva)",
        "contrib_caption": "Contribución = valor TF-IDF × coeficiente.",
        "tabs": ["Métricas", "Qué aprendió", "Limitaciones", "Notas"],
        "metrics_caption": "Test, 9.917 reseñas. Precision, recall y F1 de la clase positiva.",
        "confusion": "Matriz de confusión (test, 9.917 reseñas)",
        "actual": "Real {}", "predicted": "Predicha {}",
        "comparison": "Comparación de modelos (mismo split 80/20)",
        "cmp_cols": ["Modelo", "Representación", "Texto", "Accuracy", "F1"],
        "final": " (final)",
        "text_kind": {"raw": "original", "cleaned": "limpio", "lemmatized": "lematizado"},
        "mean": "media",
        "top_pos": "20 features más positivas", "top_neg": "20 features más negativas",
        "artifacts": "\"today\" ({}) y \"especially\" ({}) aparecen arriba por correlaciones del "
                     "corpus, no por su significado.",
        "lim_intro": "Los modelos bag-of-words suman pesos de palabras independientes, así que no "
                     "saben a qué afecta una negación. En el test de negaciones del notebook "
                     "acertaron 3 de 20 predicciones (4 modelos × 5 frases; Naive Bayes, Logistic "
                     "Regression, Linear SVM y Random Forest sobre TF-IDF 1–2).",
        "sentence": "Frase", "expected_col": "Esperado",
        "n_correct": "Aciertos (modelos del notebook)", "app_model": "Modelo de la app",
        "model_legend": "NB = Naive Bayes, LR = Logistic Regression, SVM = Linear SVM, "
                        "RF = Random Forest.",
        "app_model_note": "Los cuatro modelos del notebook se entrenaron con texto lematizado; el "
                          "modelo de la app usa TF-IDF (1–2) sobre texto original y acierta {} de 5 "
                          "con las mismas frases.",
        "breakdown": "Desglose de \"This movie is not bad.\"",
        "breakdown_note": "El coeficiente de \"bad\" ({}) es mucho mayor en valor absoluto que el de "
                          "\"not bad\" ({}).",
        "not_bad_label": "En el test del notebook, \"not bad\" se etiquetó como positiva; la demo "
                         "lo trata como ambiguo (5–6/10).",
        "regex_note": "Good negado = reseñas que cumplen `{}` (texto en minúsculas).",
        "confidence": "El modelo está más seguro cuando falla \"{}\" ({}% negativa) que cuando "
                      "acierta \"{}\" ({}% positiva).",
        "model_or_data": "¿El modelo o los datos?",
        "phrase_cols": ["Reseñas que contienen", "Reseñas", "% positivas"],
        "negated_good": "good negado (not good, isn't very good…)",
        "model_or_data_text": "El dataset solo contiene reseñas con nota 1–4 (negativas) o 7–10 "
                              "(positivas); las notas 5–6 están excluidas. \"Not bad\" aparece "
                              "sobre todo en reseñas negativas (\"the acting was not bad, but…\"), "
                              "así que el modelo lo aprendió como menos negativo que \"bad\", no "
                              "como positivo. \"I don't think this movie was good\" sí es un error "
                              "del modelo: no conecta \"don't\" con \"good\".",
        "notes": [
            "**Duplicados.** El dataset tiene 418 duplicados exactos, eliminados antes del split "
            "train/test. Sin ese paso, 134 reseñas de test serían copias exactas de reseñas de "
            "entrenamiento.",
            "**Preprocesado.** Texto original, limpio y lematizado difieren como mucho 0,42 pp de "
            "accuracy, dentro del margen de error al 95% (±0,59 pp). El modelo final usa el texto "
            "original, así que la inferencia no necesita preprocesado.",
            "**Siguiente paso.** Un Transformer (DistilBERT) que lea las palabras en contexto.",
        ],
    },
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');
.review {font-family: 'Source Serif 4', Georgia, serif; font-size: 1.2rem; line-height: 1.8;
         padding: 0.8rem 0 0.2rem;}
.review .w {padding: 0.05rem 0.15rem; border-radius: 3px;}
.block-container {padding-top: 2rem;}
</style>
"""


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def contributions(text, model, vectorizer):
    """Per-feature contribution (TF-IDF value x coefficient) to the decision score."""
    vec = vectorizer.transform([text])
    idx = vec.nonzero()[1]
    names = vectorizer.get_feature_names_out()[idx]
    contrib = vec.toarray()[0, idx] * model.coef_[0][idx]
    df = pd.DataFrame({"feature": names, "contribution": contrib})
    return df.reindex(df["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def word_scores(text, contrib, vectorizer):
    """Spread feature contributions back onto the words of the original text.

    A unigram's contribution goes to its word; a bigram's contribution is split between its two
    words. If a feature appears several times, its contribution is shared equally between them.
    Returns a list of (start, end, score) spans over the original text.
    """
    pattern = re.compile(vectorizer.token_pattern)
    spans = [(m.start(), m.end(), m.group(0)) for m in pattern.finditer(text)]
    tokens = [t.lower() if vectorizer.lowercase else t for _, _, t in spans]
    bigrams = [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
    counts = Counter(tokens) + Counter(bigrams)
    contrib_map = dict(zip(contrib["feature"], contrib["contribution"]))

    scores = [0.0] * len(tokens)
    for i, tok in enumerate(tokens):
        if tok in contrib_map:
            scores[i] += contrib_map[tok] / counts[tok]
    for i, bg in enumerate(bigrams):
        if bg in contrib_map:
            share = contrib_map[bg] / counts[bg] / 2
            scores[i] += share
            scores[i + 1] += share
    return [(s, e, score) for (s, e, _), score in zip(spans, scores)]


def highlight_html(text, spans):
    """The review with each word shaded green/red by its score (only words above 20% of the max)."""
    max_abs = max([abs(sc) for _, _, sc in spans] + [1.0])
    parts, pos = [], 0
    for start, end, score in spans:
        parts.append(html.escape(text[pos:start]))
        word = html.escape(text[start:end])
        strength = min(abs(score) / max_abs, 1.0)
        alpha = 0.15 + 0.7 * strength
        if strength < 0.2:
            parts.append(word)
        else:
            r, g, b = POS_RGB if score > 0 else NEG_RGB
            parts.append(f"<span class='w' style='background: rgba({r},{g},{b},{alpha:.2f})' "
                         f"title='{score:+.2f}'>{word}</span>")
        pos = end
    parts.append(html.escape(text[pos:]))
    return f"<div class='review'>{''.join(parts)}</div>"


def find_negations(text):
    return sorted({m.group(0).lower() for m in NEGATION_RE.finditer(text)})


def set_review(text):
    st.session_state.review = text


def analyze():
    st.session_state.analyzed = st.session_state.review


def pick_example(group):
    """Load the chosen example into the text box, analyze it, and clear both selections."""
    key = st.session_state[group]
    if key is None:
        return
    text = EXAMPLES[key][1]
    set_review(text)
    st.session_state.analyzed = text
    st.session_state.pills_clear = st.session_state.pills_neg = None


def fmt(x, decimals=2, sign=False):
    """Format a number with the thousands/decimal separators of the current language."""
    s = f"{x:{'+' if sign else ''},.{decimals}f}"
    return s.translate(str.maketrans(",.", ".,")) if lang == "es" else s


def probabilities(text):
    return dict(zip(model.classes_, model.predict_proba(vectorizer.transform([text]))[0]))


def table(df, numeric_cols=()):
    """Show a DataFrame of preformatted strings, with numeric columns right-aligned."""
    config = {c: st.column_config.TextColumn(alignment="right") for c in numeric_cols}
    st.dataframe(df, hide_index=True, column_config=config)


def coef_chart(df, color):
    return (
        alt.Chart(df)
        .mark_bar(color=color)
        .encode(
            x=alt.X("coefficient:Q", title=t["coefficient"]),
            y=alt.Y("feature:N", sort=None, title=None),
            tooltip=["feature", alt.Tooltip("coefficient:Q", format="+.3f")],
        )
        .properties(height=520)
    )


def example_pills(label, examples, group):
    """One row: group name on the left, the example pills on the right."""
    name_col, pills_col = st.columns([1, 8], vertical_alignment="center")
    name_col.caption(label)
    pills_col.pills(label, list(examples), key=group, format_func=lambda k: examples[k][0],
                    on_change=pick_example, args=(group,), label_visibility="collapsed", wrap=True)


st.set_page_config(page_title="IMDB review sentiment classifier", layout="centered")
st.html(CSS)
model, vectorizer = load_artifacts()
coef = model.coef_[0]
vocab = vectorizer.vocabulary_

for state_key in ("review", "analyzed"):
    st.session_state.setdefault(state_key, "")

# ---------------------------------------------------------------- header
title_slot = st.empty()
subtitle_slot = st.empty()
byline_col, lang_col = st.columns([3, 1], vertical_alignment="center")
lang_choice = lang_col.segmented_control("Language", ["English", "Español"], default="English",
                                         required=True, label_visibility="collapsed")
lang = "es" if lang_choice == "Español" else "en"
t = TEXTS[lang]

title_slot.title(t["title"])
subtitle_slot.markdown(t["subtitle"])
byline_col.caption(" · ".join(["Diego Marte", t["date"], f"[GitHub]({GITHUB_URL})",
                               f"[Notebook]({GITHUB_URL}/blob/main/{NOTEBOOK_FILE})"]))

# ---------------------------------------------------------------- demo
st.markdown(f"**{t['try']}**")
example_pills(t["clear"], CLEAR_EXAMPLES, "pills_clear")
example_pills(t["negations"], NEGATION_EXAMPLES, "pills_neg")

input_col, button_col = st.columns([6, 1], vertical_alignment="bottom")
input_col.text_area(t["input"], key="review", height=68, placeholder=t["placeholder"],
                    label_visibility="collapsed")
button_col.button(t["analyze"], type="primary", on_click=analyze, width="stretch")

review = st.session_state.analyzed
if review.strip():
    if vectorizer.transform([review]).nnz == 0:
        st.info(t["no_vocab"])
    else:
        probs = probabilities(review)
        label = max(probs, key=probs.get)
        st.metric(t["prediction"], t["sent"][label],
                  delta=t["probability"].format(fmt(probs[label] * 100) + "%"),
                  delta_color="off", delta_arrow="off")
        expected = EXPECTED.get(review)
        if expected is not None:
            verdict = t["correct"] if expected == label else t["incorrect"]
            st.caption(t["expected"].format(t["sent_lower"][expected], verdict))

        contrib = contributions(review, model, vectorizer)
        st.html(highlight_html(review, word_scores(review, contrib, vectorizer)))
        st.caption(t["legend"])

        negations = find_negations(review)
        if review in SPECIAL_NOTE:
            st.info(t["note_" + SPECIAL_NOTE[review]])
        elif negations:
            st.info(t["note_negation"].format(", ".join(f"*{n}*" for n in negations)))

        top = contrib.head(5)
        other = contrib["contribution"].iloc[5:].sum()
        decision = contrib["contribution"].sum() + model.intercept_[0]
        rows = [(f, fmt(c, 3, sign=True)) for f, c in zip(top["feature"], top["contribution"])]
        rows += [(t["other"], fmt(other, 3, sign=True)),
                 (t["intercept"], fmt(model.intercept_[0], 3, sign=True)),
                 (t["decision"], fmt(decision, 3, sign=True))]
        st.markdown(f"**{t['top5']}**")
        table(pd.DataFrame(rows, columns=[t["feature"], t["contribution"]]), [t["contribution"]])
        st.caption(t["contrib_caption"])

st.divider()

# ---------------------------------------------------------------- tabs
tab_metrics, tab_learned, tab_limits, tab_notes = st.tabs(t["tabs"])

with tab_metrics:
    for col, (name, value) in zip(st.columns(4), METRICS.items()):
        col.metric(name, fmt(value, 4))
    st.caption(t["metrics_caption"])

    st.markdown(f"**{t['confusion']}**")
    classes = [t["sent_lower"]["negative"], t["sent_lower"]["positive"]]
    cm = pd.DataFrame([[t["actual"].format(c)] + [fmt(n, 0) for n in row]
                       for c, row in zip(classes, CONFUSION)],
                      columns=[""] + [t["predicted"].format(c) for c in classes])
    table(cm, cm.columns[1:])

    st.markdown(f"**{t['comparison']}**")
    cmp_rows = [(name + (t["final"] if i == 0 else ""), rep.replace("mean", t["mean"]),
                 t["text_kind"][kind], fmt(acc, 4), fmt(f1, 4))
                for i, (name, rep, kind, acc, f1) in enumerate(COMPARISON)]
    table(pd.DataFrame(cmp_rows, columns=t["cmp_cols"]), t["cmp_cols"][3:])

with tab_learned:
    weights = pd.DataFrame({"feature": vectorizer.get_feature_names_out(), "coefficient": coef})
    col_pos, col_neg = st.columns(2)
    with col_pos:
        st.markdown(f"**{t['top_pos']}**")
        st.altair_chart(coef_chart(weights.nlargest(20, "coefficient"), POS_HEX), width="stretch")
    with col_neg:
        st.markdown(f"**{t['top_neg']}**")
        st.altair_chart(coef_chart(weights.nsmallest(20, "coefficient"), NEG_HEX), width="stretch")
    st.markdown(t["artifacts"].format(*(fmt(coef[vocab[w]], 2, sign=True) for w in CORPUS_ARTIFACTS)))

with tab_limits:
    st.markdown(t["lim_intro"])
    neg_rows, app_correct = [], 0
    for sentence, expected, preds in NEGATION_TEST:
        app_pred = model.predict(vectorizer.transform([sentence]))[0]
        app_correct += app_pred == expected
        neg_rows.append([sentence, t["sent_lower"][expected], *(t["sent_lower"][p] for p in preds),
                         str(sum(p == expected for p in preds)), t["sent_lower"][app_pred]])
    st.table(pd.DataFrame(neg_rows, columns=[t["sentence"], t["expected_col"], *NEGATION_MODELS,
                                             t["n_correct"], t["app_model"]]), hide_index=True)
    st.caption(t["model_legend"])
    st.caption(t["not_bad_label"])
    st.markdown(t["app_model_note"].format(app_correct))

    st.markdown(f"**{t['breakdown']}**")
    nb = contributions(NOT_BAD, model, vectorizer)
    nb_coef = [coef[vocab[f]] for f in nb["feature"]]
    nb_rows = [(f, fmt(c / w, 3), fmt(w, 2, sign=True), fmt(c, 3, sign=True))
               for f, c, w in zip(nb["feature"], nb["contribution"], nb_coef)]
    nb_cols = [t["feature"], t["tfidf"], t["coefficient"], t["contribution"]]
    table(pd.DataFrame(nb_rows, columns=nb_cols), nb_cols[1:])
    st.markdown(t["breakdown_note"].format(fmt(coef[vocab["bad"]], 2, sign=True),
                                           fmt(coef[vocab["not bad"]], 2, sign=True)))
    st.markdown(t["confidence"].format(ISNT_BAD, fmt(probabilities(ISNT_BAD)["negative"] * 100),
                                       WONDERFUL, fmt(probabilities(WONDERFUL)["positive"] * 100)))

    st.markdown(f"**{t['model_or_data']}**")
    phrase_rows = [(t["negated_good"] if p == "negated_good" else p, fmt(n, 0), fmt(pct) + "%")
                   for p, n, pct in PHRASES]
    table(pd.DataFrame(phrase_rows, columns=t["phrase_cols"]), t["phrase_cols"][1:])
    st.caption(t["regex_note"].format(NEGATED_GOOD_RE))
    st.markdown(t["model_or_data_text"])

with tab_notes:
    for note in t["notes"]:
        st.markdown(note)
