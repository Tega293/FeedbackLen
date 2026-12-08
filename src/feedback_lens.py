"""Text preparation and model helpers for FeedbackLens."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache, partial

import numpy as np
import pandas as pd
import spacy
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

SENTIMENTS = ["Positive", "Negative", "Neutral"]
TOPICS = ["Delivery", "Price", "Product Quality", "Customer Service", "Payment"]
LANGUAGES = {"english": "English", "pidgin": "Nigerian English & Pidgin"}

# Small, transparent spelling/synonym aid for common Nigerian Pidgin terms.
# Real Pidgin, Yoruba, Igbo and Hausa examples are still needed for good coverage.
_PIDGIN_NORMALIZE = {"abeg": "please", "dey": "be", "chop": "eat", "vex": "angry", "wahala": "problem", "wella": "well", "una": "you", "dem": "they", "wetin": "what", "sabi": "know", "jare": "please"}
_NEGATION_WORDS = {"no", "not", "nor", "never", "none", "nothing", "nowhere", "without"}


@lru_cache(maxsize=1)
def _english_pipeline():
    try:
        return spacy.load("en_core_web_sm", disable=["parser", "ner"])
    except OSError as exc:
        raise RuntimeError("The spaCy English model is missing. Install it with: python -m spacy download en_core_web_sm") from exc


def clean_text(text: object, language: str = "english") -> str:
    """Use spaCy for tokenization and lemmatization, preserving sentiment negation."""
    if pd.isna(text):
        return ""
    value = str(text).lower()
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    chars = []
    for char in value:
        category = unicodedata.category(char)
        if category.startswith("So") or category.startswith("Cs"):
            chars.append(" ")
        elif char.isalnum() or char.isspace() or char == "'":
            chars.append(char)
        else:
            chars.append(" ")
    doc = _english_pipeline()("".join(chars))
    lemmas = []
    for token in doc:
        if token.is_space or token.is_punct or token.like_url:
            continue
        word = token.lemma_.lower().strip()
        if not word or word == "-pron-":
            word = token.text.lower()
        if language == "pidgin":
            word = _PIDGIN_NORMALIZE.get(token.text.lower(), _PIDGIN_NORMALIZE.get(word, word))
        elif token.is_stop and word not in _NEGATION_WORDS and token.text.lower() not in _NEGATION_WORDS:
            continue
        lemmas.append(word)
    return " ".join(lemmas)


class MeanWord2VecVectorizer(BaseEstimator, TransformerMixin):
    """Train Word2Vec on the training split and average token vectors per review."""

    def __init__(self, language="english", vector_size=100, epochs=20):
        self.language = language
        self.vector_size = vector_size
        self.epochs = epochs

    def _tokens(self, texts):
        return [clean_text(text, self.language).split() for text in texts]

    def fit(self, X, y=None):
        try:
            from gensim.models import Word2Vec
        except ImportError as exc:
            raise RuntimeError("Word2Vec needs the optional packages. Install with: pip install -r requirements-word2vec.txt") from exc
        corpus = self._tokens(X)
        self.word_model_ = Word2Vec(
            sentences=corpus, vector_size=self.vector_size, window=5, min_count=1,
            workers=1, sg=1, epochs=self.epochs, seed=42,
        )
        return self

    def transform(self, X):
        vectors = []
        word_vectors = self.word_model_.wv
        for tokens in self._tokens(X):
            known = [word_vectors[token] for token in tokens if token in word_vectors]
            vectors.append(np.mean(known, axis=0) if known else np.zeros(self.vector_size, dtype=np.float32))
        return np.asarray(vectors, dtype=np.float32)


def make_pipeline(model="logistic", language="english", feature_method="tfidf"):
    if model == "logistic":
        estimator = LogisticRegression(max_iter=1500, class_weight="balanced")
    elif model == "naive_bayes":
        estimator = MultinomialNB()
    elif model == "svm":
        estimator = LinearSVC(class_weight="balanced")
    else:
        raise ValueError("Choose Logistic Regression, Naive Bayes or Linear SVM.")

    if feature_method == "word2vec":
        # Averaged embeddings can contain negative values. Scaling to nonnegative
        # features makes them valid inputs for Multinomial Naive Bayes as well.
        return Pipeline([
            ("word2vec", MeanWord2VecVectorizer(language=language)),
            ("scale", MinMaxScaler(clip=True)),
            ("model", estimator),
        ])
    if feature_method != "tfidf":
        raise ValueError("Choose TF-IDF or Word2Vec.")
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=partial(clean_text, language=language), ngram_range=(1, 2), min_df=1, max_features=30000)),
        ("model", estimator),
    ])


def validate_training_frame(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"review", "sentiment", "topic"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("CSV needs these columns: review, sentiment, topic. Missing: " + ", ".join(sorted(missing)))
    data = frame[["review", "sentiment", "topic"]].dropna().copy()
    data["review"] = data["review"].astype(str).str.strip()
    data["sentiment"] = data["sentiment"].astype(str).str.strip().str.title()
    data["topic"] = data["topic"].astype(str).str.strip().str.title()
    data = data[data.review.ne("")]
    bad_sentiment = sorted(set(data.sentiment) - set(SENTIMENTS))
    bad_topics = sorted(set(data.topic) - set(TOPICS))
    if bad_sentiment or bad_topics:
        raise ValueError(f"Invalid labels. Sentiment must be {SENTIMENTS}; topic must be {TOPICS}.")
    if data.sentiment.nunique() < 2 or data.topic.nunique() < 2:
        raise ValueError("Add at least two different sentiment labels and two different topic labels before training.")
    return data


def _fit_sentiment_model(pipe, X, y, model_key):
    if model_key == "naive_bayes":
        counts = y.value_counts()
        weights = np.asarray([len(y) / (y.nunique() * counts[label]) for label in y], dtype=float)
        pipe.fit(X, y, model__sample_weight=weights)
    else:
        pipe.fit(X, y)
    return pipe


def train_models(frame: pd.DataFrame, language="english", feature_method="tfidf"):
    """Compare two sentiment models; fit topic and final sentiment models."""
    data = validate_training_frame(frame)
    # A stratified holdout gives more useful metrics when there are enough examples.
    counts = data.sentiment.value_counts()
    can_split = len(data) >= 10 and counts.min() >= 2
    metrics = {}
    if can_split:
        test_n = max(data.sentiment.nunique(), round(len(data) * .2))
        if len(data) - test_n >= data.sentiment.nunique():
            x_train, x_test, y_train, y_test = train_test_split(
                data.review, data.sentiment, test_size=test_n, random_state=42, stratify=data.sentiment
            )
            for model_key, name in (("logistic", "Logistic Regression"), ("naive_bayes", "Naive Bayes"), ("svm", "Linear SVM")):
                pipe = make_pipeline(model_key, language, feature_method)
                _fit_sentiment_model(pipe, x_train, y_train, model_key)
                pred = pipe.predict(x_test)
                metrics[name] = {
                    "Accuracy": accuracy_score(y_test, pred),
                    "Precision (macro)": precision_score(y_test, pred, average="macro", zero_division=0),
                    "Recall (macro)": recall_score(y_test, pred, average="macro", zero_division=0),
                    "F1 (macro)": f1_score(y_test, pred, average="macro", zero_division=0),
                }
    sentiment_models = {}
    for model_key, name in (("logistic", "Logistic Regression"), ("naive_bayes", "Naive Bayes"), ("svm", "Linear SVM")):
        pipe = make_pipeline(model_key, language, feature_method)
        sentiment_models[name] = _fit_sentiment_model(pipe, data.review, data.sentiment, model_key)
    # Keep topic terms interpretable with TF-IDF even when sentiment uses Word2Vec.
    topic_model = make_pipeline("logistic", language, "tfidf").fit(data.review, data.topic)
    models = {
        "sentiment": sentiment_models["Logistic Regression"],
        "sentiment_models": sentiment_models,
        "topic": topic_model,
        "feature_method": feature_method,
    }
    return models, metrics, data


def analyze_reviews(models, reviews, model_name="Logistic Regression"):
    rows = pd.DataFrame({"review": pd.Series(reviews, dtype="string").fillna("").astype(str)})
    sentiment_model = models.get("sentiment_models", {}).get(model_name, models["sentiment"])
    rows["sentiment"] = sentiment_model.predict(rows.review)
    rows["topic"] = models["topic"].predict(rows.review)
    return rows


def topic_keywords(model, limit=8):
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["model"]
    names = vectorizer.get_feature_names_out()
    output = {}
    coefficients = classifier.coef_
    if len(classifier.classes_) == 2 and len(coefficients) == 1:
        class_weights = [-coefficients[0], coefficients[0]]
    else:
        class_weights = coefficients
    for label, weights in zip(classifier.classes_, class_weights):
        best = weights.argsort()[-limit:][::-1]
        output[label] = [(names[i], float(weights[i])) for i in best]
    return output


def suggest_reply(topic: str) -> str:
    """Return an editable, polite starter reply without sending anything."""
    focus = {
        "Delivery": "your delivery experience",
        "Price": "your concerns about pricing",
        "Product Quality": "the product quality",
        "Customer Service": "your support experience",
        "Payment": "the payment issue",
    }.get(topic, "your experience")
    return (
        f"We're sorry to hear about {focus}. Thank you for letting us know. "
        "Please contact our support team through our official help channel with "
        "the relevant details so they can look into this. We appreciate the chance to improve."
    )

