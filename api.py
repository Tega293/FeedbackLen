from __future__ import annotations

import io
import hashlib
import json
import os
import secrets

import joblib
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.email_verification import EmailDeliveryError, send_confirmation_code
from src.feedback_lens import LANGUAGES, analyze_reviews, suggest_reply, topic_keywords, train_models
from src.storage import DATA_DIR, create_pending_registration, create_session, delete_history_item, delete_pending_registration, delete_session, get_session_user, read_history, rotate_pending_code, save_history, verify_pending_registration, verify_user
from src.transformer_model import load_transformer, predict_transformer, train_transformer
from src.visualization import make_wordcloud_data_url

MODEL_PATH = DATA_DIR / "feedbacklens_models.joblib"
TRANSFORMER_DIR = DATA_DIR / "transformer_model"
TRANSFORMER_METRICS_PATH = DATA_DIR / "transformer_metrics.json"
COOKIE_NAME = "feedbacklens_session"
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "false").lower() == "true"
ALLOWED_ORIGINS = [
    origin if origin.startswith(("http://", "https://")) else f"https://{origin}"
    for origin in (item.strip() for item in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","))
    if origin
]

app = FastAPI(title="FeedbackLens API", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)

models = None
metrics = {}
training_rows = 0
language = "english"
feature_method = "tfidf"
training_fingerprint = ""
transformer_metrics = None
transformer_bundle = None
transformer_job = {"state": "idle", "error": None}

if MODEL_PATH.exists():
    try:
        saved = joblib.load(MODEL_PATH)
        models, metrics, training_rows, language = saved["models"], saved["metrics"], saved["training_rows"], saved["language"]
        feature_method = saved.get("feature_method", "tfidf")
        training_fingerprint = saved.get("training_fingerprint", "")
    except Exception:
        pass
if TRANSFORMER_METRICS_PATH.exists():
    try:
        transformer_metrics = json.loads(TRANSFORMER_METRICS_PATH.read_text(encoding="utf-8"))
        transformer_bundle = load_transformer(TRANSFORMER_DIR)
        transformer_job = {"state": "ready", "error": None}
    except Exception:
        transformer_metrics, transformer_bundle = None, None


class ReviewsRequest(BaseModel):
    reviews: list[str]
    model: str = "Logistic Regression"


class AuthRequest(BaseModel):
    username: str
    password: str


class RegistrationRequest(AuthRequest):
    email: str


class VerificationRequest(BaseModel):
    email: str
    code: str


class ResendVerificationRequest(BaseModel):
    email: str


class HistoryRow(BaseModel):
    review: str
    sentiment: str
    topic: str


class HistoryRequest(BaseModel):
    rows: list[HistoryRow]


def current_user(request: Request):
    user = get_session_user(request.cookies.get(COOKIE_NAME))
    if not user:
        raise HTTPException(401, "Sign in to use saved review history.")
    return user


def issue_session(response: Response, user_id: int):
    token = create_session(user_id)
    response.set_cookie(
        COOKIE_NAME, token, max_age=60 * 60 * 24 * 30, httponly=True,
        secure=COOKIE_SECURE, samesite=os.getenv("COOKIE_SAMESITE", "lax"), path="/",
    )


@app.get("/")
def root():
    return {"name": "FeedbackLens API", "docs": "/docs", "health": "/api/status"}


@app.get("/api/status")
def status():
    return {
        "trained": models is not None,
        "training_rows": training_rows,
        "metrics": metrics,
        "language": language,
        "feature_method": feature_method,
        "training_fingerprint": training_fingerprint,
        "transformer_metrics": transformer_metrics,
        "transformer_available": transformer_metrics is not None,
        "transformer_job": transformer_job,
        "require_account_for_training": os.getenv("REQUIRE_ACCOUNT_FOR_TRAINING", "false").lower() == "true",
    }


@app.post("/api/train")
async def train(request: Request, file: UploadFile = File(...), selected_language: str = Form("english"), selected_feature: str = Form("tfidf")):
    global models, metrics, training_rows, language, feature_method, training_fingerprint, transformer_metrics, transformer_bundle, transformer_job
    if transformer_job.get("state") == "training":
        raise HTTPException(409, "Wait for transformer training to finish before replacing the classical models.")
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Upload a CSV file.")
    if selected_language not in LANGUAGES:
        raise HTTPException(400, "Choose English or Nigerian English & Pidgin.")
    if selected_feature not in {"tfidf", "word2vec"}:
        raise HTTPException(400, "Choose TF-IDF or Word2Vec features.")
    if os.getenv("REQUIRE_ACCOUNT_FOR_TRAINING", "false").lower() == "true":
        current_user(request)
    try:
        file_bytes = await file.read()
        fingerprint = hashlib.sha256(file_bytes).hexdigest()
        frame = pd.read_csv(io.BytesIO(file_bytes))
        new_models, new_metrics, clean = train_models(frame, selected_language, selected_feature)
        saved_data = {"models": new_models, "metrics": new_metrics, "training_rows": len(clean), "language": selected_language, "feature_method": selected_feature, "training_fingerprint": fingerprint}
        temp_path = MODEL_PATH.with_name("feedbacklens_models.tmp.joblib")
        joblib.dump(saved_data, temp_path)
        temp_path.replace(MODEL_PATH)
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc
    models, metrics, training_rows, language, feature_method, training_fingerprint = new_models, new_metrics, len(clean), selected_language, selected_feature, fingerprint
    transformer_metrics, transformer_bundle, transformer_job = None, None, {"state": "idle", "error": None}
    TRANSFORMER_METRICS_PATH.unlink(missing_ok=True)
    keywords = {topic: [word for word, _ in pairs] for topic, pairs in topic_keywords(models["topic"]).items()}
    return {
        "trained": True,
        "training_rows": training_rows,
        "metrics": metrics,
        "keywords": keywords,
        "language": language,
        "feature_method": feature_method,
        "training_fingerprint": training_fingerprint,
        "transformer_metrics": None,
        "transformer_available": False,
        "transformer_job": transformer_job,
        "require_account_for_training": os.getenv("REQUIRE_ACCOUNT_FOR_TRAINING", "false").lower() == "true",
    }


def _run_transformer_training(frame: pd.DataFrame):
    global transformer_metrics, transformer_bundle, transformer_job
    try:
        scores = train_transformer(frame, TRANSFORMER_DIR)
        bundle = load_transformer(TRANSFORMER_DIR)
        TRANSFORMER_METRICS_PATH.write_text(json.dumps(scores), encoding="utf-8")
        transformer_metrics, transformer_bundle = scores, bundle
        transformer_job = {"state": "ready", "error": None}
    except Exception as exc:
        transformer_job = {"state": "error", "error": str(exc)}


@app.post("/api/train-transformer")
async def train_transformer_endpoint(request: Request, background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    global transformer_job
    if transformer_job.get("state") == "training":
        raise HTTPException(409, "Transformer training is already running.")
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Upload a CSV file.")
    if models is None:
        raise HTTPException(409, "Train the classical models first so you can compare results.")
    if os.getenv("REQUIRE_ACCOUNT_FOR_TRAINING", "false").lower() == "true":
        current_user(request)
    try:
        file_bytes = await file.read()
        if hashlib.sha256(file_bytes).hexdigest() != training_fingerprint:
            raise HTTPException(400, "For a fair comparison, select the exact same labelled CSV used to train the classical models.")
        frame = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:
        raise HTTPException(400, f"Could not read the CSV: {exc}") from exc
    transformer_job = {"state": "training", "error": None}
    background_tasks.add_task(_run_transformer_training, frame)
    return {"state": "training", "message": "Transformer fine-tuning started. Check Model health for progress."}


@app.post("/api/analyze")
def analyze(payload: ReviewsRequest):
    if models is None:
        raise HTTPException(409, "Train FeedbackLens with a labelled CSV before analyzing reviews.")
    if not payload.reviews:
        raise HTTPException(400, "Add at least one non-empty review.")
    if len(payload.reviews) > 10000:
        raise HTTPException(400, "Analyze up to 10,000 reviews at a time.")
    cleaned = [text.strip() for text in payload.reviews if text and text.strip()]
    if not cleaned:
        raise HTTPException(400, "Add at least one non-empty review.")
    if payload.model not in {"Logistic Regression", "Naive Bayes", "Linear SVM"}:
        raise HTTPException(400, "Choose Logistic Regression, Naive Bayes or Linear SVM.")
    result = analyze_reviews(models, cleaned, payload.model)
    rows = result.to_dict(orient="records")
    transformer_predictions = predict_transformer(transformer_bundle, cleaned) if transformer_bundle else [None] * len(rows)
    for row, transformer_sentiment in zip(rows, transformer_predictions):
        row["suggested_reply"] = suggest_reply(row["topic"]) if row["sentiment"] == "Negative" else ""
        row["transformer_sentiment"] = transformer_sentiment
    return {
        "results": rows,
        "count": len(rows),
        "model": payload.model,
        "wordcloud_image": make_wordcloud_data_url(cleaned),
    }


@app.post("/api/auth/register")
def register(payload: RegistrationRequest):
    code = f"{secrets.randbelow(1_000_000):06d}"
    try:
        username, email = create_pending_registration(payload.username, payload.email, payload.password, code)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        send_confirmation_code(email, code)
    except EmailDeliveryError as exc:
        delete_pending_registration(email)
        raise HTTPException(503, str(exc)) from exc
    return {"verification_required": True, "email": email, "username": username}


@app.post("/api/auth/verify")
def verify_registration(payload: VerificationRequest, response: Response):
    try:
        user_id, username = verify_pending_registration(payload.email, payload.code.strip())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    issue_session(response, user_id)
    return {"username": username, "email_verified": True}


@app.post("/api/auth/resend-verification")
def resend_registration_code(payload: ResendVerificationRequest):
    code = f"{secrets.randbelow(1_000_000):06d}"
    try:
        email = rotate_pending_code(payload.email, code)
        send_confirmation_code(email, code)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except EmailDeliveryError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {"sent": True, "email": email}


@app.post("/api/auth/login")
def login(payload: AuthRequest, response: Response):
    user = verify_user(payload.username, payload.password)
    if not user:
        raise HTTPException(401, "Username or password is incorrect.")
    issue_session(response, user["id"])
    return {"username": user["username"]}


@app.post("/api/auth/logout")
def logout(request: Request, response: Response):
    delete_session(request.cookies.get(COOKIE_NAME))
    response.delete_cookie(COOKIE_NAME, path="/", httponly=True, secure=COOKIE_SECURE, samesite=os.getenv("COOKIE_SAMESITE", "lax"))
    return {"signed_in": False}


@app.get("/api/auth/me")
def me(request: Request):
    user = get_session_user(request.cookies.get(COOKIE_NAME))
    return {"signed_in": bool(user), "username": user["username"] if user else None}


@app.get("/api/history")
def history(request: Request):
    user = current_user(request)
    return {"rows": read_history(user["id"])}


@app.post("/api/history")
def add_history(payload: HistoryRequest, request: Request):
    user = current_user(request)
    if not payload.rows:
        raise HTTPException(400, "There are no analysis results to save.")
    rows = [row.model_dump() if hasattr(row, "model_dump") else row.dict() for row in payload.rows]
    if any(row["sentiment"] not in {"Positive", "Negative", "Neutral"} or row["topic"] not in {"Delivery", "Price", "Product Quality", "Customer Service", "Payment"} for row in rows):
        raise HTTPException(400, "History contains an unknown sentiment or topic label.")
    try:
        save_history(user["id"], rows)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"saved": len(rows)}


@app.delete("/api/history/{item_id}")
def remove_history(item_id: int, request: Request):
    user = current_user(request)
    if not delete_history_item(user["id"], item_id):
        raise HTTPException(404, "History item not found.")
    return {"deleted": item_id}
