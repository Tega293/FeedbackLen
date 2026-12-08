"""Opt-in DistilBERT sentiment fine-tuning. Install requirements-transformers.txt first."""

from __future__ import annotations

from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src.feedback_lens import validate_training_frame

MODEL_NAME = "distilbert/distilbert-base-uncased"


def train_transformer(frame, output_dir: Path, epochs: int = 2):
    """Fine-tune DistilBERT on sentiment labels; return model and held-out metrics."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    data = validate_training_frame(frame)
    counts = data.sentiment.value_counts()
    if len(data) < 10 or counts.min() < 2:
        raise ValueError("Transformer comparison needs at least 10 rows and 2 examples of each sentiment.")
    train_idx, test_idx = train_test_split(data.index, test_size=max(data.sentiment.nunique(), round(len(data) * .2)), random_state=42, stratify=data.sentiment)
    train = data.loc[train_idx]
    test = data.loc[test_idx]
    labels = sorted(data.sentiment.unique())
    label_to_id = {label: index for index, label in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    class ReviewDataset(Dataset):
        def __init__(self, subset):
            self.tokens = tokenizer(subset.review.astype(str).tolist(), truncation=True, padding=True, max_length=160, return_tensors="pt")
            self.labels = torch.tensor([label_to_id[label] for label in subset.sentiment], dtype=torch.long)
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, index):
            item = {key: value[index] for key, value in self.tokens.items()}
            item["labels"] = self.labels[index]
            return item

    train_loader = DataLoader(ReviewDataset(train), batch_size=8, shuffle=True)
    test_loader = DataLoader(ReviewDataset(test), batch_size=16)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(labels), id2label={i: label for label, i in label_to_id.items()}, label2id=label_to_id
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    train_counts = train.sentiment.value_counts()
    class_weights = torch.tensor(
        [len(train) / (len(labels) * train_counts.get(label, 1)) for label in labels],
        dtype=torch.float,
        device=device,
    )
    model.train()
    for _ in range(epochs):
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            target = batch.pop("labels")
            optimizer.zero_grad()
            logits = model(**batch).logits
            loss = torch.nn.functional.cross_entropy(logits, target, weight=class_weights)
            loss.backward()
            optimizer.step()

    model.eval()
    expected, predicted = [], []
    with torch.no_grad():
        for batch in test_loader:
            labels_batch = batch.pop("labels")
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
            expected.extend(labels_batch.tolist())
    metrics = {
        "Accuracy": accuracy_score(expected, predicted),
        "Precision (macro)": precision_score(expected, predicted, average="macro", zero_division=0),
        "Recall (macro)": recall_score(expected, predicted, average="macro", zero_division=0),
        "F1 (macro)": f1_score(expected, predicted, average="macro", zero_division=0),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return metrics


def load_transformer(model_dir: Path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not (model_dir / "config.json").exists():
        return None
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    model.eval()
    return {"tokenizer": tokenizer, "model": model}


def predict_transformer(bundle, reviews: list[str]):
    import torch

    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    device = next(model.parameters()).device
    tokens = tokenizer(reviews, truncation=True, padding=True, max_length=160, return_tensors="pt")
    tokens = {key: value.to(device) for key, value in tokens.items()}
    with torch.no_grad():
        scores = model(**tokens).logits.softmax(dim=1)
    indexes = scores.argmax(dim=1).cpu().tolist()
    return [model.config.id2label[index] for index in indexes]
