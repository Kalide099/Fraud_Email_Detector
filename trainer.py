import os
import json
from dataclasses import dataclass
from typing import Optional, Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


@dataclass
class TrainResult:
    accuracy: float
    report: str
    labels: Tuple[str, ...]


def _build_text_column(df: pd.DataFrame) -> pd.Series:
    # Prefer the project dataset schema.
    if {"Subject", "Email_Body"}.issubset(df.columns):
        subject = df["Subject"].fillna("").astype(str)
        body = df["Email_Body"].fillna("").astype(str)
        return (subject + " " + body).str.strip()

    # Fallbacks for other schemas.
    for candidate in ("Text", "text", "message", "content"):
        if candidate in df.columns:
            return df[candidate].fillna("").astype(str).str.strip()

    raise ValueError(
        "Dataset must contain either columns 'Subject' and 'Email_Body', or a single text column like 'Text'."
    )


def _get_label_column(df: pd.DataFrame) -> pd.Series:
    for candidate in ("Label", "label", "class", "target"):
        if candidate in df.columns:
            return df[candidate]
    raise ValueError("Dataset must contain a label column named 'Label' (or 'label'/'class'/'target').")


def train_model_from_dataframe(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[object, TfidfVectorizer, TrainResult]:
    text = _build_text_column(df)
    y = _get_label_column(df).fillna("").astype(str).str.strip()

    if (y == "").any():
        raise ValueError("Found empty labels in the dataset. Please fix/remove those rows.")

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=20000,
        sublinear_tf=True,
        min_df=1,
        max_df=0.95,
    )

    X = vectorizer.fit_transform(text)

    # Stratify only if there are at least 2 classes with enough members.
    stratify = None
    label_counts = y.value_counts(dropna=False)
    if len(label_counts) >= 2 and (label_counts.min() >= 2):
        stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    model = LogisticRegression(max_iter=2000, class_weight="balanced")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    report = str(classification_report(y_test, y_pred, output_dict=False))

    labels = tuple(sorted(map(str, y.unique())))
    return model, vectorizer, TrainResult(accuracy=acc, report=report, labels=labels)


def train_model_from_csv(
    csv_path: str,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[object, TfidfVectorizer, TrainResult]:
    df = pd.read_csv(csv_path)
    return train_model_from_dataframe(df, test_size=test_size, random_state=random_state)


def save_artifacts(model: object, vectorizer: TfidfVectorizer, *, base_dir: str) -> Tuple[str, str]:
    model_path = os.path.join(base_dir, "model.pkl")
    vectorizer_path = os.path.join(base_dir, "vectorizer.pkl")
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    return model_path, vectorizer_path


def save_metadata(metadata: dict, *, base_dir: str) -> str:
    meta_path = os.path.join(base_dir, "model_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return meta_path


def load_metadata(*, base_dir: str) -> Optional[dict]:
    meta_path = os.path.join(base_dir, "model_meta.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)
