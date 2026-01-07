import os
from typing import Any, List, Optional, cast

import joblib
import pandas as pd
import streamlit as st

from trainer import load_metadata, save_artifacts, save_metadata, train_model_from_dataframe

st.set_page_config(page_title="Email Fraud Detector", layout="wide")

st.markdown(
    """
    <style>
        .app-wrapper {
            background: linear-gradient(135deg, rgba(15, 118, 110, 0.12), rgba(37, 99, 235, 0.10));
            border-radius: 22px;
            padding: 28px 32px;
            margin-bottom: 28px;
            box-shadow: 0 20px 50px rgba(15, 23, 42, 0.12);
        }
        .app-card {
            background-color: var(--secondary-background-color);
            border-radius: 18px;
            padding: 28px 32px;
            border: 1px solid rgba(148, 163, 184, 0.28);
            box-shadow: 0 24px 40px rgba(15, 23, 42, 0.04);
        }
        .label-pill {
            display: inline-flex;
            align-items: center;
            gap: 10px;
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.85rem;
            background: rgba(37, 99, 235, 0.16);
            color: #1d4ed8;
            font-weight: 600;
            letter-spacing: 0.01em;
        }
        .metric-card {
            background: rgba(255, 255, 255, 0.18);
            border-radius: 16px;
            padding: 16px 20px;
            border: 1px solid rgba(226, 232, 240, 0.65);
        }
        .metric-card strong {
            font-size: 0.82rem;
            text-transform: uppercase;
            color: rgba(71, 85, 105, 0.75);
        }
        .secondary-text {
            color: rgba(71, 85, 105, 0.80);
            font-size: 0.95rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="app-wrapper">
        <h1 style="margin: 0; font-size: 2.3rem;">Email Fraud Detection</h1>
        <p class="secondary-text" style="margin-top: 0.65rem; max-width: 720px;">
            Paste or stream emails into the analyzer to classify high-risk messages instantly. Retrain the
            underlying model on your own dataset without leaving the app.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")

try:
    model: Any = joblib.load(MODEL_PATH)
    vectorizer: Any = joblib.load(VECTORIZER_PATH)
    model_loaded = True
except FileNotFoundError:
    model = None
    vectorizer = None
    model_loaded = False

meta = load_metadata(base_dir=BASE_DIR) or {}

if "model" not in st.session_state:
    st.session_state.model = model
if "vectorizer" not in st.session_state:
    st.session_state.vectorizer = vectorizer
if "model_loaded" not in st.session_state:
    st.session_state.model_loaded = bool(model_loaded)
if "known_labels" not in st.session_state:
    st.session_state.known_labels = [str(lbl) for lbl in meta.get("labels", [])]
if "fraud_label" not in st.session_state:
    default_label: Optional[str] = meta.get("fraud_label")
    if default_label is None and st.session_state.known_labels:
        default_label = st.session_state.known_labels[0]
    st.session_state.fraud_label = str(default_label) if default_label else "Fraud"


def _is_fraud(prediction_str: str) -> bool:
    label = (prediction_str or "").strip().lower()
    configured = (st.session_state.get("fraud_label") or "").strip().lower()
    if configured and label == configured:
        return True
    return any(token in label for token in ("fraud", "scam", "phish", "spam", "malicious"))


def _update_metadata(labels: List[str], fraud_label: str) -> None:
    st.session_state.known_labels = labels
    st.session_state.fraud_label = fraud_label
    save_metadata({"labels": labels, "fraud_label": fraud_label}, base_dir=BASE_DIR)


with st.sidebar:
    st.header("Status")
    if st.session_state.model_loaded:
        st.success("Model ready", icon="✅")
    else:
        st.error("Model missing", icon="⚠️")
        st.caption("Train using the sidebar controls or run python code5.py.")

    st.divider()
    st.header("Quick guide")
    st.markdown("""1. Paste the email body\n2. Press **Detect**\n3. Review the verdict card""")

    if st.session_state.known_labels:
        with st.expander("Label mapping", expanded=True):
            st.caption("Select which class represents fraudulent messages.")
            selection = st.selectbox(
                "Fraud label",
                options=st.session_state.known_labels,
                index=st.session_state.known_labels.index(st.session_state.fraud_label)
                if st.session_state.fraud_label in st.session_state.known_labels
                else 0,
            )
            if selection != st.session_state.fraud_label:
                _update_metadata(st.session_state.known_labels, selection)

    st.divider()
    st.header("Train from dataset")
    st.caption("Retrain the classifier and refresh model.pkl + vectorizer.pkl.")

    use_bundled = st.checkbox(
        "Use bundled dataset (email_fraud_dataset_500.csv)",
        value=True,
    )

    uploaded = None
    if not use_bundled:
        uploaded = st.file_uploader("Dataset CSV", type=["csv"], accept_multiple_files=False)
    train_clicked = st.button("Train / Update Model", use_container_width=True)

    if train_clicked:
        try:
            if use_bundled:
                dataset_path = os.path.join(BASE_DIR, "email_fraud_dataset_500.csv")
                dataframe = pd.read_csv(dataset_path)
            else:
                if uploaded is None:
                    st.warning("Upload a CSV first or enable the bundled dataset.")
                    st.stop()
                dataframe = pd.read_csv(uploaded)

            st.info(
                f"Dataset loaded • Rows: {len(dataframe)} • Columns: {', '.join(map(str, dataframe.columns))}",
                icon="📄",
            )

            with st.spinner("Training model..."):
                trained_model, trained_vectorizer, metrics = train_model_from_dataframe(dataframe)
                save_artifacts(trained_model, trained_vectorizer, base_dir=BASE_DIR)

            labels = [str(lbl) for lbl in metrics.labels]
            default_fraud = (
                next((lbl for lbl in labels if any(t in lbl.lower() for t in ("fraud", "scam", "phish", "spam"))), None)
                or ("Fraud" if "Fraud" in labels else None)
                or ("1" if "1" in labels else None)
                or (labels[0] if labels else "Fraud")
            )
            _update_metadata(labels, default_fraud)

            st.session_state.model = trained_model
            st.session_state.vectorizer = trained_vectorizer
            st.session_state.model_loaded = True

            st.success("Training complete. Model artefacts updated.")
            st.metric(label="Validation accuracy", value=f"{metrics.accuracy:.1%}")
            with st.expander("Classification report", expanded=False):
                st.code(metrics.report, language="text")
        except Exception as exc:  # pylint: disable=broad-except
            st.error(f"Training failed: {exc}")


if st.session_state.model_loaded and st.session_state.model and st.session_state.vectorizer:
    model_obj = cast(Any, st.session_state.model)
    vectorizer_obj = cast(Any, st.session_state.vectorizer)
    st.markdown("<div class='app-card'>", unsafe_allow_html=True)
    st.subheader("Email risk assessment")
    st.markdown(
        f"<span class='label-pill'>Live model • Fraud label: {st.session_state.fraud_label}</span>",
        unsafe_allow_html=True,
    )

    with st.form("predict_form"):
        email_text = st.text_area(
            "Paste email content",
            height=260,
            placeholder="Include the subject line and full email body for highest accuracy",
        )
        action_cols = st.columns([1, 1])
        detect_clicked = action_cols[0].form_submit_button("Detect", use_container_width=True)
        clear_clicked = action_cols[1].form_submit_button("Clear", use_container_width=True)

    if clear_clicked:
        st.rerun()

    if detect_clicked:
        if email_text.strip() == "":
            st.warning("Enter some email content before running detection.")
        else:
            with st.spinner("Evaluating message..."):
                vect = vectorizer_obj.transform([email_text])
                prediction = model_obj.predict(vect)[0]
                prediction_str = str(prediction).strip()
                confidence = None
                if hasattr(model_obj, "predict_proba"):
                    confidence = float(model_obj.predict_proba(vect).max())

            verdict_cols = st.columns([2, 1])
            with verdict_cols[0]:
                if _is_fraud(prediction_str):
                    st.error(f"High risk email detected ({prediction_str})")
                else:
                    st.success(f"Email appears safe ({prediction_str})")
            with verdict_cols[1]:
                st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
                st.markdown("<strong>Model output</strong><br>{}".format(prediction_str), unsafe_allow_html=True)
                if confidence is not None:
                    st.markdown(f"<strong>Confidence</strong><br>{confidence:.0%}", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)
else:
    st.info("Model not loaded. Train using the sidebar or run python code5.py to generate the artefacts.")

