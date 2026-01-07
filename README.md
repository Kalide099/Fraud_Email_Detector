# Email Fraud Detection (Streamlit)

## What runs the app
- Streamlit UI: `main.py`
- Training script (creates `model.pkl` + `vectorizer.pkl`): `code5.py`
	- Shared training logic: `trainer.py`

## Quick start
From this folder (the one containing `main.py`):

1) Install dependencies
```bash
pip install -r requirements.txt
```

2) (Re)train the model (optional, only if you want to regenerate the pickle files)
```bash
python code5.py
```

3) Run the Streamlit app
```bash
streamlit run main.py
```

## Train from your own dataset
You can train directly inside the Streamlit UI (sidebar: "Train from dataset").

CSV must include:
- Either `Subject` and `Email_Body` columns, OR a single text column like `Text`
- A label column named `Label` (or `label`/`class`/`target`)

## Files expected
- `email_fraud_dataset_500.csv`
- `model.pkl`
- `vectorizer.pkl`

If `model.pkl` / `vectorizer.pkl` are missing, run `python code5.py` first.
