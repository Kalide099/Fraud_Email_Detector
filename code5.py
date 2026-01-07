import os
from trainer import save_artifacts, train_model_from_csv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(BASE_DIR, "email_fraud_dataset_500.csv")

model, vectorizer, result = train_model_from_csv(dataset_path)
print("Classification Report:\n")
print(result.report)
print("Accuracy:", result.accuracy)

save_artifacts(model, vectorizer, base_dir=BASE_DIR)
print("Model and vectorizer saved successfully!")
