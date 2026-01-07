import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Load your dataset (replace 'your_dataset.csv' with your actual dataset path)
# Make sure your dataset has two columns: 'text' (the comment) and 'label' (0 for non-toxic, 1 for toxic)
data = pd.read_csv('labeled_data.csv.csv')

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(data['text'], data['label'], test_size=0.2, random_state=42)

# Vectorize the text data using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train a logistic regression model
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# Predict on the test set
y_pred = model.predict(X_test_tfidf)

# Display the classification report
print(classification_report(y_test, y_pred))

# Test the model with custom input
def predict_toxicity(comment):
    comment_tfidf = vectorizer.transform([comment])
    prediction = model.predict(comment_tfidf)
    return "Toxic" if prediction[0] == 1 else "Non-toxic"

# Example usage
print(predict_toxicity("You are amazing!"))
print(predict_toxicity("I hate you!"))