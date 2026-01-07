from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

from Code2 import X_train, y_train, X_test, y_test

model = MultinomialNB()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print(classification_report(y_test, y_pred))
