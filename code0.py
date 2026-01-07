from sklearn.feature_extraction.text import TfidfVectorizer

from code1 import df

# Combine subject and body for better context
df['Text'] = df['Subject'] + ' ' + df['Email_Body']

# Vectorize the text
vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
X = vectorizer.fit_transform(df['Text'])

# Target variable
y = df['Label']
