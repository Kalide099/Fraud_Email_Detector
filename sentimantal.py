import pandas as pd
import nltk
from nltk.wsd import lesk
from nltk.tokenize import word_tokenize
from nltk.corpus import wordnet as wn

# Download necessary NLTK data
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')

# Load your dataset
df = pd.read_csv("wsd_dataset.csv")  # Replace with your dataset filename

# Function to disambiguate sense using Lesk
def get_sense_info(sentence, word):
    tokens = word_tokenize(sentence)
    sense = lesk(tokens, word)
    if sense:
        return sense.name(), sense.definition(), "; ".join(sense.examples())
    else:
        return None, "No sense found", ""

# Apply WSD to each row
results = df.apply(lambda row: get_sense_info(row['sentence'], row['word']), axis=1)

# Split the result into separate columns
df[['predicted_sense', 'definition', 'examples']] = pd.DataFrame(results.tolist(), index=df.index)

# Save to new CSV file or print
df.to_csv("wsd_output.csv", index=False)
print("? Word sense disambiguation completed. Output saved to 'wsd_output.csv'")
print(df.head())
