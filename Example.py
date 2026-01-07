# --- Mini WordNet-like dictionary for demo purposes ---
word_senses = {
    "bank": [
        {
            "sense": "financial_institution",
            "definition": "A financial institution that accepts deposits and channels the money into lending activities.",
            "examples": ["He went to the bank to deposit money."]
        },
        {
            "sense": "river_bank",
            "definition": "Sloping land (especially the slope beside a body of water).",
            "examples": ["They sat on the bank and watched the river flow."]
        }
    ]
}

# --- Basic tokenizer ---
def tokenize(text):
    return [word.strip('.,!?') for word in text.lower().split()]

# --- Lesk-like function ---
def simple_lesk(context_sentence, ambiguous_word):
    context_words = set(tokenize(context_sentence))
    best_sense = None
    max_overlap = 0

    for sense_data in word_senses.get(ambiguous_word.lower(), []):
        signature_words = set(tokenize(sense_data['definition']))
        for example in sense_data['examples']:
            signature_words.update(tokenize(example))

        overlap = len(context_words.intersection(signature_words))
        if overlap > max_overlap:
            max_overlap = overlap
            best_sense = sense_data

    return best_sense

# --- Example usage ---
sentence = "He deposited cash at the bank after work"
ambiguous_word = "bank"

sense = simple_lesk(sentence, ambiguous_word)

if sense:
    print(f"Best sense: {sense['sense']}")
    print(f"Definition: {sense['definition']}")
else:
    print("No sense found.")
