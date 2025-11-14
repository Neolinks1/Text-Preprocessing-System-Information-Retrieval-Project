import re
import json

# inputs
texts = [
    "Friends, Romans, countrymen, lend me your ears;",
    "John's new U.S.A. laptop is a state-of-the-art device. The price is high, but the quality is amazing!",
    "The authorization for this authorized project is pending. He authorizes the payments regularly."
]

#stopwords
STOP_WORDS = {
    'the', 'of', 'to', 'and', 'a', 'in', 'is', 'it',
    'your', 'me', 'for', 'this', 'he', 'she', 'we', 'but'
}

#Tokenization
def tokenize(text):
    text = re.sub(r"[.,;!?]", " ", text)
    tokens = re.findall(r"[a-zA-Z\-']+", text)
    return tokens

#Normalization
def normalize(tokens):
    normalized = []
    for token in tokens:
        token = token.lower()                 # همه حروف کوچک
        token = re.sub(r"'s$", "", token)     # مالکیت حذف
        token = token.replace("u.s.a", "usa") # U.S.A → usa
        normalized.append(token)
    return normalized

#stemming
def stem(tokens):
    stemmed = []
    for t in tokens:
        if t.endswith("ing") or t.endswith("ed") or t.endswith("es") or t.endswith("s"):
            t = re.sub(r"(ing|ed|es|s)$", "", t)
        stemmed.append(t)
    return stemmed

#remove stopwords
def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOP_WORDS and t != ""]

#preprocess
def preprocess(text):
    tokens = tokenize(text)
    tokens = normalize(tokens)
    tokens = stem(tokens)
    tokens = remove_stopwords(tokens)
    return tokens

results = {}
for i, text in enumerate(texts, 1):
    results[f"text_{i}"] = preprocess(text)

#seved in output.json
with open("outputs.json", "w") as f:
    json.dump(results, f, indent=4)

print("outputs.json created")
print(json.dumps(results, indent=4))

#  Precision / Recall
try:
    with open("gold.json") as g:
        gold = json.load(g)

    print("Evaluation:")
    for key in results:
        output_set = set(results[key])
        gold_set = set(gold[key])
        tp = len(output_set & gold_set)
        precision = tp / len(output_set) if output_set else 0
        recall = tp / len(gold_set) if gold_set else 0
        print(f"{key}: Precision = {precision:.2f}, Recall = {recall:.2f}")

except FileNotFoundError:
    print("The gold.json file was not found. Please put manual golden output in the folder.")

