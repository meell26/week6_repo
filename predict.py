import pickle
from preprocessing import clean_text
import numpy as np

with open("model.pkl", "rb") as f:
   model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
   vectorizer = pickle.load(f)

labels = {
   0: "Negative",
   1: "Positive",
   2: "Neutral"
}

text = input("Enter sentence: ")

cleaned = clean_text(text)
vector = vectorizer.transform([cleaned])

prediction = model.predict(vector)[0]

print("Prediction:", labels[prediction])

feature_names = vectorizer.get_feature_names_out()
coefficients = model.coef_[prediction]

vector_dense = vector.toarray()[0]

important_words = []

for i in range(len(vector_dense)):
   if vector_dense[i] > 0:
       important_words.append((feature_names[i], coefficients[i]))

important_words = sorted(important_words, key=lambda x: abs(x[1]), reverse=True)

print("\nExplanation:")
for word, weight in important_words[:5]:
   print(f"{word} → influence: {weight:.3f}")