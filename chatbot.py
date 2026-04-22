import pickle
from preprocessing import clean_text

with open("model.pkl", "rb") as f:
   model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
   vectorizer = pickle.load(f)

labels = {
   0: "Negative ",
   1: "Positive ",
   2: "Neutral "
}

print(" Chatbot started (type 'exit' to quit)\n")

while True:
   text = input("You: ")

   if text.lower() == "exit":
       print("Bot: Goodbye ")
       break

   cleaned = clean_text(text)
   vector = vectorizer.transform([cleaned])
   prediction = model.predict(vector)[0]

   if prediction == 1:
       response = "I feel positive vibes!"
   elif prediction == 0:
       response = "That sounds negative "
   else:
       response = "Seems neutral "

   print("Bot:", response)