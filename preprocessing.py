import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords')

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()
def clean_text(text):
   text = str(text)

   text = text.lower()
   text = re.sub(r"http\S+", "", text)
   text = re.sub(r"[^a-zA-Z]", " ", text)

   words = text.split()
   words = [stemmer.stem(w) for w in words if w not in stop_words]

   return " ".join(words)