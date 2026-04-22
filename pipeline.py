import pandas as pd
import re
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from preprocessing import clean_text
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords')

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

# 1. Load dataset
def load_dataset(path):
   return pd.read_csv(path)

# 2. Explore dataset
def explore_dataset(df):
   print(df.head())
   print("\nMissing values:\n", df.isnull().sum())
   print("\nClass distribution:\n", df['label'].value_counts())



# 4. Preprocess dataset
def preprocess_dataset(df):
   df['clean_text'] = df['text'].apply(clean_text)
   return df

# 5. Feature extraction
def extract_features(texts):
   vectorizer = TfidfVectorizer(max_features=5000)
   X = vectorizer.fit_transform(texts)
   return X, vectorizer

# 6. Split data
def split_data(X, y):
   return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 7. Train model
def train_model(X_train, y_train, model_name="lr"):
   if model_name == "nb":
       model = MultinomialNB()
   else:
       model = LogisticRegression(max_iter=200)

   model.fit(X_train, y_train)
   return model

# 9. Save model
def save_model(model, vectorizer):
   with open("model.pkl", "wb") as f:
       pickle.dump(model, f)

   with open("vectorizer.pkl", "wb") as f:
       pickle.dump(vectorizer, f)

# 10. Load model
def load_model():
   with open("model.pkl", "rb") as f:
       model = pickle.load(f)

   with open("vectorizer.pkl", "rb") as f:
       vectorizer = pickle.load(f)

   return model, vectorizer

# 11. Predict
def predict(text, model, vectorizer):
   text = clean_text(text)
   text_vector = vectorizer.transform([text])
   prediction = model.predict(text_vector)

   return prediction[0]