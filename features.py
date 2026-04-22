from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

def get_tfidf_features(texts):
   vectorizer = TfidfVectorizer(max_features=5000)
   X = vectorizer.fit_transform(texts)
   return X, vectorizer

def get_bow_features(texts):
   vectorizer = CountVectorizer(max_features=5000)
   X = vectorizer.fit_transform(texts)
   return X, vectorizer