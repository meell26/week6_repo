from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

def train_naive_bayes(X, y):
   model = MultinomialNB()
   model.fit(X, y)
   return model

def train_logistic_regression(X, y):
   model = LogisticRegression(max_iter=200)
   model.fit(X, y)
   return model

def split_data(X, y):
   from sklearn.model_selection import train_test_split
   return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)