import pandas as pd
from preprocessing import clean_text
from features import get_tfidf_features
from train_model import train_naive_bayes, split_data
from evaluate import evaluate_model

# 1. Load data
df = pd.read_csv("data/sentiment_data.csv")

# 2. Clean text
df['clean_text'] = df['text'].apply(clean_text)

# 3. Convert labels to numbers
df['label'] = df['label'].map({
   'positive': 1,
   'negative': 0,
   'neutral': 2
})

# 4. Feature extraction
X, vectorizer = get_tfidf_features(df['clean_text'])
y = df['label']

# 5. Split data
X_train, X_test, y_train, y_test = split_data(X, y)

# 6. Train model
model = train_naive_bayes(X_train, y_train)

# 7. Evaluate
evaluate_model(model, X_test, y_test)