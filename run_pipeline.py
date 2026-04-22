from pipeline import *
from evaluate import evaluate_model

df = load_dataset("data/sentiment_data.csv")

df['label'] = df['sentiment'].map({
   'positive': 1,
   'negative': 0,
   'neutral': 2
})

explore_dataset(df)

df = preprocess_dataset(df)

X, vectorizer = extract_features(df['clean_text'])
y = df['label']

X_train, X_test, y_train, y_test = split_data(X, y)

model = train_model(X_train, y_train, model_name="lr")

evaluate_model(model, X_test, y_test)

save_model(model, vectorizer)