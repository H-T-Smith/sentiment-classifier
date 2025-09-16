# src/03_baseline_tfidf.py
from datasets import load_from_disk
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# load the small saved sets
train = load_from_disk("../data/train_small").to_pandas()
valid = load_from_disk("../data/valid_small").to_pandas()

# vectorize
vec = TfidfVectorizer(max_features=20000, ngram_range=(1,2))
X_train = vec.fit_transform(train["text"])
X_valid = vec.transform(valid["text"])

# train model
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, train["label"])

# evaluate
preds = clf.predict(X_valid)
print("Accuracy:", accuracy_score(valid["label"], preds))
print(classification_report(valid["label"], preds))

# save vectorizer + model
joblib.dump(vec, "../models/tfidf_vectorizer.joblib")
joblib.dump(clf, "../models/logreg_baseline.joblib")
print("Saved baseline to models/")
