

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
nltk.download('stopwords')
nltk.download('wordnet')

# =============================
# Step 2: Load Dataset
# =============================
# Dataset link: https://catalog.data.gov/dataset/consumer-complaint-database
data_path = Path(__file__).resolve().parent / "rows.csv"
df = pd.read_csv(data_path, low_memory=False)

# Keep only relevant columns
df = df[['Consumer complaint narrative', 'Product']]
df = df.rename(columns={'Consumer complaint narrative': 'complaint', 'Product': 'category'})
df = df.dropna()

# =============================
# Step 3: Filter Relevant Categories
# =============================
selected_categories = ['Credit reporting, repair, or other', 'Debt collection', 'Consumer Loan', 'Mortgage']
df = df[df['category'].isin(selected_categories)]

# Encode labels and retain mapping for later lookups
encoded_labels, category_levels = pd.factorize(df['category'])
df['label'] = encoded_labels
label_to_category = dict(enumerate(category_levels))

print("Data Shape:", df.shape)
print(df['category'].value_counts())

# =============================
# Step 4: Text Preprocessing
# =============================

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

df['clean_complaint'] = df['complaint'].apply(clean_text)

# =============================
# Step 5: Split Train/Test
# =============================
X_train, X_test, y_train, y_test = train_test_split(df['clean_complaint'], df['label'], test_size=0.2, random_state=42)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# =============================
# Step 6: Train Multiple Models
# =============================

models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC()
}

results = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc:.4f}")
    report_text = classification_report(y_test, y_pred)
    print(report_text)
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    results.append(
        {
            "model": name,
            "accuracy": acc,
            "precision_weighted": report_dict["weighted avg"]["precision"],
            "recall_weighted": report_dict["weighted avg"]["recall"],
            "f1_weighted": report_dict["weighted avg"]["f1-score"],
        }
    )

results_df = pd.DataFrame(results)
results_path = Path(__file__).resolve().parent / "model_results.csv"
results_df.to_csv(results_path, index=False)
print(f"\nSaved model performance summary to {results_path}")

# =============================
# Step 7: Model Evaluation
# =============================

# Example: Confusion matrix for best model (Linear SVM)
best_model = LinearSVC()
best_model.fit(X_train_tfidf, y_train)
y_pred = best_model.predict(X_test_tfidf)

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix - Linear SVM")
plt.show()

label_order = sorted(label_to_category.keys())
confusion_df = pd.DataFrame(
    cm,
    index=[label_to_category[i] for i in label_order],
    columns=[label_to_category[i] for i in label_order],
)
confusion_path = Path(__file__).resolve().parent / "confusion_matrix.csv"
confusion_df.to_csv(confusion_path)
print(f"Saved confusion matrix to {confusion_path}")

# =============================
# Step 8: Prediction Example
# =============================

def predict_complaint(text):
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    pred_label = best_model.predict(vectorized)[0]
    category = label_to_category[int(pred_label)]
    return category

example = "My loan was approved but then denied without reason"
print("\nPrediction Example:")
print("Complaint:", example)
print("Predicted Category:", predict_complaint(example))
