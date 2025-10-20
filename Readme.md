# Consumer Complaint Text Classification

This project demonstrates a complete multi-class text classification workflow on the Consumer Financial Protection Bureau (CFPB) consumer complaint dataset.  
The goal is to classify complaint narratives into four product categories:

1. Credit reporting, repair, or other  
2. Debt collection  
3. Consumer Loan  
4. Mortgage

## Project Structure

- `file.py` – main training script that performs data loading, preprocessing, model training, evaluation, and prediction.
- `rows.csv` – pre-downloaded CFPB complaint subset used by the script (must be placed in the same directory).
- `model_results.csv` – generated file summarizing model metrics (created after running the script).
- `confusion_matrix.csv` – generated confusion matrix for the best model.

## Workflow Summary

1. **Data Preparation**
   - Load raw complaints from `rows.csv`.
   - Filter to the four target product categories.
   - Encode labels and maintain the mapping for later interpretation.

2. **Text Pre-processing**
   - Remove non-letter characters, lowercase text.
   - Tokenize, remove English stopwords, and lemmatize words using NLTK.

3. **Feature Engineering**
   - Apply TF-IDF vectorization with unigrams and bigrams (max 5000 features).

4. **Model Training & Comparison**
   - Train Logistic Regression, Multinomial Naive Bayes, and Linear SVM classifiers.
   - Evaluate each model with accuracy and weighted precision/recall/F1.
   - Persist comparison metrics to `model_results.csv`.

5. **Model Evaluation**
   - Refit the best model (Linear SVM) on the training data.
   - Compute confusion matrix and persist to `confusion_matrix.csv`.

6. **Prediction**
   - Expose `predict_complaint` helper to classify new free-text complaints.

## Prerequisites

- Python 3.10+
- Install dependencies:

  ```bash
  python -m pip install pandas numpy scikit-learn requests rich joblib nltk seaborn matplotlib
  python -m nltk.downloader stopwords wordnet
  ```

## Running the Project

1. Ensure `rows.csv` sits beside `file.py`.
2. Execute the script:

   ```bash
   python file.py
   ```

   This prints training progress, metrics, sample predictions, and writes the results files.

3. Inspect outputs:
   - `model_results.csv` – Compare classifier performance.
   - `confusion_matrix.csv` – Analyze class-wise performance.

## Notes

- The CFPB dataset is large; consider sub-sampling if you run into memory constraints.
- Adjust TF-IDF parameters or model hyperparameters inside `file.py` to experiment further.
- The project currently uses Linear SVM as the baseline best model; extend the `models` dictionary to try more classifiers.

## Screenshots
![GitHub Actions build summary](screenshots/Screenshot%202025-10-20%20230656.png)
![Workflow job detail](screenshots/Screenshot%202025-10-20%20230705.png)
![Training metrics output](screenshots/Screenshot%202025-10-20%20235331.png)
![Confusion matrix plot](screenshots/Screenshot%202025-10-20%20235348.png)
![Prediction example run](screenshots/Screenshot%202025-10-20%20235353.png)
![Model comparison table](screenshots/Screenshot%202025-10-20%20235359.png)
![Repository structure explorer](screenshots/Screenshot%202025-10-20%20235404.png)

