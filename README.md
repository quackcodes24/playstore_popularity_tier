# playstore_popularity_tier
Machine learning project that predicts a Google Play app's popularity tier (Niche, Growing, Popular, Mega) from its store-page details. Compares 7 classifiers on 9,658 apps; best model reaches 86.6 % accuracy.


# Predicting App Popularity on the Google Play Store

A machine learning project that predicts how popular a mobile app will become, using only the details on its Google Play Store page.

## Overview

Each of 9,658 apps is classified into one of four popularity tiers by install count:

| Tier | Installs | Apps |
|---|---|---|
| Niche | < 10K | 3,144 |
| Growing | 10K – 1M | 3,116 |
| Popular | 1M – 10M | 2,024 |
| Mega | ≥ 10M | 1,374 |

## Approach

1. **Data cleaning:** removed duplicates and corrupted rows, and converted text values ("19M", "$4.99", "10,000+") into numbers
2. **Feature engineering:** 11 features, including rating, reviews, size, price, content rating, category and days since the last update
3. **Exploratory analysis:** distributions, tier comparisons and a correlation analysis
4. **Clustering:** K-Means, K-Means++ and DBSCAN
5. **Classification:** Logistic Regression, KNN, Gaussian & Multinomial Naive Bayes, SVM, Random Forest and AdaBoost
6. **Feature selection & reduction:** ANOVA F-test and PCA
7. **Evaluation:** stratified 5-fold cross-validation, accuracy, macro-F1 and voting ensembles

## Results

| Model | CV Accuracy | Macro-F1 |
|---|---|---|
| **Logistic Regression** | **86.6 %** | **0.855** |
| Random Forest | 86.2 % | 0.848 |
| Hard Voting | 85.9 % | 0.846 |
| Linear SVM | 82.7 % | 0.796 |
| Multinomial NB | 81.3 % | 0.799 |
| AdaBoost | 80.2 % | 0.773 |
| KNN | 76.5 % | 0.744 |

**Key findings**
- Review count is by far the strongest predictor of popularity (r = 0.92).
- Keeping only the top 3 ANOVA features improved KNN and Naive Bayes by 10–20 points.
- PCA needed 14 of 43 components for 95 % variance, which gave little compression.
- Voting ensembles did not beat the best single model.

## Repository Structure

```
├── PlayStore_Project_Updated.ipynb               # full analysis notebook
├── playstore_predictor.py                        # standalone prediction script
├── playstore_model.pkl                           # trained model
├── example_new_apps.csv                          # sample input
└── PlayStore_Popularity_Presentation_final.pptx  # project presentation
```

## Usage

**Run the notebook:** open it in Google Colab, upload `googleplaystore.csv` and run all cells.

**Predict new apps:**
```bash
python playstore_predictor.py example_new_apps.csv
```
or in Python:
```python
from playstore_predictor import predict_new
results = predict_new("new_apps.csv")
```
The input CSV needs the same columns as `googleplaystore.csv`; the `Installs` column is not required.

**Requirements:** Python 3, NumPy, pandas, matplotlib

## Dataset

[Google Play Store Apps](https://www.kaggle.com/datasets/lava18/google-play-store-apps) on Kaggle
