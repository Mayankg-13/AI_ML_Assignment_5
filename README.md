# Employee Attrition Prediction using Decision Tree and Random Forest Classification

## Objective

The objective of this project is to predict employee attrition using Machine Learning classification algorithms. Two supervised learning models, Decision Tree and Random Forest, are developed and compared to determine which model provides better performance in predicting whether an employee is likely to leave the organization.

---

## Dataset Link

IBM HR Analytics Employee Attrition & Performance Dataset

https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

---

## Libraries Used

- pandas
- numpy
- matplotlib
- scikit-learn

---

## Methodology

1. Loaded the IBM HR Analytics Employee Attrition dataset using Pandas.
2. Displayed the first five records, dataset information, and summary statistics.
3. Identified numerical features, categorical features, and the target variable (Attrition).
4. Checked the dataset for missing values.
5. Removed unnecessary columns:
   - EmployeeCount
   - EmployeeNumber
   - Over18
   - StandardHours
6. Encoded all categorical variables using Label Encoding.
7. Split the dataset into:
   - 80% Training Data
   - 20% Testing Data
8. Trained two machine learning models:
   - Decision Tree Classifier
   - Random Forest Classifier (100 estimators)
9. Evaluated both models using:
   - Accuracy
   - Precision
   - Recall
   - F1-Score
10. Generated confusion matrices and plotted feature importance for the Random Forest model.

---

## Results

### Decision Tree Classifier

| Metric | Value |
|---------|-------|
| Accuracy | **0.7993** |
| Precision | **0.2368** |
| Recall | **0.2308** |
| F1-Score | **0.2338** |

### Random Forest Classifier

| Metric | Value |
|---------|-------|
| Accuracy | **0.8810** |
| Precision | **0.8333** |
| Recall | **0.1282** |
| F1-Score | **0.2222** |

### Top 10 Important Features (Random Forest)

1. MonthlyIncome
2. OverTime
3. Age
4. DailyRate
5. TotalWorkingYears
6. MonthlyRate
7. HourlyRate
8. DistanceFromHome
9. YearsAtCompany
10. NumCompaniesWorked

---

## Model Comparison

1. The Random Forest classifier achieved a higher accuracy (88.10%) compared to the Decision Tree classifier (79.93%), indicating better overall prediction performance.
2. Random Forest produced a much higher precision (83.33%), meaning it made fewer false positive predictions than the Decision Tree.
3. The Decision Tree achieved a higher recall (23.08%) and slightly better F1-score (23.38%) than the Random Forest, indicating it identified more actual attrition cases in this dataset.
4. Overall, the Random Forest classifier is more reliable because it combines multiple decision trees, reducing overfitting and improving prediction stability.

---

## Conclusion

The employee attrition prediction models were developed using both Decision Tree and Random Forest classifiers and evaluated on the same testing dataset. Based on the evaluation metrics, the Random Forest classifier achieved the highest overall accuracy (88.10%) and significantly higher precision (83.33%), making it more effective for correctly identifying employee attrition while reducing false positives. Although the Decision Tree obtained a slightly better recall and F1-score, its overall predictive performance was lower.

Random Forest generally outperforms Decision Trees because it combines the predictions of multiple decision trees, reducing overfitting and improving generalization on unseen data. A Decision Tree is simple to understand and interpret but can easily overfit the training data, leading to poor performance on new data. In contrast, Random Forest provides better accuracy and robustness but requires more computational resources and is more difficult to interpret due to its ensemble nature.

Overall, Random Forest is the preferred model for employee attrition prediction because it provides more accurate and reliable predictions for this dataset.

---

## Repository Structure

```
Assignment-5/
│── Assignment-5.py
│── README.md
└── WA_Fn-UseC_-HR-Employee-Attrition.csv
```

---

## Author

**Name:** Your Name

**Registration Number:** Your Registration Number

**Course:** AI-ML Assignment 5

**Topic:** Employee Attrition Prediction using Decision Tree and Random Forest Classification