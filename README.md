# Titanic Survival Prediction | Machine Learning Project

## 1. Project Overview

This project focuses on developing machine learning classification models to predict passenger survival during the Titanic disaster.

Using the Titanic dataset from Kaggle, I explored passenger characteristics, performed data preprocessing and feature engineering, and developed predictive models to investigate patterns associated with survival.

The project demonstrates an end-to-end machine learning workflow, from exploratory data analysis to model development, performance evaluation, and hyperparameter optimization.

## 2. Project Objectives

- Explore and understand the Titanic passenger dataset.
- Identify patterns and relationships between passenger characteristics and survival.
- Handle missing values and prepare data for machine learning.
- Perform feature engineering to extract meaningful information.
- Develop and compare different classification algorithms.
- Evaluate model performance using cross-validation.
- Optimize model hyperparameters using GridSearchCV.
- Generate predictions for the Kaggle competition test dataset.

## 3. Dataset

**Source:** [Kaggle – Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/data)

The dataset contains passenger information, including:

| Feature | Description |
|---|---|
| PassengerId | Unique passenger identifier |
| Pclass | Passenger ticket class |
| Name | Passenger name |
| Sex | Passenger gender |
| Age | Passenger age |
| SibSp | Number of siblings/spouses aboard |
| Parch | Number of parents/children aboard |
| Ticket | Ticket number |
| Fare | Passenger fare |
| Cabin | Cabin identification |
| Embarked | Port of embarkation |

**Target variable:**
- `Survived = 0`: Did not survive.
- `Survived = 1`: Survived.

## 4. Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## 5. Methodology

### 5.1 Exploratory Data Analysis (EDA)

Explored the dataset to understand its structure, identify missing values, examine feature distributions, and investigate relationships between passenger characteristics and survival.

Analyses included survival patterns across passenger class, sex, age groups, family composition, and passenger titles.

### 5.2 Data Preprocessing

Prepared the dataset for machine learning by:

- Handling missing numerical and categorical values using `SimpleImputer`.
- Separating numerical and categorical features.
- Scaling numerical features using `StandardScaler`.
- Encoding categorical variables using `OneHotEncoder`.
- Building reusable preprocessing workflows with `Pipeline` and `ColumnTransformer`.

### 5.3 Feature Engineering

Created additional features to capture potentially meaningful relationships in the dataset.

| Engineered Feature | Description |
|---|---|
| AgeBracket | Categorized passengers into age groups |
| RelativesOnboard | Combined siblings/spouses and parents/children aboard |
| IsAlone | Identified passengers travelling alone |
| Title | Extracted titles such as Mr, Mrs, Miss, and Master |
| Deck | Extracted deck information from cabin records |

These features were introduced to explore whether additional passenger characteristics could improve model performance.

## 6. Model Development and Comparison

Developed and evaluated different classification algorithms, including:

- Random Forest Classifier
- Support Vector Classifier (SVC)

### Baseline Model Performance

The initial models were evaluated using 10-fold cross-validation.

| Model | Evaluation Method | Mean Accuracy |
|---|---|---:|
| Random Forest Classifier | 10-fold Cross-Validation | 81.38% |
| Support Vector Classifier | 10-fold Cross-Validation | 82.49% |

The baseline SVC achieved a higher mean cross-validation accuracy than the Random Forest model by approximately 1.11 percentage points.

### Hyperparameter Optimization

Applied `GridSearchCV` to systematically investigate different SVC hyperparameter combinations.

The search included:

- `C`: Regularization parameter.
- `kernel`: Kernel function.
- `degree`: Degree of the polynomial kernel.

The best parameter combination identified in the experiment was:

```python
{
    'C': 10,
    'degree': 2,
    'kernel': 'poly'
}
```

The final tuned model performance will be documented after completing the evaluation.

## 7. Model Evaluation

Model evaluation involved:

- Cross-validation to estimate generalization performance.
- Accuracy comparison between classification algorithms.
- Confusion matrix analysis.
- Hyperparameter optimization using GridSearchCV.

## 8. Key Learning Outcomes

This project provided practical experience in:

- Building end-to-end machine learning workflows.
- Exploratory data analysis and feature engineering.
- Designing reusable data preprocessing pipelines.
- Comparing classification algorithms.
- Applying cross-validation for model evaluation.
- Understanding hyperparameter optimization.
- Preparing predictions for a real-world Kaggle competition.

## 9. Future Improvements

- Further optimize model hyperparameters.
- Explore additional feature engineering techniques.
- Investigate ensemble learning approaches.
- Evaluate additional classification algorithms.
- Improve model generalization and Kaggle leaderboard performance.

## 10. Project Structure

```text
Titanic-Survival-Prediction/
│
├── Titanic_Survival_Prediction.ipynb
├── README.md
├── .gitignore
└── datasets/
    ├── train.csv
    └── test.csv
```

*The structure will be updated to reflect the actual repository contents.*

## 11. Author

**Abubakre Omobowale Oseni**

Electrical and Electronics Engineering Graduate | Machine Learning & Data Science Enthusiast

Interested in Machine Learning, Artificial Intelligence, Predictive Modelling, and Data-Driven Engineering Solutions.

---

This project is part of my continuous development in machine learning through practical experimentation, predictive modelling, and real-world datasets.
