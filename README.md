#  Titanic Survival Prediction

A complete beginner-friendly Machine Learning project predicting Titanic passenger survival using Python and scikit-learn.

## Results

| Model | CV Accuracy | Test Accuracy |
|---|---|---|
| Logistic Regression | 81.37% ± 1.57% | 79.33% |
| Gradient Boosting | 82.94% ± 2.40% | 82.68% |
| **Random Forest** | **80.13% ± 3.79%** | **84.36%** ✅ |

##  Project Structure

```
titanic-survival-prediction/
├── titanic_survival_prediction.ipynb   # Full notebook with EDA + modeling
├── titanic_survival_prediction.py      # Clean Python script version
├── Titanic-Dataset.csv                 # Dataset
└── README.md
```

##  Key Findings

- **Women survived at 74%** vs only **19% of men** ("women and children first")
- **1st class passengers survived at 63%** vs just **24% in 3rd class**
- Top predictive features: **Fare, Age, Sex, Title** (extracted from Name)

## Techniques Used

- **EDA**: Survival distributions across sex, class, age, fare
- **Feature Engineering**: Title extraction, family size, alone flag, cabin presence
- **Models**: Logistic Regression, Random Forest, Gradient Boosting
- **Evaluation**: 5-Fold Cross Validation, Confusion Matrix, Classification Report

##  How to Run

```bash
# Install dependencies
pip install pandas scikit-learn matplotlib seaborn

# Run the script
python titanic_survival_prediction.py

# Or open the notebook
jupyter notebook titanic_survival_prediction.ipynb
```

##  Dependencies

```
pandas
numpy
scikit-learn
matplotlib
seaborn
```

## Dataset

The [Titanic dataset](https://www.kaggle.com/competitions/titanic) from Kaggle contains data on 891 passengers including demographics, ticket class, cabin info, and survival status.

---
*Built as a portfolio project to demonstrate end-to-end ML skills: data cleaning, EDA, feature engineering, model training, and evaluation.*
