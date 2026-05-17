"""
=============================================================
  Titanic Survival Prediction — End-to-End ML Pipeline
=============================================================
A beginner-friendly ML project covering:
  • Exploratory Data Analysis (EDA)
  • Feature Engineering
  • Model Training (Logistic Regression, Random Forest, Gradient Boosting)
  • Evaluation & Visualization

Dataset: https://www.kaggle.com/competitions/titanic
"""

# ── 0. Imports ────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
import warnings
warnings.filterwarnings("ignore")

# Consistent style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

# ── 1. Load Data ──────────────────────────────────────────────────────────────
df = pd.read_csv(r"D:\New folder\TITANIC_SURVIVAL_PREDICTION\Titanic-Dataset.csv")
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\n── Missing Values ──")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\n── Survival Rate ──")
print(f"Survived: {df['Survived'].mean()*100:.1f}%")

# ── 2. Exploratory Data Analysis ──────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle("Titanic — Exploratory Data Analysis", fontsize=16, fontweight="bold", y=1.01)

# 2a. Survival by Sex
sex_survival = df.groupby("Sex")["Survived"].mean().rename({"female": "Female", "male": "Male"})
axes[0, 0].bar(sex_survival.index, sex_survival.values * 100, color=["#E07A5F", "#3D405B"], width=0.5)
axes[0, 0].set(title="Survival Rate by Sex", ylabel="Survival Rate (%)", ylim=(0, 100))
for i, v in enumerate(sex_survival.values):
    axes[0, 0].text(i, v * 100 + 2, f"{v*100:.1f}%", ha="center", fontweight="bold")

# 2b. Survival by Pclass
pclass_survival = df.groupby("Pclass")["Survived"].mean()
axes[0, 1].bar(["1st Class", "2nd Class", "3rd Class"], pclass_survival.values * 100,
               color=["#81B29A", "#F2CC8F", "#E07A5F"], width=0.5)
axes[0, 1].set(title="Survival Rate by Passenger Class", ylabel="Survival Rate (%)", ylim=(0, 100))
for i, v in enumerate(pclass_survival.values):
    axes[0, 1].text(i, v * 100 + 2, f"{v*100:.1f}%", ha="center", fontweight="bold")

# 2c. Age distribution by survival
df[df["Survived"] == 0]["Age"].dropna().plot.hist(ax=axes[1, 0], alpha=0.6, bins=30,
                                                    color="#E07A5F", label="Did not survive")
df[df["Survived"] == 1]["Age"].dropna().plot.hist(ax=axes[1, 0], alpha=0.6, bins=30,
                                                    color="#81B29A", label="Survived")
axes[1, 0].set(title="Age Distribution by Survival", xlabel="Age", ylabel="Count")
axes[1, 0].legend()

# 2d. Fare distribution by survival (log scale)
df[df["Survived"] == 0]["Fare"].plot.hist(ax=axes[1, 1], alpha=0.6, bins=40,
                                           color="#E07A5F", label="Did not survive")
df[df["Survived"] == 1]["Fare"].plot.hist(ax=axes[1, 1], alpha=0.6, bins=40,
                                           color="#81B29A", label="Survived")
axes[1, 1].set(title="Fare Distribution by Survival", xlabel="Fare (£)", ylabel="Count")
axes[1, 1].legend()

plt.tight_layout()
plt.savefig("eda_plots.png", bbox_inches="tight")
plt.show()
print("✓ EDA plots saved to eda_plots.png")

# ── 3. Feature Engineering ────────────────────────────────────────────────────
def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    df_ = data.copy()

    # Extract Title from Name
    df_["Title"] = df_["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
    rare = ["Lady", "Countess", "Capt", "Col", "Don", "Dr",
            "Major", "Rev", "Sir", "Jonkheer", "Dona"]
    df_["Title"] = df_["Title"].replace(rare, "Rare")
    df_["Title"] = df_["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    df_["Title"] = df_["Title"].map({"Mr": 0, "Miss": 1, "Mrs": 2, "Master": 3, "Rare": 4})

    # Family features
    df_["FamilySize"] = df_["SibSp"] + df_["Parch"] + 1
    df_["IsAlone"]    = (df_["FamilySize"] == 1).astype(int)
    df_["HasCabin"]   = df_["Cabin"].notna().astype(int)

    # Fill missing values
    df_["Age"] = df_.groupby(["Pclass", "Sex"])["Age"].transform(
        lambda x: x.fillna(x.median())
    )
    df_["Embarked"] = df_["Embarked"].fillna(df_["Embarked"].mode()[0])
    df_["Fare"]     = df_["Fare"].fillna(df_["Fare"].median())

    # Encode categoricals
    df_["AgeBand"]  = pd.cut(df_["Age"], bins=[0, 16, 32, 48, 64, 100],
                              labels=[0, 1, 2, 3, 4]).astype(float)
    df_["Sex"]      = (df_["Sex"] == "female").astype(int)
    df_["Embarked"] = df_["Embarked"].map({"S": 0, "C": 1, "Q": 2})

    return df_

df = engineer_features(df)

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare",
            "Embarked", "Title", "FamilySize", "IsAlone", "HasCabin", "AgeBand"]

X = df[FEATURES].fillna(0)
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n✓ Train size: {len(X_train)} | Test size: {len(X_test)}")

# ── 4. Model Training ─────────────────────────────────────────────────────────
models = {
    "Logistic Regression":  LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":        RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting":    GradientBoostingClassifier(n_estimators=100, random_state=42),
}

print("\n── Model Comparison (5-Fold CV) ──")
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    cv_scores  = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    test_acc   = accuracy_score(y_test, model.predict(X_test))
    results[name] = {"cv_mean": cv_scores.mean(), "cv_std": cv_scores.std(), "test_acc": test_acc}
    print(f"  {name:<25} CV: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%  |  Test: {test_acc*100:.2f}%")

# ── 5. Best Model — Detailed Evaluation ───────────────────────────────────────
best_name  = max(results, key=lambda k: results[k]["test_acc"])
best_model = models[best_name]
y_pred     = best_model.predict(X_test)

print(f"\n── Best Model: {best_name} ──")
print(classification_report(y_test, y_pred, target_names=["Did not Survive", "Survived"]))

# Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f"Model Evaluation — {best_name}", fontsize=14, fontweight="bold")

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=["Did not Survive", "Survived"])
disp.plot(ax=axes[0], colorbar=False, cmap="Blues")
axes[0].set_title("Confusion Matrix")

# Feature Importance
if hasattr(best_model, "feature_importances_"):
    fi = pd.Series(best_model.feature_importances_, index=FEATURES).sort_values()
    fi.plot.barh(ax=axes[1], color="#3D405B")
    axes[1].set_title("Feature Importances")
    axes[1].set_xlabel("Importance Score")

plt.tight_layout()
plt.savefig("model_evaluation.png", bbox_inches="tight")
plt.show()
print("✓ Evaluation plots saved to model_evaluation.png")

# ── 6. Model Comparison Bar Chart ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
names    = list(results.keys())
cv_means = [results[n]["cv_mean"] * 100 for n in names]
cv_stds  = [results[n]["cv_std"]  * 100 for n in names]
test_acc = [results[n]["test_acc"] * 100 for n in names]

x = np.arange(len(names))
bars1 = ax.bar(x - 0.2, cv_means, 0.35, yerr=cv_stds, label="CV Accuracy", color="#81B29A", capsize=5)
bars2 = ax.bar(x + 0.2, test_acc,  0.35, label="Test Accuracy", color="#3D405B")

ax.set(title="Model Comparison", ylabel="Accuracy (%)", xticks=x, xticklabels=names, ylim=(70, 95))
ax.legend()
ax.tick_params(axis="x", labelsize=10)
plt.tight_layout()
plt.savefig("model_comparison.png", bbox_inches="tight")
plt.show()
print("✓ Model comparison chart saved to model_comparison.png")

# ── 7. Predict on a Custom Passenger ─────────────────────────────────────────
print("\n── Custom Prediction Example ──")
custom = pd.DataFrame([{
    "Pclass": 3, "Sex": 0,      # 3rd class, male
    "Age": 22,   "SibSp": 1,   "Parch": 0,
    "Fare": 7.25, "Embarked": 0,
    "Title": 0,   "FamilySize": 2, "IsAlone": 0,
    "HasCabin": 0, "AgeBand": 1
}])

prob = best_model.predict_proba(custom[FEATURES])[0][1]
pred = best_model.predict(custom[FEATURES])[0]
print(f"Prediction: {'Survived 🟢' if pred == 1 else 'Did not survive 🔴'}")
print(f"Survival probability: {prob*100:.1f}%")

print("\n✅ All done! Check the generated .png files for visualizations.")
