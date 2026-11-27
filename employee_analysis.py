# %% [markdown]
# # Employee Performance Analysis using Linear & Logistic Regression
# **Dataset:** HRDataset_v14.csv (311 employees, 36 columns)
#
# **Objectives**
# 1. Explore and visualise the data (Matplotlib + Seaborn)
# 2. Linear Regression  -> predict an employee's **Salary**
# 3. Logistic Regression -> predict whether an employee **left the company** (Termd = 1)

# %% Step 1: Import libraries
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # lets the script save charts without opening windows
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_score, recall_score,
                             confusion_matrix, classification_report)

sns.set_theme(style="whitegrid")
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "HRDataset_v14.csv")
OUT = os.path.join(BASE, "charts")
os.makedirs(OUT, exist_ok=True)

def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=150)
    plt.close()

# %% Step 2: Load the data
df = pd.read_csv(DATA)
df["Department"] = df["Department"].str.strip()   # remove extra spaces
print("Shape:", df.shape)
print(df[["Salary", "EngagementSurvey", "EmpSatisfaction", "SpecialProjectsCount",
          "DaysLateLast30", "Absences", "PerfScoreID", "Termd"]].describe().round(2))

# %% Step 3: Data cleaning
print("\nMissing values (only columns that have some):")
print(df.isna().sum()[df.isna().sum() > 0])
# DateofTermination is empty for current employees and ManagerID has 8 blanks.
# Neither is used in our models, so no rows need to be removed.
print("Duplicate rows:", df.duplicated().sum())

# %% Step 4: Exploratory Data Analysis (charts)
# Chart 1 - Salary distribution (Matplotlib)
plt.figure(figsize=(7, 4))
plt.hist(df["Salary"], bins=25, color="steelblue", edgecolor="white")
plt.title("Distribution of Employee Salary")
plt.xlabel("Salary ($)"); plt.ylabel("Number of employees")
save("01_salary_distribution.png")

# Chart 2 - Employees by department (Seaborn)
plt.figure(figsize=(8, 4))
order = df["Department"].value_counts().index
sns.countplot(data=df, y="Department", order=order, color="steelblue")
plt.title("Number of Employees by Department")
plt.xlabel("Employees"); plt.ylabel("")
save("02_department_count.png")

# Chart 3 - Performance score counts (Seaborn)
plt.figure(figsize=(7, 4))
perf_order = ["Exceeds", "Fully Meets", "Needs Improvement", "PIP"]
sns.countplot(data=df, x="PerformanceScore", order=perf_order, palette="viridis", hue="PerformanceScore", legend=False)
plt.title("Performance Score Distribution")
plt.xlabel("Performance score"); plt.ylabel("Employees")
save("03_performance_score.png")

# Chart 4 - Average salary by department (Seaborn)
plt.figure(figsize=(8, 4))
sns.barplot(data=df, y="Department", x="Salary", order=df.groupby("Department")["Salary"].mean().sort_values(ascending=False).index,
            color="seagreen", errorbar=None)
plt.title("Average Salary by Department")
plt.xlabel("Average salary ($)"); plt.ylabel("")
save("04_avg_salary_by_department.png")

# Chart 5 - Engagement vs performance (Seaborn boxplot)
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="PerformanceScore", y="EngagementSurvey", order=perf_order,
            palette="Set2", hue="PerformanceScore", legend=False)
plt.title("Engagement Survey Score by Performance Score")
save("05_engagement_vs_performance.png")

# Chart 6 - Employees who left vs stayed (Matplotlib pie)
plt.figure(figsize=(5, 5))
counts = df["Termd"].value_counts().sort_index()
plt.pie(counts, labels=["Still employed", "Terminated"], autopct="%1.1f%%",
        colors=["#4c72b0", "#dd8452"], startangle=90)
plt.title("Employee Attrition")
save("06_attrition_pie.png")

# Chart 7 - Correlation heatmap (Seaborn)
num_cols = ["Salary", "EngagementSurvey", "EmpSatisfaction", "SpecialProjectsCount",
            "DaysLateLast30", "Absences", "PerfScoreID", "Termd"]
plt.figure(figsize=(8, 6))
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
save("07_correlation_heatmap.png")

# Chart 8 - Engagement vs satisfaction scatter (Seaborn)
plt.figure(figsize=(7, 4))
sns.scatterplot(data=df, x="EngagementSurvey", y="Salary", hue="Department", alpha=0.7)
plt.title("Salary vs Engagement Survey Score")
plt.legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
save("08_salary_vs_engagement.png")

print("\nSaved 8 EDA charts to:", OUT)

# %% Step 5: Linear Regression - predict Salary
features_lin = ["EngagementSurvey", "EmpSatisfaction", "SpecialProjectsCount",
                "Absences", "DaysLateLast30", "PerfScoreID", "Department"]
X = pd.get_dummies(df[features_lin], columns=["Department"], drop_first=True)  # text -> numbers
y = df["Salary"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lin = LinearRegression().fit(X_train, y_train)
pred = lin.predict(X_test)

mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)
print("\n===== LINEAR REGRESSION (target: Salary) =====")
print(f"MAE  : ${mae:,.0f}")
print(f"RMSE : ${rmse:,.0f}")
print(f"R2   : {r2:.3f}")

coef = pd.Series(lin.coef_, index=X.columns).sort_values()
print("\nCoefficients:\n", coef.round(1))

# Chart 9 - Actual vs predicted
plt.figure(figsize=(6, 5))
plt.scatter(y_test, pred, alpha=0.7, color="steelblue")
lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
plt.plot(lims, lims, "r--", label="Perfect prediction")
plt.xlabel("Actual salary ($)"); plt.ylabel("Predicted salary ($)")
plt.title(f"Linear Regression: Actual vs Predicted (R² = {r2:.2f})")
plt.legend()
save("09_linear_actual_vs_predicted.png")

# Chart 10 - Residuals
plt.figure(figsize=(7, 4))
sns.histplot(y_test - pred, bins=20, kde=True, color="purple")
plt.title("Residuals (Actual - Predicted Salary)")
plt.xlabel("Error ($)")
save("10_linear_residuals.png")

# Chart 11 - Coefficients
plt.figure(figsize=(8, 5))
coef.plot(kind="barh", color=np.where(coef > 0, "seagreen", "indianred"))
plt.title("Linear Regression Coefficients")
plt.xlabel("Effect on salary ($)")
save("11_linear_coefficients.png")

# %% Step 6: Logistic Regression - predict attrition (Termd)
features_log = ["EngagementSurvey", "EmpSatisfaction", "SpecialProjectsCount",
                "Absences", "DaysLateLast30", "PerfScoreID", "Salary"]
Xc = df[features_log]
yc = df["Termd"]

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    Xc, yc, test_size=0.2, random_state=42, stratify=yc)

scaler = StandardScaler().fit(Xc_train)          # scale features so coefficients are comparable
Xc_train_s, Xc_test_s = scaler.transform(Xc_train), scaler.transform(Xc_test)

# class_weight="balanced" stops the model from just predicting "stayed" for everyone
logi = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xc_train_s, yc_train)
yc_pred = logi.predict(Xc_test_s)

print("\n===== LOGISTIC REGRESSION (target: Termd, 1 = left) =====")
print(f"Accuracy : {accuracy_score(yc_test, yc_pred):.3f}")
print(f"Precision: {precision_score(yc_test, yc_pred):.3f}")
print(f"Recall   : {recall_score(yc_test, yc_pred):.3f}")
print("\nClassification report:\n", classification_report(yc_test, yc_pred, target_names=["Stayed", "Left"]))

# Chart 12 - Confusion matrix
plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(yc_test, yc_pred), annot=True, fmt="d", cmap="Blues",
            xticklabels=["Stayed", "Left"], yticklabels=["Stayed", "Left"])
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.title("Logistic Regression: Confusion Matrix")
save("12_logistic_confusion_matrix.png")

# Chart 13 - Feature importance (standardised coefficients)
lcoef = pd.Series(logi.coef_[0], index=features_log).sort_values()
plt.figure(figsize=(8, 4))
lcoef.plot(kind="barh", color=np.where(lcoef > 0, "indianred", "seagreen"))
plt.title("Logistic Regression Coefficients\n(positive = more likely to leave)")
save("13_logistic_coefficients.png")
print("\nLogistic coefficients:\n", lcoef.round(3))

# %% Step 7: Conclusions
print("""
===== CONCLUSIONS =====
1. Salary differs mostly by department (IT / Software Engineering / Executive
   pay more than Production), which is why Department matters in the linear model.
2. Linear regression explains about 40% of the variation in salary (see R2 above);
   the rest depends on factors not in the model such as job position and experience.
3. Logistic regression is a WEAK predictor of attrition (accuracy about 56%, barely
   better than guessing). The features used (engagement, absences, days late,
   special projects) carry little signal. Employees with more special projects were
   less likely to leave, while more days late was linked to leaving.
4. Limitation: the Executive Office has only 1 employee, so its salary coefficient
   is unreliable. Future work: add tenure, position and manager as features.
""")
