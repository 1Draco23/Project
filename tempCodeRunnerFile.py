# ============================================
# MLB Salary Prediction Project
# ============================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error


# ============================================
# 1. Load Dataset
# ============================================

url = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/ISLR/Hitters.csv"

df = pd.read_csv(url)


# ============================================
# 2. Fix Player Name Column (IMMEDIATELY after loading)
# ============================================

# Always rename the first column to "Player" regardless of what it's called
first_col = df.columns[0]
df.rename(columns={first_col: "Player"}, inplace=True)

print("\nColumns in dataset:")
print(df.columns.tolist())

print("\nFirst rows of dataset:")
print(df.head())


# ============================================
# 3. Data Cleaning
# ============================================

# Remove players without salary
df = df.dropna(subset=["Salary"])

# Reset index cleanly after dropping rows
df = df.reset_index(drop=True)

print("\nTotal players after cleaning:", len(df))


# ============================================
# 4. Correlation Heatmap
# ============================================

plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Between Player Statistics")
plt.tight_layout()
plt.show()


# ============================================
# 5. Select Features
# ============================================

features = ["Hits", "HmRun", "Runs", "RBI", "Walks", "Years"]

X = df[features]
y = df["Salary"]


# ============================================
# 6. Train Test Split
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ============================================
# 7. Train Linear Regression Model
# ============================================

model = LinearRegression()
model.fit(X_train, y_train)


# ============================================
# 8. Predictions
# ============================================

predictions = model.predict(X_test)


# ============================================
# 9. Model Evaluation
# ============================================

print("\nModel Performance")
print("R2 Score      :", round(r2_score(y_test, predictions), 4))
print("Mean Abs Error:", round(mean_absolute_error(y_test, predictions), 2))


# ============================================
# 10. Show Beta Values
# ============================================

print("\nRegression Coefficients")

coef_df = pd.DataFrame({
    "Feature": features,
    "Beta Value": model.coef_
})

print(coef_df.to_string(index=False))
print("\nIntercept:", round(model.intercept_, 4))


# ============================================
# 11. Add Predictions to Dataset
# ============================================

df["Predicted_Salary"] = model.predict(X)
df["Difference"] = df["Salary"] - df["Predicted_Salary"]


# ============================================
# 12. Show Player Predictions
# ============================================

print("\nSample Player Predictions:")
print(
    df[["Player", "Salary", "Predicted_Salary"]]
    .head(10)
    .to_string(index=False)
)


# ============================================
# 13. Underpaid Players
# ============================================

print("\nMost Underpaid Players (Salary much lower than predicted):")
print(
    df[["Player", "Salary", "Predicted_Salary", "Difference"]]
    .sort_values(by="Difference")
    .head(10)
    .to_string(index=False)
)


# ============================================
# 14. Overpaid Players
# ============================================

print("\nMost Overpaid Players (Salary much higher than predicted):")
print(
    df[["Player", "Salary", "Predicted_Salary", "Difference"]]
    .sort_values(by="Difference", ascending=False)
    .head(10)
    .to_string(index=False)
)


# ============================================
# 15. Plot Actual vs Predicted
# ============================================

plt.figure(figsize=(8, 6))

sns.scatterplot(x=df["Salary"], y=df["Predicted_Salary"], alpha=0.7)

plt.plot(
    [df["Salary"].min(), df["Salary"].max()],
    [df["Salary"].min(), df["Salary"].max()],
    color="red",
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Salary ($K)")
plt.ylabel("Predicted Salary ($K)")
plt.title("Actual vs Predicted MLB Salaries")
plt.legend()
plt.tight_layout()
plt.show()