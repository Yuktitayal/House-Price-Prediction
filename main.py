
print("Welcome to House Price Prediction Project!")
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Dataset load karna
df = pd.read_csv("Housing.csv")

# First 5 rows dekhna
print(df.head())
print("Shape of Dataset:")
print(df.shape)
print("\nColumn Names:")
print(df.columns)
print("\nDataset Information:")
df.info()
print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nData Types:")
print(df.dtypes)

yes_no_columns = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea"
]

for column in yes_no_columns:
    df[column] = df[column].map({"yes": 1, "no": 0})

print("\nAfter Encoding:")
print(df.head())
# One-Hot Encoding
df = pd.get_dummies(df, columns=["furnishingstatus"], dtype=int)

print("\nAfter One-Hot Encoding:")
print(df.head())

print("\nNew Shape:")
print(df.shape)


# Features aur Target

X = df.drop("price", axis=1)

y = df["price"]

print("Features")

print(X.head())

print()

print("Target")

print(y.head())

X_train, X_test, y_train, y_test = train_test_split(

X,

y,

test_size=0.2,

random_state=42

)

print()

print("Training Shape")

print(X_train.shape)

print()

print("Testing Shape")

print(X_test.shape)


# Model banana
model = LinearRegression()

# Model train karna
model.fit(X_train, y_train)

print("Model Trained Successfully!")

print("\nModel Coefficients:")
print(model.coef_)

print("\nIntercept:")
print(model.intercept_)

# Prediction
y_pred = model.predict(X_test)

print("Actual Prices:")
print(y_test.head())

print("\nPredicted Prices:")
print(y_pred[:5])

mse = mean_squared_error(y_test, y_pred)

print("\nMean Squared Error:")
print(mse)

r2 = r2_score(y_test, y_pred)

print("\nR2 Score:")
print(r2)

comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\nComparison:")
print(comparison.head(10))
plt.figure(figsize=(8,5))

sns.histplot(df["price"],bins=30)

plt.title("House Price Distribution")

plt.xlabel("Price")

plt.ylabel("Number of Houses")

plt.savefig("outputs/price_distribution.png",dpi=300,bbox_inches="tight")

plt.show()
plt.figure(figsize=(8,5))

sns.scatterplot(x=df["area"],y=df["price"])

plt.title("Area vs Price")

plt.xlabel("Area")

plt.ylabel("Price")

plt.savefig("outputs/area_vs_price.png",dpi=300,bbox_inches="tight")

plt.show()

plt.figure(figsize=(6,4))

sns.countplot(x=df["bedrooms"])

plt.title("Bedrooms Count")

plt.xlabel("Bedrooms")

plt.ylabel("Count")

plt.savefig("outputs/bedrooms_count.png",dpi=300,bbox_inches="tight")

plt.show()
plt.figure(figsize=(12,8))

sns.heatmap(df.corr(),
            annot=True,
            cmap="coolwarm")

plt.title("Correlation Heatmap")

plt.savefig("outputs/correlation_heatmap.png",
            dpi=300,
            bbox_inches="tight")

plt.show()
plt.figure(figsize=(8,6))

plt.scatter(y_test,y_pred)

plt.xlabel("Actual Price")

plt.ylabel("Predicted Price")

plt.title("Actual vs Predicted")

plt.savefig("outputs/actual_vs_predicted.png",
            dpi=300,
            bbox_inches="tight")

plt.show()
residuals=y_test-y_pred

plt.figure(figsize=(8,6))

plt.scatter(y_pred,residuals)

plt.axhline(y=0,linestyle="--")

plt.xlabel("Predicted Price")

plt.ylabel("Residuals")

plt.title("Residual Plot")

plt.savefig("outputs/residual_plot.png",
            dpi=300,
            bbox_inches="tight")

plt.show()

#saving the work
joblib.dump(model, "model/house_price_model.pkl")
print("Model Saved Successfully!")

