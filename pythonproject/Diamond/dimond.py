import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures


df = pd.read_csv('diamonds.csv')

df = df.drop(df.columns[0], axis=1)

#eda
df.info()

print(df.describe())

print(df.isnull().sum())

print(df.duplicated().sum())

# heatmap of all features (co relation)
plt.figure(figsize=(8,6))
sns.heatmap(df.select_dtypes(include=np.number).corr(), annot=True, cmap="coolwarm")  
plt.title('Correlation Heatmap')
plt.show()


# cut vs price (box plot)
plt.figure(figsize=(8,6))
sns.boxplot(x='cut', y='price', data=df)
plt.title('Cut vs Price')
plt.show()

# Distribution of price(histogram)
plt.figure(figsize=(8,6))
sns.histplot(df['price'], kde=True)
plt.title('Distribution of Price')
plt.show()

# unique values
for col in df.columns:
    print(f"{col}: {df[col].nunique()} unique values")


df['price/wt'] = df['price'] / df['carat']
print("\nAverage price/wt by Cut:\n", df.groupby('cut')['price/wt'].mean().sort_values())
print("\nAverage price/wt by Color:\n", df.groupby('color')['price/wt'].mean().sort_values())
print("\nAverage price/wt by Clarity:\n", df.groupby('clarity')['price/wt'].mean().sort_values())


df = df.drop(['price/wt', 'table'], axis=1)


categorical_features = ['cut', 'color', 'clarity']
numerical_features = ['carat', 'depth', 'x', 'y', 'z']


preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(drop='first'), categorical_features)
    ])


X = df.drop('price', axis=1)
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# --- Linear Regression 
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# Train the model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)


print("\n--- Linear Regression Metrics ---")
print(f"R2 Score: {r2_score(y_test, y_pred):.4f}")
print(f"MAE: {mean_absolute_error(y_test, y_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")

# --- Polynomial Regression
poly_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('poly_features', PolynomialFeatures(degree=2)),
    ('regressor', LinearRegression())
])

poly_pipeline.fit(X_train, y_train)
y_poly_pred = poly_pipeline.predict(X_test)

print("\n--- Polynomial Regression Metrics (Degree 2) ---")
print(f"R2 Score: {r2_score(y_test, y_poly_pred):.4f}")
print(f"MAE: {mean_absolute_error(y_test, y_poly_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_poly_pred)):.4f}")

# Actual price
plt.figure(figsize=(8,6))
sns.boxplot(x=y_test, color='lightgreen')
plt.title('Box Plot of Actual Prices')
plt.xlabel('Price')
plt.show()

# predicted price
plt.figure(figsize=(8,6))
sns.boxplot(x=y_pred, color='salmon')
plt.title('Box Plot of Predicted Prices')
plt.xlabel('Predicted Price')
plt.show()


