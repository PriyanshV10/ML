import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

fruits = pd.read_csv("fruits.csv")
X = fruits[['weight', 'color']]
y = fruits['fruit']

[X_train, X_test, y_train, y_test] = train_test_split(X, y, test_size=0.4, random_state=42)

X_train_encoded = pd.get_dummies(X_train, columns=['color'])
X_test_encoded = pd.get_dummies(X_test, columns=['color'])

train_cols = X_train_encoded.columns
X_test_encoded = X_test_encoded.reindex(columns=train_cols, fill_value=0)

rc = RandomForestClassifier(n_estimators = 50, criterion = "gini", random_state = 100)
rc.fit(X_train_encoded, y_train)

prediction_input = pd.DataFrame([[100, "red"]], columns=['weight', 'color'])
prediction_input_encoded = pd.get_dummies(prediction_input, columns=['color'])

prediction_input_encoded = prediction_input_encoded.reindex(columns=train_cols, fill_value=0)

predicted_fruit = rc.predict(prediction_input_encoded)
print(f"Predicted fruit: {predicted_fruit[0]}")

from sklearn.metrics import accuracy_score
accuracy = rc.score(X_test_encoded, y_test)

print(f"Model accuracy on the test set: {accuracy:.2f}")

breast_cancer_data = load_breast_cancer()
X = pd.DataFrame(breast_cancer_data.data, columns=breast_cancer_data.feature_names)
y = pd.Series(breast_cancer_data.target, name='target')

display(X.head())
display(y.head())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators = 100, random_state = 42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Model accuracy on the test set: {accuracy:.2f}")