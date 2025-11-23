import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix

#https://www.kaggle.com/datasets/dileep070/heart-disease-prediction-using-logistic-regression/data
df=pd.read_csv("framingham.csv")

print(df.isnull().sum())

imputer=SimpleImputer(strategy="median")
df = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

X=df.drop(columns="TenYearCHD" ,axis=1)
y=df['TenYearCHD']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

log=LogisticRegression(max_iter=10000)
log.fit(X_train,y_train)

y_pred=log.predict(X_test)

comp=pd.DataFrame({
    "true":y_test.values,
    "predicted":y_pred
})

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))