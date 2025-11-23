import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler

# this is the california housing dataset https://www.kaggle.com/datasets/camnugent/california-housing-prices
df=pd.read_csv('housing.csv')

df['total_bedrooms']=df['total_bedrooms'].fillna(df['total_bedrooms'].median())

df = pd.get_dummies(df, columns=["ocean_proximity"], drop_first=True)

X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

ridge = Ridge()
ridge.fit(X_train, y_train)

y_pred_ridge=ridge.predict(X_test)
print(y_pred_ridge)

lasso = Lasso()
lasso.fit(X_train, y_train)

y_pred_lasso=lasso.predict(X_test)
print(y_pred_lasso)