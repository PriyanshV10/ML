import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import linear_model

df = pd.read_csv("homeprices.csv")
df

plt.scatter(df["Area"], df["Price"], color = 'red', marker = '+')
plt.show()

reg = linear_model.LinearRegression()
reg.fit(df[['Area']], df.Price)
x = reg.predict([[3301]])
y = reg.predict([[3300]])
print(y, reg.coef_ * 3300 + reg.intercept_)
print(reg.coef_, x - y)
print(reg.intercept_, reg.predict([[0]]))

plt.scatter(df.Area, df.Price)
plt.plot([0, 5000], reg.predict([[0], [5000]]))
plt.show()

