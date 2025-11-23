import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import linear_model

df = pd.read_csv("download.csv")
df.head()

plt.scatter(df["year"], df["per capita income (US$)"], color = 'red', marker = '+')
plt.show()

reg = linear_model.LinearRegression()
reg.fit(df[['year']], df['per capita income (US$)'])

vals = reg.predict([[2018], [2021], [2026], [2030], [2050], [1970]])
print(vals)

plt.scatter(df['year'], df['per capita income (US$)'])
plt.plot([1970, 2050], reg.predict([[1970], [2050]]))
plt.show()

bdf = pd.read_csv("homeprices2.csv")
bdf

import math
median = bdf.bedrooms.median()
bdf['bedrooms'] = bdf.bedrooms.fillna(math.floor(median))
bdf

reg = linear_model.LinearRegression()
reg.fit(bdf[['area', 'bedrooms', 'age']], bdf['price'])

print(reg.predict([[3000, 3, 40], [2500, 4, 5], [100000, 100, 2000]]))