import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from pickle import dump

data = pd.read_csv("cs3_jan26.csv")

feature = data[["exp"]]
target = data["sal"]

pf = PolynomialFeatures(degree=3)
pfeature = pf.fit_transform(feature)

x_train, x_test, y_train, y_test = train_test_split(pfeature, target)

model = LinearRegression()
model.fit(x_train, y_train)

f = open("cs3_model.pkl","wb")
dump((model, pf), f)
f.close()

print("model saved")