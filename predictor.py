# library imports
import pandas as pd 
from sklearn.linear_model import LinearRegression

# data set reading
mydata = pd.read_csv("Product_Sales_Prediction.csv")
x = mydata[["advertising_budget", "price", "discount"]]
y = mydata[["sales"]]

# model creation and training
model = LinearRegression()
model.fit(x,y)

cf = model.coef_
print("Coefficient = ", cf)
intercept = model.intercept_
print("Intercept = ", intercept)

# predicting new value with user input
advertising_budget = int(input("Enter the advertising budget:"))
price = int(input("Enter the price:"))
discount = int(input("Enter discount:"))

new_sales = model.predict([[advertising_budget, price, discount]])
print("Predicted sales = ", new_sales)