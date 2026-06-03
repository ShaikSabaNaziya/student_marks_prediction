import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
x = [8, 5, 1, 3, 9, 2, 4, 6, 7]
y = [70, 60, 25, 35, 87, 19, 43, 57, 90]

# Convert to numpy arrays
X = np.array(x).reshape(-1, 1)
Y = np.array(y)

# Split the dataset into training and testing sets
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Create and fit the linear regression model
model = LinearRegression()
model.fit(X_train, Y_train)

# Make predictions
Y_pred = model.predict(X_test)


# Predict marks for 10 hours of study
Y_acc = model.predict([[10]])
print(f"Predicted Marks for 10 Hours of Study: {Y_acc}")


# Evaluate the model
mse = mean_squared_error(Y_test, Y_pred)
r2 = r2_score(Y_test, Y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R^2 Score: {r2}")

# Plot the results
plt.scatter(X, Y, color='blue', label='Actual Marks')
plt.plot(X, model.predict(X), color='red', label='Predicted Marks')
plt.xlabel('Hours Studied')
plt.ylabel('Marks Obtained')
plt.title('Hours Studied vs Marks Obtained')
plt.legend()
plt.show()

