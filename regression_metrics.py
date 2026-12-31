# Regression Metrics Example

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

# Actual values
actual = np.array([10, 20, 30, 40, 50])

# Predicted values
predicted = np.array([12, 18, 33, 37, 50])

# Calculate regression metrics
mae = mean_absolute_error(actual, predicted)
mse = mean_squared_error(actual, predicted)
rmse = np.sqrt(mse)

print("REGRESSION METRICS")
print("-------------------------")

print("Actual Values:", actual)
print("Predicted Values:", predicted)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", round(rmse, 4))