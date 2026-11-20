import pandas as pd
import numpy as np
from linear_models import train_linear_regression, RegressionInput
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("Student_Performance.csv")
y = data["Performance Index"]
X=data.drop("Performance Index",axis=1)
X["Extracurricular Activities"] = X["Extracurricular Activities"].map({"Yes": 1, "No": 0})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler=StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

input_data = RegressionInput(
    train_features=X_train,
    train_target=y_train,
    test_features=X_test,
    test_target=y_test
)
result = train_linear_regression(input_data)
test_mse=np.mean((result.predictions-y_test.to_numpy())**2)
print("Test MSE:", test_mse)
rmse=np.sqrt(test_mse)
print("Test RMSE:", rmse)
print("First loss: ",result.loss_history[0])
print("Last loss: ",result.loss_history[-1])
