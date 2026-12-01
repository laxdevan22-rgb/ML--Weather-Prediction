# Implementation of Random Forest Algorithm for Weather Prediction
## AIM:
To write a program to predict daily temperature , PM2.5 pollution level and Energy based on environmental sensor data using Random Forest Algorithm.

## Problem Statement and Dataset



## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1.Import the required Python libraries.

2.Load the weather station dataset.

3.Convert the time column into datetime format.

4.Extract month, day, and hour features from the time column.

5.Handle missing values in the dataset.

6.Select humidity, pressure, wind speed, month, day, and hour as input features.

7.Select temperature, PM2.5, and energy values as target variables.

8.Split the dataset into training and testing datasets.

9.Create the Random Forest Regression model.

10.Train the model using training data.

11.Predict the output using testing data.

12.Evaluate the model using R² Score, MAE, and RMSE.

13.Perform 5-fold cross-validation to verify model stability.

14.Display the prediction accuracy and final results.

## Program:
```
/*
Program to implement the Random Forest Algorithm to predict daily temperature , PM2.5 pollution level and Energy based on environmental sensor data.
Developed by: V.Lakshita Rai
RegisterNumber:  212225220054
*/
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
df = pd.read_csv('weather-station-eee-block_2024_07_13.csv')
print("First Five Rows of Dataset")
print(df.head())
df['time'] = pd.to_datetime(df['time'])
df['month'] = df['time'].dt.month
df['day'] = df['time'].dt.day
df['hour'] = df['time'].dt.hour
numeric_columns = df.select_dtypes(include=np.number).columns

for col in numeric_columns:
    df[col].fillna(df[col].mean(), inplace=True)
X = df[['hum', 'pressure', 'wind_speed', 'month', 'day', 'hour']]
Y = df[['tem', 'pm2_5', 'tsr']]
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, Y_train)
Y_pred = model.predict(X_test)
r2 = r2_score(Y_test, Y_pred)
mae = mean_absolute_error(Y_test, Y_pred)
rmse = np.sqrt(mean_squared_error(Y_test, Y_pred))
print("\nModel Evaluation Metrics")
print("R2 Score :", r2)
print("MAE :", mae)
print("RMSE :", rmse)
cv_scores = cross_val_score(
    model,
    X,
    Y,
    cv=5,
    scoring='r2'
)
print("\nCross Validation Scores")
print(cv_scores)

print("\nAverage Cross Validation Score")
print(cv_scores.mean())

```

## Output:
<img width="1152" height="927" alt="725369928-0f4eda6a-ffc9-4c6c-949a-1b64f6fced46" src="https://github.com/user-attachments/assets/656e3904-7bc6-4b9f-83f6-25ace87f08c0" />



## Result:
Thus the program to implementation of Random Forest Algorithm for weather prediction is written and verified using python programming.
