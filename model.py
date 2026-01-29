# model.py
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# Load data
hc = pd.read_csv("insurance.csv")
hc.drop_duplicates(inplace=True)
hc["ID"] = hc.index

X = hc.drop(columns="charges")
y = hc["charges"]

# Encode categorical features
ohe = OneHotEncoder(drop="first", sparse_output=False)
X_cat = ohe.fit_transform(X[["sex", "smoker", "region"]])

# Scale numerical features
scaler = StandardScaler()
X_num = scaler.fit_transform(X[["age", "bmi"]])

# Combine features
X_final = pd.concat(
    [
        pd.DataFrame(X_cat, columns=ohe.get_feature_names_out()),
        pd.DataFrame(X_num, columns=scaler.get_feature_names_out()),
        X[["children"]].reset_index(drop=True),
    ],
    axis=1,
)

# Train models
lr = LinearRegression().fit(X_final, y)
rf = RandomForestRegressor().fit(X_final, y)
