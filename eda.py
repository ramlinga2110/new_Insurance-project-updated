# Importing necessary libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics
from sklearn.metrics import r2_score

# Loading the dataset
hc = pd.read_csv("insurance.csv")
print(hc)

# Basic Data Inspection
print(hc.info())
print(hc.isna().sum())
print(hc.duplicated().value_counts())
print(hc[hc.duplicated()])

# Removing duplicate rows
hc.drop_duplicates(keep='first', inplace=True)

# Outlier handling for 'bmi' column
medianVal = hc['bmi'].median()

def replace_outliers_with_median(val):
    q1 = hc['bmi'].quantile(0.25)
    q3 = hc['bmi'].quantile(0.75)
    IQR = q3 - q1
    lower_bound = q1 - 1.5 * IQR
    upper_bound = q3 + 1.5 * IQR
    if val < lower_bound or val > upper_bound:
        return medianVal
    else:
        return val

# Apply the function to 'bmi' column
hc['bmi'] = hc['bmi'].apply(replace_outliers_with_median)

# Bar plots for categorical columns
plt.figure(figsize=(10, 6))
bar_plot=hc['sex'].value_counts().plot(kind='bar', color=['blue', 'orange'], title='Gender')
for bar in bar_plot.patches:
 plt.text(bar.get_x() + bar.get_width() / 2,  # Centered on the bar
             bar.get_height() + 10,             # Slightly above the bar
             f'{int(bar.get_height())}',        # The bar value as text
             ha='center', va='bottom', fontsize=12, color='black')
plt.xlabel('Sex')
plt.ylabel('Count')
plt.show()

plt.figure(figsize=(10, 6))
bar_plot=hc['children'].value_counts().plot(kind='bar', color='green', title='Number of Children')
for bar in bar_plot.patches:
    plt.text(bar.get_x() + bar.get_width() / 2,  # Centered horizontally
             bar.get_height() + 5,              # Slightly above the bar
             f'{int(bar.get_height())}',        # The count value
             ha='center', va='bottom', fontsize=12, color='black') 
plt.xlabel('Number of Children')
plt.ylabel('Count')
plt.show()

plt.figure(figsize=(10, 6))
hc['region'].value_counts().plot(kind='bar', color=['purple', 'cyan', 'magenta', 'yellow'], title='Region')
plt.xlabel('Region')
plt.ylabel('Count')
plt.show()

plt.figure(figsize=(10, 6))
bar_plot=hc['smoker'].value_counts().plot(kind='bar', color=['blue', 'red'], title='Distribution of Smokers')
for bar in bar_plot.patches:
    plt.text(bar.get_x() + bar.get_width() / 2,  # Centered horizontally
             bar.get_height() + 5,              # Slightly above the bar
             f'{int(bar.get_height())}',        # The count value
             ha='center', va='bottom', fontsize=12, color='black')

plt.xlabel('Smoker')
plt.ylabel('Count')
plt.show()

# Scatter plots for 'age' and 'bmi' vs 'charges'
sns.scatterplot(x='age', y='charges', data=hc, hue='smoker')
plt.title("Age vs Charges (Hue: Smoker)")  
plt.show()

sns.scatterplot(x='bmi', y='charges', data=hc, hue='smoker')
plt.title("BMI vs Charges (Hue: Smoker)") 
plt.show()

# Boxplots for categorical vs 'charges'
sns.boxplot(x='sex', y='charges', data=hc)
sns.boxplot(x='children', y='charges', data=hc)
sns.boxplot(x='smoker', y='charges', data=hc)

# Prepare the data for training
X = hc.drop(columns='charges')
y = hc[['charges']]

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.75, random_state=0)

# Split features into numerical and categorical
X_train_ordinal = X_train[['children']]
X_train_nominal = X_train[['sex', 'smoker', 'region']]
X_train_num = X_train[['age', 'bmi']]

# Normalize the numerical columns using MinMaxScaler
normalization = MinMaxScaler()
X_train_num_normalized = pd.DataFrame(normalization.fit_transform(X_train_num), 
                                      columns=normalization.get_feature_names_out(),
                                      index=X_train_num.index)

# Standardize the numerical columns using StandardScaler
standardization = StandardScaler()
X_train_num_standardized = pd.DataFrame(standardization.fit_transform(X_train_num),
                                        columns=standardization.get_feature_names_out(),
                                        index=X_train_num.index)

# One-hot encode the nominal features
one_hot_encoder = OneHotEncoder(drop='first', sparse_output=False)
X_train_cat_nominal = pd.DataFrame(one_hot_encoder.fit_transform(X_train_nominal),
                                   columns=one_hot_encoder.get_feature_names_out(),
                                   index=X_train_nominal.index)

# Combine the transformed numerical and categorical features
X_train_cat_transformed = pd.concat([X_train_cat_nominal, X_train_ordinal], axis=1)
X_train_transformed = pd.concat([X_train_num_standardized, X_train_cat_transformed], axis=1)

# Transform the test data similarly
X_test_ordinal = X_test[['children']]
X_test_nominal = X_test[['sex', 'smoker', 'region']]
X_test_num = X_test[['age', 'bmi']]

X_test_num_transformed = pd.DataFrame(standardization.transform(X_test_num),
                                      columns=standardization.get_feature_names_out(),
                                      index=X_test_num.index)

X_test_nominal_trans = pd.DataFrame(one_hot_encoder.transform(X_test_nominal),
                                    columns=one_hot_encoder.get_feature_names_out(),
                                    index=X_test_nominal.index)

X_test_cat_transformed = pd.concat([X_test_nominal_trans, X_test_ordinal], axis=1)
X_test_transformed = pd.concat([X_test_num_transformed, X_test_cat_transformed], axis=1)

# Train the Linear Regression model
linear_regression = LinearRegression()
linear_regression.fit(X_train_transformed, y_train)

# Make predictions on the test set
y_test_predict_lr = linear_regression.predict(X_test_transformed)

# Evaluate the Linear Regression model
print("Linear Regression Model's Error:", metrics.mean_absolute_error(y_test, y_test_predict_lr))
r2_lr = r2_score(y_test, y_test_predict_lr)
print("Linear Regression Model's R²:", r2_lr)
# Prepare the output DataFrame
output_hc = pd.DataFrame({'Actual': y_test['charges']})
output_hc['Linear_Reg_Pred'] = y_test_predict_lr

# Plot the comparison of actual vs predicted values
fig, ax = plt.subplots(figsize=(8, 3))
sns.histplot(output_hc['Actual'], color='blue', alpha=0.5, label="Actual")
sns.histplot(output_hc['Linear_Reg_Pred'], color='red', alpha=0.5, label="Prediction")
plt.title('Linear regression')
plt.legend()
plt.show()

# Train the Random Forest Regressor model
random_forest = RandomForestRegressor()
random_forest.fit(X_train_transformed, y_train)

# Make predictions on the test set
y_test_predict_rf = random_forest.predict(X_test_transformed)

# Evaluate the Random Forest model
print("Random Forest Model's Error:", metrics.mean_absolute_error(y_test, y_test_predict_rf))
r2_rf = r2_score(y_test, y_test_predict_rf)
print("Random Forest Model's R²:", r2_rf)


# Add Random Forest predictions to the output DataFrame
output_hc['Ran_forest_Reg_Pred'] = y_test_predict_rf

# Plot the comparison of actual vs predicted values
fig, ax = plt.subplots(figsize=(8, 3))
sns.histplot(output_hc['Actual'], color='blue', alpha=0.5, label="Actual")
sns.histplot(output_hc['Ran_forest_Reg_Pred'], color='red', alpha=0.5, label="Prediction")
plt.title('Random forest')
plt.legend()
plt.show()
# Melt the DataFrame for visualization
hc_melted = pd.melt(output_hc, var_name='Model', value_name='Prediction')

# Plot the boxplot comparison of actual vs predicted values
fig, ax = plt.subplots(figsize=(8, 3))
sns.boxplot(x='Prediction', y='Model', data=hc_melted)
plt.title('Comparison of Actual vs Predicted values')
plt.show()
