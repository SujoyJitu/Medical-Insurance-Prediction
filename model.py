import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

data = {
    'age': [19, 18, 28, 33, 32, 31, 46, 37, 37, 60],
    'bmi': [27.9, 33.7, 33.0, 22.7, 28.8, 25.7, 33.4, 27.7, 29.8, 25.8],
    'smoker': [1, 0, 0, 0, 0, 0, 0, 0, 0, 0], # 1 = Yes, 0 = No
    'charges': [16884, 1725, 4449, 21984, 3866, 3756, 8240, 7281, 6406, 28923]
}

df = pd.DataFrame(data)


X = df[['age', 'bmi', 'smoker']]
y = df['charges']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# মডেল তৈরি ও ট্রেনিং
model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)


joblib.dump(model, 'insurance_model.pkl')
print("Model saved successfully!")