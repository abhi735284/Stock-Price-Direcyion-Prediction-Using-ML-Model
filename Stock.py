import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from imblearn.over_sampling import SMOTE

from openpyxl import load_workbook
from openpyxl.styles import Font



# 1 Load Data


train = pd.read_excel(r"C:\Users\ASUS\Downloads\MediaBuddy Files\Train.xlsx")
test = pd.read_excel(r"C:\Users\ASUS\Downloads\MediaBuddy Files\Test.xlsx")

print("Train Shape:", train.shape)
print("Test Shape:", test.shape)


# 2 Date Formatting


train["Date"] = pd.to_datetime(train["Date"])
test["Date"] = pd.to_datetime(test["Date"])

train["Date"] = train["Date"].dt.strftime("%m/%d/%Y")
test["Date"] = test["Date"].dt.strftime("%m/%d/%Y")

train["Date"] = pd.to_datetime(train["Date"])
test["Date"] = pd.to_datetime(test["Date"])



# 3 Price Formatting


price_cols = ["Open","High","Low","Close"]

for col in price_cols:

    train[col] = train[col].round(2)
    test[col] = test[col].round(2)



# 4 Verify Target Distribution


print("\nOriginal Target Distribution")
print(train["Target"].value_counts())



# 5 Feature Engineering


def create_features(df):

    df["Price_Range"] = df["High"] - df["Low"]

    df["Daily_Return"] = df["Close"].pct_change()

    df["MA5"] = df["Close"].rolling(5).mean()
    df["MA10"] = df["Close"].rolling(10).mean()

    df["Volatility"] = df["Close"].rolling(5).std()

    df["Momentum"] = df["Close"] - df["Close"].shift(5)

    # Lag features
    for i in range(1,8):
        df[f"Lag_{i}"] = df["Close"].shift(i)

    # RSI
    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss

    df["RSI"] = 100 - (100/(1+rs))

    # MACD
    exp1 = df["Close"].ewm(span=12).mean()
    exp2 = df["Close"].ewm(span=26).mean()

    df["MACD"] = exp1 - exp2

    return df


train = create_features(train)
test = create_features(test)



# 6 Remove Missing Values


train = train.dropna()
test = test.dropna()

print("\nTarget Distribution After Feature Engineering")
print(train["Target"].value_counts())



# 7 Feature Selection


features = train.drop(columns=["Date","Target"]).columns

X = train[features]
y = train["Target"]



# 8 Train Test Split


X_train, X_val, y_train, y_val = train_test_split(
    X,y,test_size=0.2,shuffle=True,random_state=42
)



# 9 Scaling


scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)



# 10 Handle Class Imbalance


smote = SMOTE(random_state=42)

X_train, y_train = smote.fit_resample(X_train,y_train)

print("\nAfter SMOTE Balancing")
print(pd.Series(y_train).value_counts())



# 11 Models


models = {

"Logistic Regression":
LogisticRegression(max_iter=2000),

"Random Forest":
RandomForestClassifier(
n_estimators=500,
max_depth=8,
random_state=42
),

"Gradient Boosting":
GradientBoostingClassifier()

}


best_model = None
best_accuracy = 0

results = {}


print("\nModel Performance\n")

for name,model in models.items():

    model.fit(X_train,y_train)

    pred = model.predict(X_val)

    acc = accuracy_score(y_val,pred)

    results[name] = acc

    print(name,"Accuracy:",round(acc,4))

    print("Confusion Matrix\n",confusion_matrix(y_val,pred),"\n")

    if acc > best_accuracy:

        best_accuracy = acc
        best_model = model


print("Best Model Accuracy:",best_accuracy)



# 12 Graph of Model Accuracy


plt.figure()

plt.bar(results.keys(),results.values())

plt.title("Model Accuracy Comparison")

plt.ylabel("Accuracy")

plt.xticks(rotation=20)

plt.show()


# 13 Predict Test Data


X_test = test[features]

X_test = scaler.transform(X_test)

predictions = best_model.predict(X_test)



# 14 Create Submission


submission = pd.DataFrame({

"Id": range(1,len(predictions)+1),
"Target": predictions

})


submission.to_excel("Submission.xlsx",index=False)



# 15 Bold Header


wb = load_workbook("Submission.xlsx")

ws = wb.active

for cell in ws[1]:
    cell.font = Font(bold=True)

wb.save("Submission.xlsx")

print("\nSubmission File Created")



# 16 Prediction Analysis


submission_read = pd.read_excel("Submission.xlsx")

counts = submission_read["Target"].value_counts()

print("\nPrediction Distribution")
print(counts)


total = len(submission_read)

up_rate = (submission_read["Target"]==1).sum()/total*100
down_rate = (submission_read["Target"]==0).sum()/total*100


print("\nPrediction Rate")

print("UP:",round(up_rate,2),"%")
print("DOWN:",round(down_rate,2),"%")



# 17 Conclusion


print(f"""

Conclusion

The improved machine learning model predicts that
approximately {up_rate:.2f}% of upcoming trading
days may experience a stock price increase.

About {down_rate:.2f}% of days are predicted to
remain stable or decrease.

The model incorporates multiple technical indicators
including moving averages, RSI, MACD, volatility,
momentum, and lagged price features.

""")