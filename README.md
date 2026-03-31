# Stock-Price-Direcyion-Prediction-Using-ML-Model
Stock market prediction model that forecasts whether the next trading day’s closing price will increase or decrease using Python and ML models.
# Stock Price Direction Prediction using Machine Learning

## Project Overview
This project predicts whether a stock price will increase or decrease on the next trading day using historical market data and machine learning models.

The dataset contains daily stock price information including Open, High, Low, and Close values.

The goal is to predict:
- 1 → Stock price goes up the next day
- 0 → Stock price goes down or remains the same

## Dataset

Columns:

Date – Trading date  
Open – Opening price  
High – Highest price  
Low – Lowest price  
Close – Closing price  
Target – Binary indicator for next-day price movement  

Files used:

Train.xlsx – Training dataset with Target column  
Test.xlsx – Test dataset without Target column  

## Feature Engineering

The following features were created to improve model performance:

- Price Range
- Daily Returns
- Moving Averages (MA5, MA10)
- Volatility
- Momentum
- Lag Features
- Relative Strength Index (RSI)
- Moving Average Convergence Divergence (MACD)

## Machine Learning Models Used

1. Logistic Regression
2. Random Forest
3. Gradient Boosting

The best performing model is selected automatically based on validation accuracy.

## Workflow

1. Data Cleaning
2. Feature Engineering
3. Model Training
4. Model Evaluation
5. Test Data Prediction
6. Submission File Generation

## Output

Submission file format:

| Id | Target |
|----|--------|
| 1 | 0 |
| 2 | 1 |
| 3 | 0 |

## Technologies Used

Python  
Pandas  
NumPy  
Scikit-learn  
Matplotlib  
OpenPyXL  

## How to Run

Clone the repository:
