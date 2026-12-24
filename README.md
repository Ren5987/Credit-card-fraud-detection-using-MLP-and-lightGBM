# Credit Card Fraud Detection using LightGBM and MLP

A machine learning project that classifies each credit card transaction as fraudulent or not, using transaction data.

**Live demo:** https://credit-card-fraud-detection-using-m-kohl.vercel.app/

## About

In credit card data, only a very small share of transactions are fraud. This makes the problem hard: a model can look accurate just by calling everything "not fraud". This project handles that imbalance and compares two models, LightGBM and a Multilayer Perceptron (MLP) neural network, to see which detects fraud better.

## How it works

1. Load the transaction data and explore it (class distribution, transaction amounts, correlation matrix).
2. Preprocess the data and engineer features.
3. Apply SMOTE to the training data to balance the fraud and non-fraud examples.
4. Train two models: LightGBM and an MLP.
5. Evaluate both with a confusion matrix, a precision-recall curve, accuracy and F1 score.
6. Predict whether a new transaction is fraud or not, through the web interface.


## Tech stack

- Python
- LightGBM
- PyTorch (MLP)
- Scikit-learn
- Pandas, NumPy
- SMOTE (for imbalanced data)

## Getting started

```bash
git clone https://github.com/Ren5987/Credit-card-fraud-detection-using-MLP-and-lightGBM.git
cd Credit-card-fraud-detection-using-MLP-and-lightGBM
pip install pandas numpy scikit-learn lightgbm torch imbalanced-learn   # TODO: or use requirements.txt, if you have one
python TODO_your_file_name.py                                           # TODO: the file that trains or runs the models
```

## Web interface

The demo lets a user enter transaction details and shows whether the model predicts fraud or not.

## Project report

The full report covers the problem, design diagrams, model details and test results.

[Read the full project report (PDF)](Report.pdf)


## Author

Rajesh Basnet, Computer Engineering student at Kantipur Engineering College, Nepal.
Portfolio: https://rajesh-basnet.com.np
