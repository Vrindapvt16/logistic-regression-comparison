# Logistic Regression: From Scratch vs Scikit-learn
A Python project comparing a hand-built logistic regression model (NumPy only) against scikit-learn's implementation on the Breast Cancer Wisconsin dataset.

## What It Does
- Implements logistic regression from scratch using gradient descent and binary cross-entropy loss — no ML libraries
- Trains the same dataset using scikit-learn's implementation
- Compares both models on accuracy, precision, recall, and training time
- Visualises the training loss curve and accuracy comparison

## Results
| Model | Accuracy | Training Time |
|---|---|---|
| From Scratch | ~95% | ~Xs |
| Scikit-learn | ~97% | ~Xs |

*(fill in your actual results after running)*

## Concepts Demonstrated
- Sigmoid function and binary cross-entropy loss
- Gradient descent weight updates
- Feature standardisation and train/test splitting
- Model evaluation: accuracy, precision, recall, confusion matrix

## How to Run
```bash
pip install -r requirements.txt
python main.py
```

## Project Structure

├── main.py
├── logistic_regression.py   ← from-scratch implementation
├── data_loader.py
├── metrics.py
├── plots.py
└── requirements.txt
```
```
