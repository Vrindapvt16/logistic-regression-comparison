
# Compares a from-scratch NumPy implementation against
# scikit-learn's LogisticRegression on the Breast Cancer
# dataset, evaluating accuracy, precision, recall, and
# training time.


import time
import numpy as np
from sklearn.linear_model import LogisticRegression

from data_loader import load_data
from logistic_regression import LogisticRegressionScratch
from metrics import accuracy, print_report
from plots import plot_loss_curve, plot_accuracy_comparison


def main():

    #  Load Data 
    X_train, X_test, y_train, y_test = load_data()

    # Train From-Scratch Model 
    scratch_model = LogisticRegressionScratch(
        learning_rate=0.01,
        n_iterations=1000
    )

    start = time.time()
    scratch_model.fit(X_train, y_train)
    scratch_time = time.time() - start

    scratch_preds = scratch_model.predict(X_test)
    scratch_acc = accuracy(y_test, scratch_preds)

    # Train Scikit-learn Model 
    print("Training scikit-learn Logistic Regression")
    sklearn_model = LogisticRegression(max_iter=1000, random_state=42)

    start = time.time()
    sklearn_model.fit(X_train, y_train)
    sklearn_time = time.time() - start

    sklearn_preds = sklearn_model.predict(X_test)
    sklearn_acc = accuracy(y_test, sklearn_preds)

    print("Training complete!\n")

    #Print Results
    print("RESULTS")
    print_report("From-Scratch Model", y_test, scratch_preds, scratch_time)
    print_report("Scikit-learn Model", y_test, sklearn_preds, sklearn_time)

    #  Summary
    print(" Summary")
    print(f"Accuracy difference: {abs(scratch_acc - sklearn_acc) * 100:.2f}%")
    print(f"Time difference: {abs(scratch_time - sklearn_time):.4f} seconds")
    print()

    #Visualisations 
    plot_loss_curve(scratch_model.loss_history)
    plot_accuracy_comparison(scratch_acc, sklearn_acc)


if __name__ == "__main__":
    main()