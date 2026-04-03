# Metrics used:
#   Accuracy  — percentage of correct predictions
#   Precision — of all predicted positives, how many
#               were actually positive?
#   Recall    — of all actual positives, how many did
#               we correctly identify?
#   Confusion Matrix — table showing TP, FP, TN, FN

import numpy as np


def accuracy(y_true, y_pred):
    """
    Accuracy = correct predictions / total predictions
    """
    return np.sum(y_true == y_pred) / len(y_true)


def confusion_matrix_values(y_true, y_pred):
    """
    Returns TP, FP, TN, FN counts.

    TP (True Positive)  : predicted 1, actually 1
    FP (False Positive) : predicted 1, actually 0
    TN (True Negative)  : predicted 0, actually 0
    FN (False Negative) : predicted 0, actually 1
    """
    TP = np.sum((y_pred == 1) & (y_true == 1))
    FP = np.sum((y_pred == 1) & (y_true == 0))
    TN = np.sum((y_pred == 0) & (y_true == 0))
    FN = np.sum((y_pred == 0) & (y_true == 1))
    return TP, FP, TN, FN


def precision(y_true, y_pred):
    TP, FP, TN, FN = confusion_matrix_values(y_true, y_pred)
    return TP / (TP + FP) if (TP + FP) > 0 else 0


def recall(y_true, y_pred):
    TP, FP, TN, FN = confusion_matrix_values(y_true, y_pred)
    return TP / (TP + FN) if (TP + FN) > 0 else 0


def print_report(name, y_true, y_pred, training_time):
    """
    Prints a clean evaluation summary for a model.
    """
    acc = accuracy(y_true, y_pred)
    prec = precision(y_true, y_pred)
    rec = recall(y_true, y_pred)
    TP, FP, TN, FN = confusion_matrix_values(y_true, y_pred)

    print(f"{name} ")
    print(f"Accuracy: {acc * 100:.2f}%")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"Training time: {training_time:.4f} seconds")
    print(f"Confusion Matrix:")
    print(f"TP:{TP} FP:{FP}")
    print(f"FN:{FN} TN:{TN}")
    print()