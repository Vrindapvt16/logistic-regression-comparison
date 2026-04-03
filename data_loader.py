import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data():
    """
    Loads, splits, and standardises the Breast Cancer dataset.

    Returns:
        X_train, X_test : Feature matrices (numpy arrays)
        y_train, y_test : Label vectors (numpy arrays)
    """
    data = load_breast_cancer()
    X = data.data      
    y = data.target   

    print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Class distribution: {np.sum(y == 0)} malignant, {np.sum(y == 1)} benign\n")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}\n")

    return X_train, X_test, y_train, y_test