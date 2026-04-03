import numpy as np


class LogisticRegressionScratch:
    """
    Logistic Regression classifier built from scratch.

    Parameters:
        learning_rate : float — how big each gradient descent step is
        n_iterations  : int   — how many times we update the weights
    """

    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.loss_history = []    


    def _sigmoid(self, z):
        """
        Applies the sigmoid function element-wise.
        Maps any real number to a value between 0 and 1.

        sigmoid(z) = 1 / (1 + e^(-z))

        We clip z to avoid overflow in np.exp for very
        large or very small values.
        """
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))


    def _compute_loss(self, y, y_predicted):
        """
        Computes Binary Cross-Entropy Loss.

        This measures how far our predicted probabilities
        are from the true labels.

        Loss = -1/n * Σ [y*log(ŷ) + (1-y)*log(1-ŷ)]

        A perfect model would have loss = 0.
        We add a tiny epsilon to avoid log(0).
        """
        n = len(y)
        epsilon = 1e-9
        loss = -1/n * np.sum(
            y * np.log(y_predicted + epsilon) +
            (1 - y) * np.log(1 - y_predicted + epsilon)
        )
        return loss


    def fit(self, X, y):
        """
        Trains the model using Gradient Descent.

        For each iteration:
          1. Forward pass — compute predictions
          2. Compute loss
          3. Compute gradients
          4. Update weights and bias
        """
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        print("Training from-scratch Logistic Regression")
        print(f"Learning rate: {self.learning_rate}")
        print(f"Iterations: {self.n_iterations}\n")

        for i in range(self.n_iterations):
            #compute linear combination
            z = np.dot(X, self.weights) + self.bias
            
            y_predicted = self._sigmoid(z)
            #compute loss
            loss = self._compute_loss(y, y_predicted)
            self.loss_history.append(loss)
            #compute gradients
            n = len(y)
            dw = (1/n) * np.dot(X.T, (y_predicted - y))
            db = (1/n) * np.sum(y_predicted - y)
            #update weights 
            self.weights -= self.learning_rate * dw
            self.bias    -= self.learning_rate * db

         
            if i % 100 == 0:
                print(f"  Iteration {i:4d} , Loss: {loss:.4f}")

        print("\nTraining complete!\n")


    def predict_proba(self, X):
        """
        Returns predicted probabilities for each sample.
        """
        z = np.dot(X, self.weights) + self.bias
        return self._sigmoid(z)


    def predict(self, X, threshold=0.5):
        """
        Returns predicted class labels (0 or 1).
        Samples with probability >= threshold → class 1
        """
        return (self.predict_proba(X) >= threshold).astype(int)