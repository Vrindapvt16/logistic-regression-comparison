
# All matplotlib visualisations for the comparison.
#
# Plots generated:
#   1. Loss curve   — shows how the from-scratch model
#                     learns over iterations
#   2. Accuracy bar — side by side comparison of both
#                     models on test data

import matplotlib.pyplot as plt
import numpy as np


def plot_loss_curve(loss_history):
    """
    Plots the training loss over iterations for the
    from-scratch model. A decreasing curve means the
    model is learning correctly.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(loss_history, color='steelblue', linewidth=2)
    plt.title('Training Loss Curve — From-Scratch Model',
              fontsize=14, fontweight='bold')
    plt.xlabel('Iteration')
    plt.ylabel('Binary Cross-Entropy Loss')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('loss_curve.png', dpi=150)
    plt.show()
    print("Loss curve saved as loss_curve.png\n")


def plot_accuracy_comparison(scratch_acc, sklearn_acc):
    """
    Bar chart comparing accuracy of both models.
    """
    models = ['From Scratch\n(NumPy only)', 'Scikit-learn\nImplementation']
    accuracies = [scratch_acc * 100, sklearn_acc * 100]
    colors = ['steelblue', 'coral']

    plt.figure(figsize=(7, 5))
    bars = plt.bar(models, accuracies, color=colors,
                   width=0.4, edgecolor='black', linewidth=0.8)

    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.3,
                 f'{acc:.2f}%',
                 ha='center', va='bottom',
                 fontsize=12, fontweight='bold')

    plt.title('Accuracy Comparison: Scratch vs Scikit-learn',
              fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy (%)')
    plt.ylim(90, 100)   
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('accuracy_comparison.png', dpi=150)
    plt.show()
    print("Accuracy comparison saved as accuracy_comparison.png\n")