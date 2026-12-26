import numpy as np
import matplotlib.pyplot as plt

def get_prfa(dev_y: list, preds: list, verbose=False) -> tuple:
    """
    Calculate precision, recall, f1, and accuracy for a given set of predictions and labels.
    Args:
        dev_y: list of labels
        preds: list of predictions
        verbose: whether to print the metrics
    Returns:
        tuple of precision, recall, f1, and accuracy
    """
    tp = 0
    fp = 0
    tn = 0
    fn = 0
    for true, pred in zip(dev_y, preds):
        if true == pred:
            if pred == 1:
                tp += 1
            else:
                tn += 1
        else:
            if pred == 1:
                fp += 1
            else:
                fn += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    acc = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) > 0 else 0 
    if verbose:
        print("Precision:", precision)
        print("Recall:", recall)
        print("f1:", f1)
        print("Accuracy:", acc)
    return (precision, recall, f1, acc)

# Chat-GPT helped create the following bar chart
def create_bar_chart(prfa):
    labels = ['Multinomial BoW', 'Binary BoW', 'TF-IDF', 'CBOW', 'Skip-gram']
    metric_names = ['Precision', 'Recall', 'F1-Score', 'Accuracy']
    
    # Create a bar chart
    x = np.arange(len(labels))  # the label locations
    width = 0.2  # the width of the bars

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot each set of metrics
    for i, metric_name in enumerate(metric_names):
        metric_values = [metric[i] for metric in prfa]
        ax.bar(x + i*width, metric_values, width, label=metric_name)

    # Add some text for labels, title and custom x-axis tick labels, etc.
    ax.set_xlabel('Feature Sets')
    ax.set_ylabel('Scores')
    ax.set_title('Comparison of Metrics for Different Feature Sets')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(labels)
    ax.legend()

    fig.tight_layout()
    
    return plt.show()