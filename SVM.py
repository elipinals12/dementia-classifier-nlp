import numpy as np
from utils import get_prfa
import matplotlib.pyplot as plt


def load_and_center_data(path):
    data = np.load(path + "")
    data_centered = data - np.mean(data, axis=0)
    return data_centered

def svm_derivative(X, y, w):
    return 2*w - X.T.dot(y)

def gradient_descent(X_train, y_train, w, learning_rate, num_iterations):
    for i in range(num_iterations):
        w = w - learning_rate * svm_derivative(X_train, y_train, w)
    return w

    """
    * Run the SVM algorithm on the given data.
    * @param X_train_path the path to the training data
    * @param X_test_path the path to the test data
    * @param y_train_path the path to the training labels
    * @param y_test_path the path to the test labels
    * @return a tuple of precision, recall, f1, and accuracy
    """
def run_SVM(X_train_path, X_test_path, y_train_path, y_test_path):
    X_train = load_and_center_data(X_train_path + "")
    X_test = load_and_center_data(X_test_path + "")
    y_train = np.load(y_train_path + "")
    y_test = np.load(y_test_path + "")
    num_iterations = 2500
    learning_rate = 0.01

    w = np.zeros(X_train.shape[1]).reshape(-1, 1)
    y_train = y_train.reshape(-1, 1)

    w = gradient_descent(X_train, y_train, w, learning_rate, num_iterations)
    w = w/np.linalg.norm(w)

    projections = X_train.dot(w)
    b = np.mean(y_train - projections)/np.linalg.norm(w)

    predictions = X_test.dot(w)
    predictions = np.array([0 if prediction < 0 else 1 for prediction in predictions])

    return get_prfa(y_test, predictions)

"""
TO USE, copy and paste from here to the end of the comment:
y_train_path = "y_train.npy"
y_test_path = "y_test.npy"
metrics_multi_BoW = run_SVM("X_train_Multinomial_BoW.npy", "X_test_Multinomial_BoW.npy", y_train_path, y_test_path)
metrics_binary_BoW = run_SVM("X_train_Binarized_BoW.npy", "X_test_Binarized_BoW.npy", y_train_path, y_test_path)
metrics_tfidf = run_SVM("X_train_TF_IDF.npy", "X_test_TF_IDF.npy", y_train_path, y_test_path)
metrics_cbow = run_SVM("X_train_CBOW.npy", "X_test_CBOW.npy", y_train_path, y_test_path)
metrics_skipgram = run_SVM("X_train_SkipGram.npy", "X_test_SkipGram.npy", y_train_path, y_test_path)

# Copilot helped create the following bar chart
metrics = [metrics_multi_BoW, metrics_binary_BoW, metrics_tfidf, metrics_cbow, metrics_skipgram]
labels = ['Multinomial BoW', 'Binary BoW', 'TF-IDF', 'CBOW', 'Skip-gram']
metric_names = ['Precision', 'Recall', 'F1-Score', 'Accuracy']

# Create a bar chart
x = np.arange(len(labels))  # the label locations
width = 0.2  # the width of the bars

fig, ax = plt.subplots(figsize=(10, 6))

# Plot each set of metrics
for i, metric_name in enumerate(metric_names):
    metric_values = [metric[i] for metric in metrics]
    ax.bar(x + i*width, metric_values, width, label=metric_name)

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_xlabel('Feature Sets')
ax.set_ylabel('Scores')
ax.set_title('Comparison of Metrics for Different Feature Sets (SVM)')
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(labels)
ax.legend()

fig.tight_layout()

plt.show()
"""