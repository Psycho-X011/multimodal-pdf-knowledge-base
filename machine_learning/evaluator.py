from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def evaluate_predictions(labels, predictions):
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision_weighted": precision_score(labels, predictions, average="weighted", zero_division=0),
        "recall_weighted": recall_score(labels, predictions, average="weighted", zero_division=0),
        "f1_weighted": f1_score(labels, predictions, average="weighted", zero_division=0),
        "sample_count": len(labels),
    }
