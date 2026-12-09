from sklearn.linear_model import LogisticRegression

from machine_learning.feature_extractor import QueryFeatureExtractor


class EvidenceEvaluator:
    """Trainable baseline; deterministic heuristics remain available before fit."""

    def __init__(self):
        self.features = QueryFeatureExtractor()
        self.model = LogisticRegression(max_iter=500)
        self.is_fitted = False

    def fit(self, queries, labels):
        self.model.fit(self.features.transform(queries), labels)
        self.is_fitted = True
        return self

    def predict(self, queries):
        if not self.is_fitted:
            raise RuntimeError("EvidenceEvaluator must be fitted before prediction.")
        return self.model.predict(self.features.transform(queries)).tolist()
