"""Portable supervised dialogue-act classifier, separate from memory policy."""
import json
from pathlib import Path

LABELS = ("commissive", "directive", "inform", "question")
N_FEATURES = 8192

def vectorizer():
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(n_features=N_FEATURES, ngram_range=(1, 2),
                             alternate_sign=False, norm="l2")

class DialogueActClassifier:
    def __init__(self, path: str):
        import numpy as np
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if tuple(data["classes"]) != LABELS or data["n_features"] != N_FEATURES:
            raise ValueError("Incompatible dialogue-act artifact")
        self.weights = np.asarray(data["weights"], dtype=float)
        self.bias = np.asarray(data["bias"], dtype=float)
        if self.weights.shape != (4, N_FEATURES) or self.bias.shape != (4,) or not np.isfinite(self.weights).all() or not np.isfinite(self.bias).all():
            raise ValueError("Invalid dialogue-act weights")
        self.threshold = float(data["threshold"])
        self.margin = float(data["margin"])
        if not (0 <= self.threshold <= 1 and 0 <= self.margin <= 1):
            raise ValueError("Invalid thresholds")
        self.vectorizer = vectorizer()

    def probabilities(self, texts):
        import numpy as np
        logits = self.vectorizer.transform(texts) @ self.weights.T + self.bias
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    def analyse(self, message: str) -> dict:
        from .nlp import selective_label
        scores = self.probabilities([message])[0]
        return {**selective_label(list(LABELS), scores.tolist(), threshold=self.threshold, margin=self.margin),
                "source": "supervised-dialogue-act"}
