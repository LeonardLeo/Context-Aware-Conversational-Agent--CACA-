"""Deterministic balanced sample of the TweetEval held-out sentiment split.

The model may have been trained on overlapping data; this is an external
labelled benchmark, not a guaranteed contamination-free test.
"""
import json
import random
from collections import Counter
from datasets import load_dataset
from transformers import pipeline
from caca.nlp import selective_label

LABELS = ["negative", "neutral", "positive"]

def main():
    data = load_dataset("cardiffnlp/tweet_eval", "sentiment", split="test")
    rng = random.Random(42)
    indices = [i for label in range(3) for i in rng.sample([j for j, y in enumerate(data["label"]) if y == label], 30)]
    model = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest", device=-1)
    matrix = {gold: {pred: 0 for pred in [*LABELS, "uncertain"]} for gold in LABELS}
    rows = []
    for idx in indices:
        row = data[idx]
        scores = model(row["text"], truncation=True, top_k=None)
        pred = selective_label([s["label"] for s in scores], [s["score"] for s in scores], threshold=.55, margin=.10)
        gold = LABELS[row["label"]]
        matrix[gold][pred["label"]] += 1
        rows.append({"index":idx,"gold":gold,**pred})
    total = len(rows)
    accepted = sum(r["accepted"] for r in rows)
    correct = sum(r["gold"] == r["label"] for r in rows)
    f1 = []
    for label in LABELS:
        tp = matrix[label][label]
        fp = sum(matrix[g][label] for g in LABELS if g != label)
        fn = sum(matrix[label][p] for p in matrix[label] if p != label)
        f1.append(2*tp/(2*tp+fp+fn) if tp else 0)
    print(json.dumps({"dataset":"cardiffnlp/tweet_eval sentiment test","seed":42,"n":total,"coverage":accepted/total,"accuracy_including_abstentions":correct/total,"selective_accuracy":correct/accepted if accepted else None,"macro_f1":sum(f1)/3,"confusion":matrix,"rows":rows},indent=2))

if __name__ == "__main__":
    main()
