"""Train on DailyDialog train, choose abstention on validation, evaluate on test."""
import argparse
import json
from pathlib import Path
import numpy as np
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from caca.dialogue_act import LABELS, N_FEATURES, vectorizer, DialogueActClassifier

def extract(split):
    column = next((c for c in ("utterance", "text", "sentence", "response") if c in split.column_names), None)
    if column is None:
        raise ValueError(f"No utterance column: {split.column_names}")
    return [str(x) for x in split[column]], list(split["act_label_text"])

def metrics(gold, predicted):
    accepted = [i for i, p in enumerate(predicted) if p != "uncertain"]
    return {"n": len(gold), "coverage": len(accepted)/len(gold),
            "accuracy": float(accuracy_score(gold, predicted)),
            "macro_f1": float(f1_score(gold, predicted, labels=list(LABELS), average="macro", zero_division=0)),
            "selective_accuracy": sum(gold[i] == predicted[i] for i in accepted)/len(accepted) if accepted else None}

def predict(scores, threshold, margin):
    order = np.argsort(scores, axis=1)
    return [LABELS[a[-1]] if s[a[-1]] >= threshold and s[a[-1]]-s[a[-2]] >= margin else "uncertain" for s,a in zip(scores,order)]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output", default="qa-artifacts/dialogue-act.json")
    args=parser.parse_args()
    ds=load_dataset("DeepPavlov/daily_dialog")
    # The dataset exposes utterance-level rows; its original splits are retained.
    train_x, train_y=extract(ds["train"])
    val_x,val_y=extract(ds["validation"])
    test_x,test_y=extract(ds["test"])
    v=vectorizer()
    clf=LogisticRegression(max_iter=400,random_state=42)
    clf.fit(v.transform(train_x),train_y)
    assert tuple(clf.classes_) == LABELS
    scores=clf.predict_proba(v.transform(val_x))
    candidates=[]
    for threshold in (.4,.5,.6,.7,.8):
        for margin in (0,.1,.2):
            m=metrics(val_y,predict(scores,threshold,margin))
            if m["coverage"]>=.70:
                candidates.append((m["selective_accuracy"],m["macro_f1"],threshold,margin))
    _,_,threshold,margin=max(candidates) if candidates else (0,0,0,0)
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({"classes":list(LABELS),"n_features":N_FEATURES,"weights":clf.coef_.tolist(),"bias":clf.intercept_.tolist(),"threshold":threshold,"margin":margin}),encoding="utf-8")
    portable=DialogueActClassifier(str(path))
    test_scores=portable.probabilities(test_x)
    assert np.allclose(test_scores,clf.predict_proba(v.transform(test_x)),atol=1e-8)
    predicted=predict(test_scores,threshold,margin)
    print(json.dumps({"dataset":"DeepPavlov/daily_dialog","train_n":len(train_y),"validation_n":len(val_y),"test_n":len(test_y),"threshold":threshold,"margin":margin,"unfiltered":metrics(test_y,predict(test_scores,0,0)),"selective":metrics(test_y,predicted),"labels":[*LABELS,"uncertain"],"confusion":confusion_matrix(test_y,predicted,labels=[*LABELS,"uncertain"]).tolist()},indent=2))
if __name__=="__main__":
    main()
