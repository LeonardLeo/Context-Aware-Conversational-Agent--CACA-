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
    return [str(turns[-1]) for turns in split["dialog"]], list(split["act_label_text"])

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
    models={}
    validation={}
    for mode in ("word", "word-char"):
        v=vectorizer(mode)
        train_matrix=v.transform(train_x)
        val_matrix=v.transform(val_x)
        for name,weight in (("unweighted",None),("balanced","balanced")):
            candidate=LogisticRegression(max_iter=500,random_state=42,class_weight=weight)
            candidate.fit(train_matrix,train_y)
            assert tuple(candidate.classes_) == LABELS
            key=mode+"-"+name
            models[key]=(candidate,mode)
            validation[key]=metrics(val_y,predict(candidate.predict_proba(val_matrix),0,0))
    chosen=max(models,key=lambda name:validation[name]["macro_f1"])
    clf,mode=models[chosen]
    v=vectorizer(mode)
    scores=clf.predict_proba(v.transform(val_x))
    candidates=[]
    # Prioritise minority-class performance, not accuracy on accepted items alone.
    for threshold in (0,.35,.4,.5,.6,.7,.8):
        for margin in (0,.1,.2):
            m=metrics(val_y,predict(scores,threshold,margin))
            if m["coverage"]>=.70:
                candidates.append((m["macro_f1"],m["selective_accuracy"],threshold,margin))
    _,_,threshold,margin=max(candidates)
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({"classes":list(LABELS),"n_features":int(clf.coef_.shape[1]),"feature_mode":mode,"weights":clf.coef_.tolist(),"bias":clf.intercept_.tolist(),"threshold":threshold,"margin":margin}),encoding="utf-8")
    portable=DialogueActClassifier(str(path))
    test_scores=portable.probabilities(test_x)
    assert np.allclose(test_scores,clf.predict_proba(v.transform(test_x)),atol=1e-8)
    predicted=predict(test_scores,threshold,margin)
    # The model used for live diagnostics must agree with exported inference.
    for utterance in ("What time does the train leave?", "Please open the window.", "I will call tomorrow."):
        result=portable.analyse(utterance)
        expected=predict(portable.probabilities([utterance]),threshold,margin)[0]
        assert result["label"]==expected
        assert result["source"]=="supervised-dialogue-act"
    print(json.dumps({"dataset":"DeepPavlov/daily_dialog","train_n":len(train_y),"validation_n":len(val_y),"test_n":len(test_y),"selected_model":chosen,"feature_mode":mode,"validation_candidates":validation,"threshold":threshold,"margin":margin,"unfiltered":metrics(test_y,predict(test_scores,0,0)),"selective":metrics(test_y,predicted),"labels":[*LABELS,"uncertain"],"confusion":confusion_matrix(test_y,predicted,labels=[*LABELS,"uncertain"]).tolist()},indent=2))
if __name__=="__main__":
    main()
