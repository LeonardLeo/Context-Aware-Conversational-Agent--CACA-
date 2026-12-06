"""Validation-selected sentiment abstention on a larger, disjoint TweetEval sample.
The pretrained model may overlap with the source corpus; no independence claim.
"""
import json
import random
from datasets import load_dataset
from transformers import pipeline
from caca.nlp import selective_label

LABELS=["negative","neutral","positive"]

def sample(data,n,seed,exclude=()):
    excluded=set(exclude)
    rng=random.Random(seed)
    return [i for label in range(3) for i in rng.sample([j for j,y in enumerate(data["label"]) if y==label and j not in excluded],n)]

def infer(data,indices,model):
    return [(LABELS[data[i]["label"]],model(data[i]["text"],truncation=True,max_length=512,top_k=None)) for i in indices]

def evaluate(rows,threshold,margin):
    matrix={g:{p:0 for p in [*LABELS,"uncertain"]} for g in LABELS}
    for gold,scores in rows:
        result=selective_label([s["label"] for s in scores],[s["score"] for s in scores],threshold=threshold,margin=margin)
        matrix[gold][result["label"]]+=1
    correct=sum(matrix[k][k] for k in LABELS)
    accepted=len(rows)-sum(matrix[k]["uncertain"] for k in LABELS)
    f1=[]
    for label in LABELS:
        tp=matrix[label][label]
        fp=sum(matrix[g][label] for g in LABELS if g!=label)
        fn=sum(matrix[label][p] for p in matrix[label] if p!=label)
        f1.append(2*tp/(2*tp+fp+fn) if tp else 0)
    return {"n":len(rows),"accuracy":correct/len(rows),"coverage":accepted/len(rows),"selective_accuracy":correct/accepted if accepted else None,"macro_f1":sum(f1)/3,"confusion":matrix}

def main():
    data=load_dataset("cardiffnlp/tweet_eval","sentiment")
    old=sample(data["test"],30,42)
    validation=sample(data["validation"],60,17)
    test=sample(data["test"],100,2026,old)
    assert not set(old)&set(test)
    model=pipeline("sentiment-analysis",model="cardiffnlp/twitter-roberta-base-sentiment-latest",device=-1)
    v=infer(data["validation"],validation,model)
    t=infer(data["test"],test,model)
    candidates=[]
    for threshold in (0,.4,.5,.55,.6,.7,.8):
        for margin in (0,.05,.1,.15,.2):
            metrics=evaluate(v,threshold,margin)
            if metrics["coverage"]>=.8:
                candidates.append((metrics["macro_f1"],metrics["selective_accuracy"],threshold,margin))
    _,_,threshold,margin=max(candidates)
    print(json.dumps({"validation_n":len(v),"test_n":len(t),"previous_test_excluded":len(old),"selected_threshold":threshold,"selected_margin":margin,"validation_selected":evaluate(v,threshold,margin),"baseline_test":evaluate(t,.55,.10),"selected_test":evaluate(t,threshold,margin)},indent=2))
if __name__=="__main__":main()
