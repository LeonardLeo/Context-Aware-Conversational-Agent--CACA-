"""Select NER aggregation and person confidence on validation, test on a fresh pool."""
import json
import random
from collections import Counter
from datasets import load_dataset
from transformers import pipeline
from .ner_benchmark import gold_spans

TYPES=("PER","LOC","ORG")

def sample(split,skip=0):
    rows=[]
    seen=0
    for row in load_dataset("Babelscape/multinerd",split=split,streaming=True):
        if row["lang"]!="en" or len(row["tokens"])>150:
            continue
        seen+=1
        if seen<=skip: continue
        rows.append(row)
        if len(rows)==600:break
    if len(rows)<100:raise RuntimeError("Insufficient sample")
    return random.Random(42).sample(rows,100)

def prepare(rows,model,aggregation):
    return [(gold_spans(r["tokens"],r["ner_tags"]),model(" ".join(r["tokens"]),aggregation_strategy=aggregation)) for r in rows]

def score(rows,threshold):
    counts={k:Counter() for k in TYPES}
    for gold,entities in rows:
        pred={(int(e["start"]),int(e["end"]),e["entity_group"]) for e in entities if e["entity_group"] in TYPES and (e["entity_group"]!="PER" or float(e["score"])>=threshold)}
        for label,c in counts.items():
            g={x for x in gold if x[2]==label};p={x for x in pred if x[2]==label}
            c.update(tp=len(g&p),fp=len(p-g),fn=len(g-p))
    def metric(c):
        tp,fp,fn=(c[k] for k in ("tp","fp","fn"))
        return {"tp":tp,"fp":fp,"fn":fn,"precision":tp/(tp+fp) if tp+fp else 0,"recall":tp/(tp+fn) if tp+fn else 0,"f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0}
    return {"micro":metric(sum(counts.values(),Counter())),"per_type":{k:metric(v) for k,v in counts.items()}}

def main():
    model=pipeline("token-classification",model="dslim/bert-base-NER",aggregation_strategy="simple",device=-1)
    validation=sample("validation")
    test=sample("test",skip=600)
    candidates=[]
    for aggregation in ("simple","first","average","max"):
        rows=prepare(validation,model,aggregation)
        for threshold in (0,.80,.90,.95,.98,.99):
            result=score(rows,threshold)
            candidates.append({"aggregation":aggregation,"person_threshold":threshold,"validation":result})
    chosen=max(candidates,key=lambda x:(x["validation"]["per_type"]["PER"]["f1"],x["validation"]["micro"]["f1"]))
    baseline=score(prepare(test,model,"simple"),0)
    selected=score(prepare(test,model,chosen["aggregation"]),chosen["person_threshold"])
    print(json.dumps({"validation_n":len(validation),"test_n":len(test),"test_pool_skip":600,"chosen":chosen,"baseline_test":baseline,"selected_test":selected},indent=2))

if __name__=="__main__":
    main()
