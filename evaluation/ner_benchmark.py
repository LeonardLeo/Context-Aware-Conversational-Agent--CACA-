"""External MultiNERD English test sample; research-only dataset CC BY-NC-SA 4.0.

Scores exact character-span/type matches for PER, LOC, ORG only.
No source text is stored or redistributed. Automatic annotations may be noisy.
"""
import json
import random
from collections import Counter
from datasets import load_dataset
from transformers import pipeline

TYPES={1:"PER",2:"PER",3:"ORG",4:"ORG",5:"LOC",6:"LOC"}

def gold_spans(tokens,tags):
    spans=set()
    pos=0
    active=None
    for token,tag in zip(tokens,tags):
        end=pos+len(token)
        label=TYPES.get(tag)
        if label and tag%2==0 and active and active[2]==label:
            active=(active[0],end,label)
        else:
            if active:spans.add(active)
            active=(pos,end,label) if label else None
        pos=end+1
    if active:spans.add(active)
    return spans

def main():
    data=load_dataset("Babelscape/multinerd",split="test",streaming=True)
    # Reservoir sampling within the first 600 English records bounds download.
    pool=[]
    for row in data:
        if row["lang"]=="en" and len(row["tokens"])<=150:
            pool.append(row)
            if len(pool)==600:break
    rows=random.Random(42).sample(pool,min(100,len(pool)))
    if not rows:raise RuntimeError("No English records")
    model=pipeline("token-classification",model="dslim/bert-base-NER",aggregation_strategy="simple",device=-1)
    counts={k:Counter() for k in ("PER","LOC","ORG")}
    for row in rows:
        text=" ".join(row["tokens"])
        gold=gold_spans(row["tokens"],row["ner_tags"])
        pred={(int(e["start"]),int(e["end"]),e["entity_group"]) for e in model(text) if e["entity_group"] in counts}
        for label,c in counts.items():
            g={x for x in gold if x[2]==label};p={x for x in pred if x[2]==label}
            c.update(tp=len(g&p),fp=len(p-g),fn=len(g-p))
    def measure(c):
        tp,fp,fn=(c[k] for k in ("tp","fp","fn"))
        return {"tp":tp,"fp":fp,"fn":fn,"precision":tp/(tp+fp) if tp+fp else 0,"recall":tp/(tp+fn) if tp+fn else 0,"f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0}
    total=sum(counts.values(),Counter())
    print(json.dumps({"dataset":"Babelscape/multinerd","scope":"English test, 100 sampled from first 600 eligible records, PER/LOC/ORG only","n":len(rows),"micro":measure(total),"per_type":{k:measure(v) for k,v in counts.items()}},indent=2))

if __name__=="__main__":
    main()
