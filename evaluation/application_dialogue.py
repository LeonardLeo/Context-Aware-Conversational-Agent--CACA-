"""End-to-end grounded recall and unseen open-dialogue diagnostic (not a general benchmark)."""
import argparse
import json
import time
from caca.agent import Agent
from caca.generation import InstructionGenerator

FACT_CASES=[
    (["My name is Priya.","Actually, my name is Maya.","Hello!"],"What name did I tell you?","Maya"),
    (["I live in York.","I moved to Bath.","Hi!"],"Where do I live now?","Bath"),
    (["My dog is called Nala.","Hello!"],"Do you remember my dog's name?","Nala"),
    (["I prefer pears.","I now prefer peaches.","Hi!"],"Which fruit do I prefer now?","peaches"),
    (["My favourite colour is violet.","Hello!"],"What's my favourite colour?","violet"),
    (["I enjoy reading historical fiction.","Hello!"],"What genre do I enjoy reading?","historical fiction"),
]
OPEN_CASES=[
    (["I have already installed Python."],"What should I do next to practise it?"),
    (["I have ten minutes before a meeting."],"Suggest one activity that fits my time."),
    (["I prefer quiet places."],"Suggest a way to unwind after work."),
    ([],"Give me exactly two simple Python practice exercises."),
    ([],"I am disappointed that I missed my train."),
    ([],"Can you help me fix this?"),
]
def main():
    p=argparse.ArgumentParser();p.add_argument("--model",default="Qwen/Qwen2.5-0.5B-Instruct");args=p.parse_args()
    model=InstructionGenerator(args.model)
    agent=Agent(model,max_turns=1)
    recall=[]
    for history,prompt,target in FACT_CASES:
        sid=None
        for msg in history:sid=agent.chat(msg,sid)["conversation_id"]
        r=agent.chat(prompt,sid)
        recall.append({"question":prompt,"response":r["response"],"expected":target,"source":r["response_source"],"match":target.lower() in r["response"].lower() and r["response_source"]=="dialogue-policy"})
    assert all(x["match"] for x in recall),recall
    outputs=[]
    for history,prompt in OPEN_CASES:
        sid=None
        for msg in history:sid=agent.chat(msg,sid)["conversation_id"]
        start=time.perf_counter();r=agent.chat(prompt,sid)
        outputs.append({"history":history,"prompt":prompt,"response":r["response"],"source":r["response_source"],"seconds":round(time.perf_counter()-start,3)})
    assert all(x["source"]=="qwen-instruct" and x["response"].strip() for x in outputs),outputs
    print(json.dumps({"model":args.model,"grounded_recall":recall,"open_dialogue":outputs},indent=2,ensure_ascii=False))
if __name__=="__main__":main()
