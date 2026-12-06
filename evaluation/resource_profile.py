"""Linux CPU profiling of a warm local agent with actual models enabled."""
import json
import os
import resource
import statistics
import time
from importlib.metadata import version
from caca.agent import Agent
from caca.generation import InstructionGenerator
from caca.nlp import TrainedDiagnostics

def rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024

def main():
    agent=Agent(InstructionGenerator(),diagnostics=TrainedDiagnostics())
    prompts=["Suggest two Python exercises.","How can I organise a small coding project?","What is a useful way to study statistics?","Can you clarify what a function does?"]
    rows=[]
    for prompt in prompts:
        start=time.perf_counter();cpu=time.process_time()
        result=agent.chat(prompt)
        assert result["response_source"]=="qwen-instruct",result["response_source"]
        assert result["diagnostics_status"]=="available"
        assert result["diagnostics"]["intent"]["source"]=="supervised-dialogue-act"
        rows.append({"wall_seconds":time.perf_counter()-start,"cpu_seconds":time.process_time()-cpu,"peak_rss_mib":rss_mib(),"response_chars":len(result["response"]),"timings_ms":result["timings_ms"]})
    print(json.dumps({"platform":"Linux CPU","logical_cpus":os.cpu_count(),"cold":rows[0],"warm":rows[1:],"warm_median_seconds":statistics.median(r["wall_seconds"] for r in rows[1:]),"peak_rss_mib":rss_mib(),"versions":{p:version(p) for p in ("torch","transformers","fastapi","scikit-learn")}},indent=2))
if __name__=="__main__":
    main()
