"""Resolve immutable model revisions before an integration run."""
import json
from pathlib import Path
from huggingface_hub import HfApi

MODELS=["Qwen/Qwen2.5-0.5B-Instruct","Qwen/Qwen2.5-1.5B-Instruct","cardiffnlp/twitter-roberta-base-sentiment-latest","dslim/bert-base-NER","typeform/distilbert-base-uncased-mnli","microsoft/DialoGPT-medium"]

if __name__=="__main__":
    api=HfApi()
    manifest={name:api.model_info(name).sha for name in MODELS}
    Path("model-revisions.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2))
