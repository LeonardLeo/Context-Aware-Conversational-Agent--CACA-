"""Small diagnostic probe of real pretrained pipelines; not a population benchmark."""
import json
from caca.nlp import TrainedDiagnostics

if __name__ == "__main__":
    model = TrainedDiagnostics()
    messages = ["I loved the service in London.", "I am disappointed with the service.", "Can you help me find a hotel?", "My colleague Sarah works at Microsoft in Seattle."]
    for message in messages:
        print(json.dumps({"message": message, "output": model.analyse(message)}))
