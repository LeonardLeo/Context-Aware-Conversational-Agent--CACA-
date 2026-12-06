import pytest
from fastapi.testclient import TestClient
from caca.api import create_app
from caca.agent import Agent
from caca.generation import complete_response
from caca.nlp import selective_label

@pytest.mark.parametrize("scores,label", [([.8,.1,.1], "request"), ([.4,.35,.25], "uncertain"), ([.7,.65,.05], "uncertain")])
def test_abstention(scores, label):
    assert selective_label(["request","question","other"],scores)["label"] == label

def test_truncated_response():
    assert complete_response("Try functions. Then consider", exhausted=True) == "Try functions."
    assert complete_response("Incomplete", exhausted=True) == ""
    assert complete_response("Complete without punctuation", exhausted=False) == "Complete without punctuation"

def test_origin_and_host():
    c = TestClient(create_app(Agent()))
    assert c.post("/chat", json={"message":"Hello"},headers={"origin":"https://external.example"}).status_code == 403
    assert c.post("/chat", json={"message":"Hello"},headers={"origin":"http://testserver"}).status_code == 200
    assert c.get("/health",headers={"host":"external.example"}).status_code == 400
    assert c.get("/health").headers["x-content-type-options"] == "nosniff"

def test_memory_is_not_inferred_from_ner():
    class Diagnostics:
        def analyse(self, message):
            return {"named_entities":[{"text":"Sarah","label":"PER","score":1.0}]}
    result=Agent(diagnostics=Diagnostics()).chat("My colleague Sarah is here.")
    assert result["memory"] == {}
    assert result["diagnostics"]["named_entities"][0]["text"] == "Sarah"
