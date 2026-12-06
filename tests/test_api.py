from fastapi.testclient import TestClient
from caca.agent import Agent
from caca.api import create_app

def test_api_round_trip():
    client = TestClient(create_app(Agent()))
    first = client.post("/chat", json={"message": "My name is Alex."})
    assert first.status_code == 200
    sid = first.json()["conversation_id"]
    assert client.post("/chat", json={"message": "What is my name?", "conversation_id": sid}).json()["response"] == "Your name is Alex."
    assert client.delete("/conversations/" + sid).status_code == 204
    assert client.post("/chat", json={"message": "Hello", "conversation_id": sid}).status_code == 404

def test_validation():
    client = TestClient(create_app(Agent()))
    for body in [{"message": " "}, {"message": "x"*1001}, {"message": "hi", "conversation_id": "bad"}, {"message": "hi", "extra": True}, {}]:
        assert client.post("/chat", json=body).status_code == 422

def test_health_and_ui():
    client = TestClient(create_app(Agent()))
    assert client.get("/health").json()["configured_backend"] == "rule-based"
    r = client.get("/")
    assert r.status_code == 200
    assert "Conversation Lab" in r.text
    assert r.headers["cache-control"] == "no-store"
