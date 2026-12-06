import pytest
from caca.agent import Agent, UnknownConversation
from caca.nlp import analyse

def test_recall_and_isolation():
    a = Agent()
    first = a.chat("My name is Alex.")
    sid = first["conversation_id"]
    assert a.chat("What is my name?", sid)["response"] == "Your name is Alex."
    assert "haven't" in a.chat("What is my name?")["response"]

def test_correct_fact():
    a = Agent()
    sid = a.chat("My favourite colour is blue.")["conversation_id"]
    a.chat("My favorite color is green.", sid)
    assert a.chat("What is my colour?", sid)["response"] == "Your favourite colour is green."

def test_reset_and_unknown():
    a = Agent()
    sid = a.chat("Hi")["conversation_id"]
    a.reset(sid)
    with pytest.raises(UnknownConversation):
        a.chat("Hi", sid)

def test_capacity():
    a = Agent(max_sessions=1)
    sid = a.chat("Hi")["conversation_id"]
    a.chat("Hi")
    with pytest.raises(UnknownConversation):
        a.chat("Hi", sid)

def test_history_and_sentiment():
    class Spy:
        name = "spy"
        def respond(self, history, message):
            self.history = history
            return "Tell me more."
    spy = Spy()
    a = Agent(spy, max_turns=1)
    first = a.chat("My name is Alex.")
    result = a.chat("I feel sad", first["conversation_id"])
    assert spy.history == ["My name is Alex.", first["response"]]
    assert result["sentiment"] == "negative"
    assert result["response"].startswith("I'm sorry")
    assert len(a.sessions[first["conversation_id"]].history) == 2

def test_backend_failure():
    class Broken:
        name = "broken"
        def respond(self, history, message):
            raise RuntimeError("failure")
    assert Agent(Broken()).chat("Something unfamiliar")["response_source"] == "rule-based-fallback"

@pytest.mark.parametrize("message,intent", [("Hello!", "greeting"), ("Bye", "farewell"), ("Can you help?", "request"), ("Why?", "question"), ("123", "unknown")])
def test_intent(message, intent):
    assert analyse(message).intent == intent

def test_expiry(monkeypatch):
    import caca.agent as module
    monkeypatch.setattr(module.time, "monotonic", lambda: 10.0)
    a = Agent(ttl_seconds=1)
    sid = a.chat("Hi")["conversation_id"]
    monkeypatch.setattr(module.time, "monotonic", lambda: 11.0)
    with pytest.raises(UnknownConversation):
        a.chat("Hi", sid)
