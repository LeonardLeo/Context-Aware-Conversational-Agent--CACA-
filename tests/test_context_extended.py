import pytest
from caca.agent import Agent
from caca.nlp import analyse

@pytest.mark.parametrize("statement,question,expected", [
    ("My dog is called Milo.", "What is my dog's name?", "Milo"),
    ("I live in Bristol.", "Which city did I say I live in?", "Bristol"),
    ("I enjoy reading science fiction.", "What genre did I say I enjoy?", "science fiction"),
    ("I do not like football. I prefer tennis.", "Which sport do I prefer?", "tennis"),
])
def test_context(statement, question, expected):
    a = Agent()
    sid = a.chat(statement)["conversation_id"]
    result = a.chat(question, sid)
    assert expected in result["response"]
    assert result["response_source"] == "dialogue-policy"

def test_preference_update():
    a = Agent()
    sid = a.chat("I prefer tea.")["conversation_id"]
    a.chat("Now I prefer coffee.", sid)
    result = a.chat("Which drink do I prefer now?", sid)
    assert result["memory"]["preference"] == "coffee"
    assert "coffee" in result["response"]

def test_negation_and_diagnostic_metadata():
    assert analyse("I am not happy.").sentiment == "negative"
    result = Agent().chat("Hello")
    assert result["retained_turns"] == 1
    assert result["latency_ms"] >= 0
    assert result["diagnostics_status"] == "disabled"

def test_no_false_personal_name_recall():
    assert analyse("What is the name of this book?").intent == "question"

def test_echo_rejected():
    class Echo:
        name = "echo"
        def respond(self, history, message):
            return message
    assert Agent(Echo()).chat("Tell me something.")["response_source"] == "rule-based-fallback"
