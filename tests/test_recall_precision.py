import pytest
from caca.agent import Agent
from caca.nlp import analyse

@pytest.mark.parametrize("question",[
    "Can you tell me my name?",
    "Do you remember my name?",
    "What name did I tell you?",
])
def test_recall_variants(question):
    a=Agent()
    sid=a.chat("My name is Jordan.")["conversation_id"]
    assert a.chat(question,sid)["response"]=="Your name is Jordan."

@pytest.mark.parametrize("message",[
    "What should I write next to my name on a CV?",
    "Can you explain why my name is hard to pronounce?",
    "What is my name in Japanese?",
    "Which city has the best museums?",
])
def test_unrelated_questions_not_intercepted(message):
    assert analyse(message).intent!="recall"

@pytest.mark.parametrize("message",[
    "My name is not Alex.",
    "I never prefer coffee.",
    "I used to prefer tea.",
    "My name is Alex?",
    "My colleague said my name is Alex.",
])
def test_no_false_memory(message):
    assert not analyse(message).entities

def test_explicit_location_update():
    a=Agent(max_turns=1)
    sid=a.chat("I live in Bristol.")["conversation_id"]
    a.chat("I moved to Leeds.",sid)
    a.chat("Hello!",sid)
    assert a.chat("Where do I live now?",sid)["response"]=="Your location is Leeds."

def test_mixed_statement_question():
    result=analyse("My name is Morgan. Can you help?")
    assert result.entities=={"name":"Morgan"}
    assert result.intent!="remember"
