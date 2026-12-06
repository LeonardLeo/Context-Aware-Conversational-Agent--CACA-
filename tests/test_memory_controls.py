from caca.agent import Agent
from caca.nlp import analyse

def test_correction_and_deletion():
    a=Agent()
    sid=a.chat("My name is Alex.")["conversation_id"]
    a.chat("Actually, my name is Jordan.",sid)
    assert a.chat("What is my name?",sid)["response"] == "Your name is Jordan."
    result=a.chat("Forget my name.",sid)
    assert "name" not in result["memory"]
    assert result["retained_turns"] == 1
    assert "haven't" in a.chat("What is my name?",sid)["response"]

def test_latest_memory_after_history_eviction():
    class Spy:
        name="spy"
        def respond_with_memory(self,history,message,facts):
            self.facts=facts
            return "A relevant response."
    spy=Spy()
    a=Agent(spy,max_turns=1)
    sid=a.chat("I prefer tea.")["conversation_id"]
    a.chat("Actually, I prefer coffee.",sid)
    a.chat("Hello.",sid)
    a.chat("Tell me something interesting.",sid)
    assert spy.facts == {"preference":"coffee"}

def test_forget_everything():
    a=Agent()
    sid=a.chat("My name is Alex. I live in Bristol.")["conversation_id"]
    assert a.chat("Forget everything.",sid)["memory"] == {}

def test_no_question_memory_write():
    assert not analyse("My name is Alex?").entities
