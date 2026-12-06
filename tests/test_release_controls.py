from fastapi.testclient import TestClient
from caca.agent import Agent
from caca.api import create_app

def test_body_limit_and_bad_origin():
    c=TestClient(create_app(Agent()))
    assert c.post("/chat",content=b"x"*17000,headers={"Content-Type":"application/json"}).status_code==413
    assert c.post("/chat",json={"message":"hi"},headers={"origin":"http://["}).status_code==403
    assert "frame-ancestors 'none'" in c.get("/").headers["content-security-policy"]

def test_forget_keeps_unrelated_fact_and_session_isolation():
    a=Agent(max_turns=2)
    one=a.chat("My name is Alex. I live in Bristol.")["conversation_id"]
    two=a.chat("My name is Morgan.")["conversation_id"]
    a.chat("Actually, my name is Jordan.",one)
    assert a.chat("What is my name?",one)["response"]=="Your name is Jordan."
    r=a.chat("Forget my name.",one)
    assert r["memory"]=={"location":"Bristol"}
    assert "haven't" in a.chat("What is my name?",one)["response"]
    assert "Morgan" in a.chat("What is my name?",two)["response"]

def test_history_contains_no_deleted_name():
    a=Agent()
    sid=a.chat("My name is Alex.")["conversation_id"]
    a.chat("What is my name?",sid)
    a.chat("Forget my name.",sid)
    assert all("Alex" not in t for t in a.sessions[sid].history)
