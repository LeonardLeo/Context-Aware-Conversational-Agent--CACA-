from fastapi.testclient import TestClient
from caca.api import create_app
from caca.agent import Agent

def test_external_assets_and_strict_csp():
    c=TestClient(create_app(Agent()))
    home=c.get("/")
    assert "unsafe-inline" not in home.headers["content-security-policy"]
    assert '/assets/lab.css' in home.text and '/assets/lab.js' in home.text
    assert c.get("/assets/lab.css").status_code==200
    assert c.get("/assets/lab.js").status_code==200
    assert "text/javascript" in c.get("/assets/lab.js").headers["content-type"]
