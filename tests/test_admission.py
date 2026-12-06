from threading import Event
from concurrent.futures import ThreadPoolExecutor
from fastapi.testclient import TestClient
from caca.agent import Agent
from caca.api import create_app

def test_bounded_admission():
    entered=Event()
    release=Event()
    class Slow:
        name="slow"
        def respond(self,history,message):
            entered.set()
            if not release.wait(10):
                raise RuntimeError("test timed out")
            return "Completed."
    app=create_app(Agent(Slow()),max_inflight=1)
    def send():
        with TestClient(app) as c:
            return c.post("/chat",json={"message":"Tell me a story."})
    with ThreadPoolExecutor(max_workers=1) as pool:
        first=pool.submit(send)
        try:
            assert entered.wait(5)
            with TestClient(app) as c:
                rejected=c.post("/chat",json={"message":"Hello"})
                assert rejected.status_code==429
                assert rejected.headers["retry-after"]=="2"
                assert c.get("/health").status_code==200
        finally:
            release.set()
        assert first.result(timeout=10).status_code==200
    with TestClient(app) as c:
        assert c.post("/chat",json={"message":"Hello"}).status_code==200

def test_timing_and_forget_diagnostics():
    class Counter:
        calls=0
        def analyse(self,message):
            self.calls+=1
            return {}
    diag=Counter()
    a=Agent(diagnostics=diag)
    sid=a.chat("My name is Alex.")["conversation_id"]
    r=a.chat("Forget my name.",sid)
    assert diag.calls==1
    assert r["diagnostics_status"]=="skipped"
    assert all(v>=0 for v in r["timings_ms"].values())
    assert set(r["timings_ms"])=={"queue_and_state","policy_and_generation","diagnostics"}
