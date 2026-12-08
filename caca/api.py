"""HTTP interface for a local, single-process demonstration."""
import os
from pathlib import Path
from uuid import UUID
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from urllib.parse import urlsplit
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .agent import Agent, UnknownConversation
from .generation import BaselineGenerator, DialoGPTGenerator, InstructionGenerator
from .nlp import TrainedDiagnostics

class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=1000)
    conversation_id: UUID | None = None

    @field_validator("message")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message must not be blank")
        return value.strip()


class ChatResponse(BaseModel):
    conversation_id: UUID
    response: str
    intent: str
    sentiment: str
    entities: dict[str, str]
    response_source: str
    memory: dict[str, str]
    retained_turns: int
    latency_ms: float
    diagnostics: dict | None
    diagnostics_status: str
    timings_ms: dict[str, float]


def create_app(agent: Agent | None = None, *, max_inflight: int = 2) -> FastAPI:
    if max_inflight < 1:
        raise ValueError("max_inflight must be positive")
    admission = BoundedSemaphore(max_inflight)
    if agent is None:
        mode = os.getenv("CACA_BACKEND", "baseline")
        backends = {"baseline": BaselineGenerator, "dialogpt": DialoGPTGenerator, "qwen": InstructionGenerator}
        if mode not in backends:
            raise ValueError("CACA_BACKEND must be baseline, dialogpt or qwen")
        agent = Agent(backends[mode](), diagnostics=TrainedDiagnostics() if os.getenv("CACA_DIAGNOSTICS") == "1" else None)
    app = FastAPI(title="Context-Aware Conversational Agent", version="0.5.0")
    app.state.agent = agent
    app.add_middleware(NoCacheMiddleware)
    app.add_middleware(BodyLimitMiddleware)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"])

    @app.middleware("http")
    async def local_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and request.method not in {"GET", "HEAD", "OPTIONS"}:
            try:
                parsed = urlsplit(origin)
            except ValueError:
                return JSONResponse({"detail": "Invalid origin"}, status_code=403)
            if parsed.scheme != request.url.scheme or parsed.netloc != request.url.netloc or parsed.path or parsed.query or parsed.fragment:
                return JSONResponse({"detail": "Cross-origin writes are not allowed"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path == "/":
            response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        return response

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).with_name("web") / "index.html")

    @app.get("/assets/lab.css", include_in_schema=False)
    def stylesheet():
        return FileResponse(Path(__file__).with_name("web") / "lab.css", media_type="text/css")

    @app.get("/assets/lab.js", include_in_schema=False)
    def javascript():
        return FileResponse(Path(__file__).with_name("web") / "lab.js", media_type="text/javascript")

    @app.get("/health")
    def health():
        return {"status": "ok", "configured_backend": agent.generator.name,
                "model_id": getattr(agent.generator, "model_id", None),\n                "diagnostics_enabled": agent.diagnostics is not None}

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest):
        if not admission.acquire(blocking=False):
            raise HTTPException(429, "The local model is busy; please retry", headers={"Retry-After":"2"})
        try:
            return agent.chat(request.message, str(request.conversation_id) if request.conversation_id else None)
        except UnknownConversation:
            raise HTTPException(404, "Conversation expired or unknown; start a new chat") from None
        finally:
            admission.release()

    @app.delete("/conversations/{conversation_id}", status_code=204)
    def reset(conversation_id: UUID):
        if not admission.acquire(blocking=False):
            raise HTTPException(429, "The local model is busy; please retry", headers={"Retry-After":"2"})
        try:
            agent.reset(str(conversation_id))
        except UnknownConversation:
            raise HTTPException(404, "Conversation expired or unknown") from None
        finally:
            admission.release()

    return app


class NoCacheMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def send_no_cache(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append((b"cache-control", b"no-store"))
            await send(message)
        await self.app(scope, receive, send_no_cache)

class BodyLimitMiddleware:
    """Bound actual request bytes for the local chat endpoint."""
    def __init__(self, app, limit=16384):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") != "/chat" or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.limit:
                return await JSONResponse({"detail":"Request body too large"}, status_code=413)(scope, receive, send)
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        delivered = False
        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type":"http.request","body":bytes(body),"more_body":False}
            return await receive()
        return await self.app(scope, replay, send)
