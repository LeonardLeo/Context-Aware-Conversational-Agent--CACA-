"""HTTP interface for a local, single-process demonstration."""
import os
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, HTTPException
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


def create_app(agent: Agent | None = None) -> FastAPI:
    if agent is None:
        mode = os.getenv("CACA_BACKEND", "baseline")
        backends = {"baseline": BaselineGenerator, "dialogpt": DialoGPTGenerator, "qwen": InstructionGenerator}
        if mode not in backends:
            raise ValueError("CACA_BACKEND must be baseline, dialogpt or qwen")
        agent = Agent(backends[mode](), diagnostics=TrainedDiagnostics() if os.getenv("CACA_DIAGNOSTICS") == "1" else None)
    app = FastAPI(title="Context-Aware Conversational Agent", version="0.3.0")
    app.state.agent = agent
    app.add_middleware(NoCacheMiddleware)

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).with_name("web") / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "configured_backend": agent.generator.name}

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest):
        try:
            return agent.chat(request.message, str(request.conversation_id) if request.conversation_id else None)
        except UnknownConversation:
            raise HTTPException(404, "Conversation expired or unknown; start a new chat") from None

    @app.delete("/conversations/{conversation_id}", status_code=204)
    def reset(conversation_id: UUID):
        try:
            agent.reset(str(conversation_id))
        except UnknownConversation:
            raise HTTPException(404, "Conversation expired or unknown") from None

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
