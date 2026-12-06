"""Bounded, process-local conversations and response orchestration."""
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from threading import RLock
from uuid import uuid4

from .generation import BaselineGenerator, Generator
from .nlp import analyse

logger = logging.getLogger(__name__)

class UnknownConversation(KeyError):
    pass


@dataclass
class Conversation:
    history: list[str] = field(default_factory=list)
    facts: dict[str, str] = field(default_factory=dict)
    touched: float = field(default_factory=time.monotonic)


class Agent:
    def __init__(self, generator: Generator | None = None, *, max_sessions: int = 128,
                 max_turns: int = 8, ttl_seconds: float = 3600):
        if max_sessions < 1 or max_turns < 1 or ttl_seconds <= 0:
            raise ValueError("Session limits must be positive")
        self.generator = generator or BaselineGenerator()
        self.max_sessions, self.max_turns, self.ttl_seconds = max_sessions, max_turns, ttl_seconds
        self.sessions: OrderedDict[str, Conversation] = OrderedDict()
        self.lock = RLock()

    def _expire(self, now: float) -> None:
        for key in list(self.sessions):
            if now - self.sessions[key].touched >= self.ttl_seconds:
                del self.sessions[key]

    def reset(self, conversation_id: str) -> None:
        with self.lock:
            self._expire(time.monotonic())
            if self.sessions.pop(conversation_id, None) is None:
                raise UnknownConversation(conversation_id)

    def chat(self, message: str, conversation_id: str | None = None) -> dict:
        message = message.strip()
        if not 1 <= len(message) <= 1000:
            raise ValueError("Message must contain 1–1000 characters")
        with self.lock:
            self._expire(time.monotonic())
            if conversation_id is None:
                if len(self.sessions) >= self.max_sessions:
                    self.sessions.popitem(last=False)
                conversation_id = str(uuid4())
                self.sessions[conversation_id] = Conversation()
            if conversation_id not in self.sessions:
                raise UnknownConversation(conversation_id)
            state = self.sessions[conversation_id]
            analysis = analyse(message)
            state.facts.update(analysis.entities)
            source = "dialogue-policy"
            if analysis.intent == "recall":
                field = "name" if "name" in message.casefold().split() or "name?" in message.casefold() else "favourite_colour"
                value = state.facts.get(field)
                label = "name" if field == "name" else "favourite colour"
                response = f"Your {label} is {value}." if value else f"You haven't told me your {label} yet."
            elif analysis.intent == "remember":
                response = "I'll remember that for this conversation."
            elif analysis.intent == "greeting":
                name = state.facts.get("name")
                response = f"Hello, {name}! How can I help?" if name else "Hello! How can I help?"
            elif analysis.intent == "farewell":
                response = "Goodbye! Thanks for chatting."
            else:
                source = self.generator.name
                try:
                    response = self.generator.respond(list(state.history), message).strip()
                    if not response:
                        raise ValueError("Empty generation")
                except Exception:
                    logger.warning("Response backend failed; using baseline")
                    response = BaselineGenerator().respond([], message)
                    source = "rule-based-fallback"
            if analysis.sentiment == "negative" and analysis.intent not in {"remember", "recall"}:
                response = "I'm sorry you're having a difficult time. " + response
            state.history.extend([message, response])
            del state.history[:-2 * self.max_turns]
            state.touched = time.monotonic()
            self.sessions.move_to_end(conversation_id)
            return {"conversation_id": conversation_id, "response": response,
                    "intent": analysis.intent, "sentiment": analysis.sentiment,
                    "entities": analysis.entities, "response_source": source}
