"""Transparent, intentionally limited NLP baseline."""
import re
from dataclasses import dataclass

NAME = re.compile(r"\b(?:my name is|call me)\s+([A-Za-z][A-Za-z'-]{0,39})(?=[\s.!?]|$)", re.I)
FAVOURITE = re.compile(r"\bmy favou?rite (?:colour|color) is\s+([A-Za-z][A-Za-z -]{0,39}?)(?=[.!?]|$)", re.I)
NEGATIVE = {"sad", "upset", "frustrated", "angry", "worried", "unhappy", "terrible"}
POSITIVE = {"happy", "excited", "great", "wonderful", "delighted", "excellent"}

@dataclass(frozen=True)
class Analysis:
    intent: str
    sentiment: str
    entities: dict[str, str]


def analyse(message: str) -> Analysis:
    text = message.casefold().strip()
    words = set(re.findall(r"[a-z]+", text))
    entities = {}
    name = NAME.search(message)
    colour = FAVOURITE.search(message)
    if name:
        entities["name"] = name.group(1)
    if colour:
        entities["favourite_colour"] = colour.group(1).strip()
    if "what" in words and ("name" in words or "colour" in words or "color" in words):
        intent = "recall"
    elif entities:
        intent = "remember"
    elif text.rstrip("!. ") in {"hello", "hi", "hey", "good morning", "good evening"}:
        intent = "greeting"
    elif text.rstrip("!. ") in {"bye", "goodbye", "see you"}:
        intent = "farewell"
    elif text.startswith(("can you ", "could you ", "please ")):
        intent = "request"
    elif text.endswith("?"):
        intent = "question"
    else:
        intent = "unknown"
    negative, positive = len(words & NEGATIVE), len(words & POSITIVE)
    sentiment = "negative" if negative > positive else "positive" if positive > negative else "neutral"
    return Analysis(intent, sentiment, entities)
