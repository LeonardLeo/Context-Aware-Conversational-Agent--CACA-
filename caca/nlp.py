"""Explicit memory rules and optional trained NLP diagnostics."""
import re
from dataclasses import dataclass

# Conservative extraction: only complete first-person statements, not arbitrary NER.
PATTERNS = {
    "name": r"(?:my name is|call me)\s+([\w'-]+(?: [\w'-]+){0,2})",
    "favourite_colour": r"my favou?rite colou?r is\s+([\w -]{1,40})",
    "location": r"i live in\s+([\w -]{1,60})",
    "pet_name": r"my (?:dog|cat|pet) is (?:called|named)\s+([\w'-]+)",
    "preference": r"(?:now )?i prefer\s+([\w -]{1,60})",
    "reading_genre": r"i enjoy reading\s+([\w -]{1,60})",
}
QUERIES = [
    ("pet_name", r"\bmy (?:dog|cat|pet)(?:'s|’s) name\b"),
    ("name", r"\bmy name\b"),
    ("favourite_colour", r"\bmy (?:favou?rite )?colou?r\b"),
    ("location", r"\b(?:where do i live|(?:which|what) city did i say i live in)\b"),
    ("preference", r"\b(?:what|which)\b.*\b(?:i prefer|my preference)\b"),
    ("reading_genre", r"\b(?:what|which) genre\b.*\b(?:i enjoy|i like)\b"),
]
NEGATIVE = {"sad", "upset", "frustrated", "angry", "worried", "unhappy", "terrible", "disappointed"}
POSITIVE = {"happy", "excited", "great", "wonderful", "delighted", "excellent"}

@dataclass(frozen=True)
class Analysis:
    intent: str
    sentiment: str
    entities: dict[str, str]
    recall_field: str | None = None


def analyse(message: str) -> Analysis:
    text = message.casefold().strip()
    words = set(re.findall(r"[a-z]+", text))
    entities = {}
    question = text.endswith("?") or text.startswith(("what ", "which ", "where ", "do you remember "))
    recall = next((key for key, pattern in QUERIES if question and re.search(pattern, text)), None)
    if not question:
        for sentence in re.split(r"[.!?;]", message):
            for key, pattern in PATTERNS.items():
                match = re.fullmatch(pattern, sentence.strip(), re.I)
                if match:
                    entities[key] = match.group(1).strip()
    if recall:
        intent = "recall"
    elif entities:
        intent = "remember"
    elif text.rstrip("!. ") in {"hello", "hi", "hey", "good morning", "good evening"}:
        intent = "greeting"
    elif text.rstrip("!. ") in {"bye", "goodbye", "see you"}:
        intent = "farewell"
    elif text.startswith(("can you ", "could you ", "please ")):
        intent = "request"
    elif question:
        intent = "question"
    else:
        intent = "unknown"
    # A small local negation window; not a full sentiment classifier.
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", text)
    score = 0
    for i, word in enumerate(tokens):
        polarity = int(word in POSITIVE) - int(word in NEGATIVE)
        if set(tokens[max(0, i-3):i]) & {"not", "never", "no", "don't", "isn't", "wasn't"}:
            polarity = -polarity
        score += polarity
    return Analysis(intent, "positive" if score > 0 else "negative" if score < 0 else "neutral", entities, recall)


class TrainedDiagnostics:
    """Pretrained sentiment, zero-shot intent and NER; never write NER spans to memory."""
    def __init__(self):
        self._pipelines = None

    def analyse(self, message: str) -> dict:
        if self._pipelines is None:
            from transformers import pipeline
            self._pipelines = (
                pipeline("sentiment-analysis", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english", device=-1),
                pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli", device=-1),
                pipeline("token-classification", model="dslim/bert-base-NER", aggregation_strategy="simple", device=-1),
            )
        sentiment, intent, ner = self._pipelines
        s = sentiment(message, truncation=True)[0]
        labels = ["greeting", "farewell", "question", "request", "complaint", "personal information", "other"]
        i = intent(message, labels)
        entities = [{"text": message[int(e["start"]):int(e["end"])], "label": e["entity_group"], "score": round(float(e["score"]), 3)}
                    for e in ner(message)]
        return {"sentiment": {"label": s["label"].lower(), "score": round(float(s["score"]), 3)},
                "intent": {"label": i["labels"][0], "score": round(float(i["scores"][0]), 3)},
                "named_entities": entities}
