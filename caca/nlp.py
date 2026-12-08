"""Explicit memory rules and optional trained NLP diagnostics."""
import re
import os
import math
from dataclasses import dataclass
from .model_config import revision_kwargs

# Conservative extraction: only complete first-person statements, not arbitrary NER.
PATTERNS = {
    "name": r"(?:my name is|call me)\s+([\w'-]+(?: [\w'-]+){0,2})",
    "favourite_colour": r"my favou?rite colou?r is\s+([\w -]{1,40})",
    "location": r"i (?:(?:now )?live in|moved to)\s+([\w -]{1,60})",
    "pet_name": r"my (?:dog|cat|pet) is (?:called|named)\s+([\w'-]+)",
    "preference": r"(?:now )?i (?:now )?prefer\s+([\w -]{1,60})",
    "reading_genre": r"i enjoy reading\s+([\w -]{1,60})",
}
# Full-utterance patterns prevent unrelated questions from being hijacked by recall.
QUERIES = [
    ("pet_name", r"(?:what is|what's|do you remember) my (?:dog|cat|pet)(?:'s|’s) name"),
    ("name", r"(?:what is|what's|do you remember|can you tell me) my name|what name did i (?:tell|give) you"),
    ("favourite_colour", r"(?:what is|what's|do you remember) my (?:favou?rite )?colou?r"),
    ("location", r"where do i live(?: now)?|(?:which|what) city did i say i live in|(?:what is|what's|do you remember) my location"),
    ("preference", r"(?:what|which)(?: [a-z]+){0,3} do i prefer(?: now)?|(?:what is|what's|do you remember) my (?:current )?preference"),
    ("reading_genre", r"(?:what|which) genre (?:did i say i|do i) (?:enjoy|like)(?: reading)?"),
]
NEGATIVE = {"sad", "upset", "frustrated", "angry", "worried", "unhappy", "terrible", "disappointed"}
POSITIVE = {"happy", "excited", "great", "wonderful", "delighted", "excellent"}

@dataclass(frozen=True)
class Analysis:
    intent: str
    sentiment: str
    entities: dict[str, str]
    recall_field: str | None = None
    forget_fields: tuple[str, ...] = ()


def analyse(message: str) -> Analysis:
    text = message.casefold().strip()
    words = set(re.findall(r"[a-z]+", text))
    entities = {}
    forget = re.fullmatch(r"(?:please )?forget (?:my )?(name|favou?rite colou?r|location|pet(?:'s|’s) name|preference|reading genre|everything)[.!]?", text)
    if forget:
        key = forget.group(1)
        fields = tuple(PATTERNS) if key == "everything" else ({"name":"name","location":"location","preference":"preference","reading genre":"reading_genre"}.get(key) or ("pet_name" if key.startswith("pet") else "favourite_colour"),)
        return Analysis("forget", "neutral", {}, forget_fields=fields)
    question = text.endswith("?") or text.startswith(("what ", "which ", "where ", "do you remember ", "can you tell me "))
    recall = next((key for key, pattern in QUERIES if re.fullmatch(pattern, text.rstrip(" ?.!"))), None)
    if not recall:
        # A question at the end must not cause an earlier explicit statement to be lost.
        for match in re.finditer(r"([^.!?;]+)([.!?;]|$)", message):
            sentence, punctuation = match.group(1).strip(), match.group(2)
            if punctuation == "?" or (not punctuation and question):
                continue
            clause = re.sub(r"^(?:actually|correction|sorry),?\s+", "", sentence, flags=re.I)
            if re.search(r"\b(?:not|never|no longer|used to)\b", clause, re.I):
                continue
            for key, pattern in PATTERNS.items():
                found = re.fullmatch(pattern, clause, re.I)
                if found:
                    entities[key] = found.group(1).strip()
    if recall:
        intent = "recall"
    elif entities and not question:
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


def selective_label(labels: list[str], scores: list[float], *, threshold: float = 0.65, margin: float = 0.15) -> dict:
    """Abstain on weak or ambiguous scores; these are not calibrated probabilities."""
    if not labels or len(labels) != len(scores) or len(set(labels)) != len(labels) or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores) or not (0 <= threshold <= 1 and 0 <= margin <= 1):
        raise ValueError("Invalid label scores")
    ranked = sorted(zip(labels, scores), key=lambda item: item[1], reverse=True)
    label, score = ranked[0]
    gap = score - ranked[1][1] if len(ranked) > 1 else score
    accepted = score >= threshold and gap >= margin
    return {"label": label.lower() if accepted else "uncertain", "candidate": label.lower(),
            "score": round(float(score), 3), "margin": round(float(gap), 3), "accepted": accepted,
            "scores": [{"label": str(name).lower(), "score": round(float(value), 3)} for name, value in ranked]}


class TrainedDiagnostics:
    """Pretrained sentiment, zero-shot intent and NER; never write NER spans to memory."""
    def __init__(self):
        self._pipelines = None
        self._act = None
        self._act_path = os.getenv("CACA_DIALOGUE_ACT_MODEL")

    def analyse(self, message: str) -> dict:
        if self._pipelines is None:
            from transformers import pipeline
            self._pipelines = (
                pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest", **revision_kwargs("cardiffnlp/twitter-roberta-base-sentiment-latest"), device=-1),
                None if self._act_path else pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli", **revision_kwargs("typeform/distilbert-base-uncased-mnli"), device=-1),
                pipeline("token-classification", model="dslim/bert-base-NER", **revision_kwargs("dslim/bert-base-NER"), aggregation_strategy=os.getenv("CACA_NER_AGGREGATION", "average"), device=-1),
            )
        sentiment, intent, ner = self._pipelines
        sentiments = sentiment(message, truncation=True, max_length=512, top_k=None)
        labels = ["greeting", "farewell", "question", "request", "complaint", "personal information", "other"]
        if self._act_path and self._act is None:
            from .dialogue_act import DialogueActClassifier
            self._act = DialogueActClassifier(self._act_path)
        if self._act is not None:
            act = self._act.analyse(message)
        else:
            i = intent(message, labels, hypothesis_template="The speaker is expressing a {}.")
            act = {**selective_label(i["labels"], i["scores"]), "source": "zero-shot-intent"}
        entities = [{"text": message[int(e["start"]):int(e["end"])], "label": e["entity_group"], "score": round(float(e["score"]), 3)}
                    for e in ner(message) if e["entity_group"] != "PER" or float(e["score"]) >= float(os.getenv("CACA_NER_PERSON_THRESHOLD", "0"))]
        return {"sentiment": selective_label([s["label"] for s in sentiments], [s["score"] for s in sentiments], threshold=float(os.getenv("CACA_SENTIMENT_THRESHOLD", "0.55")), margin=float(os.getenv("CACA_SENTIMENT_MARGIN", "0.10"))),
                "intent": act,
                "named_entities": entities}
