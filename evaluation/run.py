"""Small deterministic smoke benchmark, not a general NLP quality estimate."""
import json
from caca.agent import Agent
from caca.nlp import analyse

CASES = [
    ("Good morning", "greeting", "neutral"),
    ("Goodbye!", "farewell", "neutral"),
    ("Could you help?", "request", "neutral"),
    ("Where is the station?", "question", "neutral"),
    ("I feel frustrated", "unknown", "negative"),
    ("I am delighted", "unknown", "positive"),
    ("My name is Sam.", "remember", "neutral"),
    ("What is my name?", "recall", "neutral"),
]

def main():
    rows = []
    for message, intent, sentiment in CASES:
        result = analyse(message)
        rows.append({"message": message, "expected_intent": intent, "intent": result.intent,
                     "expected_sentiment": sentiment, "sentiment": result.sentiment})
    a = Agent()
    sid = a.chat("My name is Sam.")["conversation_id"]
    a.chat("Hello!", sid)
    recall = a.chat("What is my name?", sid)["response"] == "Your name is Sam."
    isolation = "haven't" in a.chat("What is my name?")["response"]
    report = {"scope": "Hand-authored baseline smoke cases; not an independent benchmark",
              "cases": rows, "intent_matches": sum(r["intent"] == r["expected_intent"] for r in rows),
              "sentiment_matches": sum(r["sentiment"] == r["expected_sentiment"] for r in rows),
              "case_count": len(rows), "multi_turn_recall": recall, "session_isolation": isolation}
    print(json.dumps(report, indent=2))
    if not (recall and isolation and report["intent_matches"] == report["sentiment_matches"] == len(rows)):
        raise SystemExit(1)

if __name__ == "__main__":
    main()
