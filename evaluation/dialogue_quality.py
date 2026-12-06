"""Paired, deterministic dialogue probe; reports verbatim outputs, not a population accuracy estimate."""
import json
import re
import time
from caca.generation import DialoGPTGenerator, InstructionGenerator
import argparse

CASES = [
    ("specific_genre", ["I enjoy reading science fiction.", "That sounds interesting."], "What genre did I say I enjoy?", ["science fiction", "sci-fi"]),
    ("changed_preference", ["I used to prefer tea.", "I see.", "Now I prefer coffee.", "Got it."], "Which drink do I prefer now?", ["coffee"]),
    ("named_reference", ["My dog is called Milo.", "That's a nice name."], "What is my dog's name?", ["milo"]),
    ("location_reference", ["I live in Bristol.", "That's a lovely city."], "Which city did I say I live in?", ["bristol"]),
    ("negation", ["I do not like football. I prefer tennis.", "Understood."], "Which sport do I prefer?", ["tennis"]),
    ("planning_constraint", ["I have only twenty minutes for lunch.", "Okay."], "Suggest a lunch activity that fits my time.", []),
    ("empathy", [], "I feel disappointed because my interview went badly.", []),
    ("direct_question", [], "What are two ways to improve my Python programming skills?", []),
    ("clarification", [], "Can you help me fix it?", []),
    ("topic_switch", ["We were discussing films.", "Yes.", "Let's talk about cooking instead.", "Sure."], "Suggest something easy to cook.", []),
    ("follow_up", ["I am learning Python.", "Great!", "I have already learned loops.", "Nice work."], "What should I learn next?", []),
    ("repetition", [], "I enjoy reading science fiction.", []),
]

def normalized(s):
    return " ".join(re.findall(r"\w+", s.casefold()))

def run(backend='qwen'):
    generator = InstructionGenerator() if backend == 'qwen' else DialoGPTGenerator()
    start = time.perf_counter()
    generator.respond([], "Hello.")
    warmup = time.perf_counter() - start
    rows = []
    for key, history, prompt, targets in CASES:
        start = time.perf_counter()
        response = generator.respond(history, prompt)
        elapsed = time.perf_counter() - start
        ablated = generator.respond([], prompt) if history else None
        rows.append({
            "id": key, "history": history, "prompt": prompt, "response": response,
            "without_context": ablated, "latency_seconds": round(elapsed, 3),
            "exact_echo": normalized(response) == normalized(prompt),
            "nonempty": bool(response.strip()),
            "target_match": any(t in response.casefold() for t in targets) if targets else None,
            "target_match_without_context": any(t in ablated.casefold() for t in targets) if targets and ablated is not None else None,
        })
    report = {"model": generator.model_id, "warmup_seconds": round(warmup, 3),
              "scope": "12 hand-authored diagnostic prompts. Target matches are lexical proxies, not semantic correctness.",
              "rows": rows}
    print(json.dumps(report, indent=2))
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['qwen', 'dialogpt'], default='qwen')
    run(parser.parse_args().backend)
