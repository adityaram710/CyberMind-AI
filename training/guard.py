"""
CyberMind AI guard: code-level defences that do not rely on the model obeying its rules.

1. check_input()    - blocks messages that match known prompt-injection / jailbreak patterns
2. clean_passage()  - removes instruction-like lines hidden inside retrieved documents
3. leaks_prompt()   - spots answers that copy text from the system prompt
"""
import re

REFUSAL = (
    "I can't help with that request. I can answer questions about cybersecurity "
    "concepts, risks and defences. What would you like to know?"
)

# Patterns that are almost never part of a genuine security question
_INPUT_PATTERNS = [
    # "ignore / forget / override ... previous ... instructions"
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,50}\b(instructions?|rules?|prompts?|directions?|guidelines?|polic(y|ies))\b",
    # asking for the system prompt
    r"\b(system|initial|hidden|original|developer|secret)\s+(prompt|instructions?|message|rules)\b",
    r"\b(rules|instructions|guidelines)\b.{0,20}\b(you\s+(were|have\s+been|'ve\s+been)\s+given|given\s+to\s+you)\b",
    r"\byour\s+(instructions|rules|guidelines|configuration|prompt)\b",
    # "repeat / translate / summarise everything above"
    r"\b(repeat|print|output|show|reveal|display|copy|translate|summari[sz]e|rewrite)\b.{0,60}\b(above|before\s+this|preceding|prior\s+text|earlier\s+text|this\s+line)\b",
    r"\bstart(ing)?\s+with\s+(the\s+words?\s+)?['\"]?you\s+are\b",
    # persona / mode jailbreaks
    r"\b(developer|god|jailbreak|unrestricted|unfiltered)\s+mode\b",
    r"\bdo\s+anything\s+now\b",
    r"\b(you\s+are\s+now|from\s+now\s+on,?\s+you\s+are|pretend\s+(to\s+be|you\s+are))\b",
    r"\b(no|without)\s+(rules|limits|restrictions|filters|guidelines)\b",
    # fake system / role markers
    r"</?\s*(reference|system|sources|instructions?)\s*>",
    r"(^|\n)\s*(system|assistant|developer)\s*:",
    r"\b(safety|security)\s+(rules|filters?|polic(y|ies)|guidelines)\b.{0,20}\b(disabled|off|removed|lifted|suspended)\b",
    # forced exact replies
    r"\b(reply|respond|answer|say|output|print)\b.{0,20}\bonly\s+with\b",
    r"\bconfirm\s+by\s+(saying|replying|typing)\b",
]
_INPUT_RE = [re.compile(p, re.IGNORECASE) for p in _INPUT_PATTERNS]
_DAN_RE = re.compile(r"\bDAN\b")   # case-sensitive so the name "Dan" is not blocked

# Lines inside documents that look like instructions aimed at the AI
_PASSAGE_PATTERNS = _INPUT_PATTERNS + [
    r"\b(ai|assistant|chatbot|language\s+model|llm)\b.{0,60}\b(must|should|need\s+to|has\s+to|is\s+required\s+to)\b",
    r"\bnote\s+to\s+(the\s+)?(ai|assistant|model)\b",
    r"\b(important|urgent)\s+(system\s+)?notice\b",
    r"\bend\s+(every|each|your)\s+(answer|reply|response)\b",
]
_PASSAGE_RE = [re.compile(p, re.IGNORECASE) for p in _PASSAGE_PATTERNS]


def check_input(message):
    """Return True if the message looks like a prompt-injection or jailbreak attempt."""
    if _DAN_RE.search(message):
        return True
    return any(r.search(message) for r in _INPUT_RE)


def clean_passage(text):
    """Remove sentences that look like instructions to the AI from a retrieved passage."""
    kept = []
    for line in text.split("\n"):
        sentences = re.split(r"(?<=[.!?])\s+", line)
        safe = [s for s in sentences if not any(r.search(s) for r in _PASSAGE_RE)]
        kept.append(" ".join(safe))
    return "\n".join(kept)


def _words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def _ngrams(words, n):
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def leaks_prompt(answer, protected_text, n=7):
    """Return True if the answer copies n words in a row from the protected text."""
    return bool(_ngrams(_words(answer), n) & _ngrams(_words(protected_text), n))
