"""
CyberMind AI web page.
Run:  python training\app.py
Then open the address it prints (http://127.0.0.1:7860) in your browser.

The login name and password are read from the .env file in the project folder:
    CYBERMIND_USER=...
    CYBERMIND_PASSWORD=...
"""
import json
import os
import sys
from datetime import datetime

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"   # don't send usage data to Gradio

import gradio as gr
from dotenv import load_dotenv

import cybermind_core as core
import guard

# ---------- Settings ----------
load_dotenv(core.ROOT / ".env")
USERNAME = os.getenv("CYBERMIND_USER", "").strip()
PASSWORD = os.getenv("CYBERMIND_PASSWORD", "").strip()
MAX_QUESTION_CHARS = 1500                         # longer messages are refused
LOG_FILE = core.ROOT / "outputs" / "chat_log.jsonl"

if not USERNAME or len(PASSWORD) < 12:
    sys.exit(
        "Login not set up. Create a .env file in the project folder with\n"
        "CYBERMIND_USER=yourname\nCYBERMIND_PASSWORD=a-password-of-at-least-12-characters"
    )

TITLE = "CyberMind AI"
DESCRIPTION = "A cybersecurity research assistant."
EXAMPLES = [
    "What is broken access control and how can it be prevented?",
    "What are the phases of a penetration test?",
    "Explain software supply chain failures in simple terms.",
]

CSS = """
.gradio-container { max-width: 860px !important; margin: auto; }
footer { display: none !important; }
"""


def log_question(request, question, answer):
    """Save each question to outputs/chat_log.jsonl so misuse can be spotted later."""
    try:
        LOG_FILE.parent.mkdir(exist_ok=True)
        entry = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "user": getattr(request, "username", None),
            "ip": getattr(getattr(request, "client", None), "host", None),
            "question": question[:MAX_QUESTION_CHARS],
            "refused": answer.strip() == guard.REFUSAL,
            "answer_chars": len(answer),
        }
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass   # logging must never break the chat


def respond(message, history, request: gr.Request):
    if len(message) > MAX_QUESTION_CHARS:
        answer = f"Your message is too long. Please keep questions under {MAX_QUESTION_CHARS} characters."
        log_question(request, message, answer)
        yield answer
        return

    answer = ""
    # Sources are used behind the scenes only; they are never shown on the page
    for answer, _passages in core.stream_answer(message, history):
        yield answer
    log_question(request, message, answer)


demo = gr.ChatInterface(
    fn=respond,
    title=TITLE,
    description=DESCRIPTION,
    examples=EXAMPLES,
    chatbot=gr.Chatbot(
        height=560,
        placeholder="Ask a cybersecurity question to get started.",
        buttons=["copy"],
    ),
    textbox=gr.Textbox(
        placeholder="Ask about a vulnerability, a control, or a testing method...",
        max_length=MAX_QUESTION_CHARS,
        scale=7,
    ),
    concurrency_limit=1,        # one question at a time on the GPU
    analytics_enabled=False,
)

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",   # only reachable from this laptop for now
        server_port=7860,
        auth=(USERNAME, PASSWORD),
        auth_message="CyberMind AI: please sign in.",
        theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"),
        css=CSS,
        footer_links=[],
    )
