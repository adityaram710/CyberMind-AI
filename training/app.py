"""
CyberMind AI web page.
Run:  python training\app.py
Then open the address it prints (http://127.0.0.1:7860) in your browser.
"""
import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"   # don't send usage data to Gradio

import gradio as gr
import cybermind_core as core

TITLE = "CyberMind AI"
DESCRIPTION = "A cybersecurity research assistant."
EXAMPLES = [
    "What is broken access control and how can it be prevented?",
    "What are the phases of a penetration test according to NIST?",
    "Explain software supply chain failures in simple terms.",
]

CSS = """
.gradio-container { max-width: 860px !important; margin: auto; }
footer { display: none !important; }
"""


def respond(message, history):
    # Sources are used behind the scenes only; they are never shown on the page
    for answer, _passages in core.stream_answer(message, history):
        yield answer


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
    textbox=gr.Textbox(placeholder="Ask about a vulnerability, a control, or a testing method...", scale=7),
    concurrency_limit=1,        # one question at a time on the GPU
    analytics_enabled=False,
)

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",   # only reachable from this laptop for now
        server_port=7860,
        theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"),
        css=CSS,
    )
