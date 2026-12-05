# CyberMind AI

A private cybersecurity research assistant that runs on your own computer.

Ask it about vulnerabilities, security controls and testing methods. It searches your own library of security documents, then writes a clear answer using a small local language model. Nothing is sent to an outside AI service.

## How it works

1. **Search.** Your documents are split into short passages and stored in a local search database. When you ask a question, an embedding model finds the passages closest in meaning.
2. **Answer.** Those passages and your question go to a local language model, which writes the answer.
3. **Rules.** A system prompt sets the assistant's behaviour, including protections against prompt injection and requests to reveal its instructions or its document library.

| Part | Model / tool |
|---|---|
| Language model | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), loaded in 4-bit |
| Embedding model | [Snowflake/snowflake-arctic-embed-l-v2.0](https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0) |
| Search database | ChromaDB (local, telemetry off) |
| Web interface | Gradio |

## Requirements

- Windows 10/11 (Linux should also work)
- NVIDIA GPU with at least 6 GB of memory
- Python 3.12
- About 15 GB of free disk space for the models

## Setup

```powershell
# 1. Create and activate a virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install the libraries (the extra index provides PyTorch with GPU support)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130

# 3. Create the folders that are not stored in this repository
New-Item -ItemType Directory -Force -Path dataset, models

# 4. Create your own rules file from the example
Copy-Item config\system_prompt.example.txt config\system_prompt.txt
```

## Usage

1. **Add documents.** Put your own security documents (`.pdf`, `.md` or `.txt`) into the `dataset` folder. Subfolders are fine.
2. **Build the search database.** Run this again whenever you add or change documents.
   ```powershell
   python training\ingest.py
   ```
   The first run downloads the embedding model into `models`.
3. **Start the web page.**
   ```powershell
   python training\app.py
   ```
   Open http://127.0.0.1:7860 in your browser. The first run downloads the language model (about 8 GB).

To use it in the terminal instead, run `python training\ask.py`.

## Changing the assistant's behaviour

Edit `config\system_prompt.txt`. The web page reads it again for every question, so changes apply without a restart.

`config\system_prompt.txt` is not stored in this repository, so your own rules stay private. The repository only has `config\system_prompt.example.txt` as a starting point.

## Project structure

```
CyberMind-AI/
├── config/
│   └── system_prompt.example.txt   # starting point for your own rules file
├── training/
│   ├── app.py                # web page
│   ├── cybermind_core.py     # loads models, searches, writes answers
│   ├── ingest.py             # builds the search database from dataset/
│   ├── ask.py                # terminal version
│   ├── test_model.py         # checks the language model runs on the GPU
│   └── test_embeddings.py    # checks the embedding model
├── requirements.txt
└── README.md
```

Not stored in the repository: `.venv/`, `models/`, `vectordb/`, `dataset/` and `config/system_prompt.txt`. The scripts recreate the first three; you supply your own documents and rules.

## Security notes

- Retrieved document text is passed to the model as reference material and marked as not being instructions.
- Document names and page numbers are never sent to the model or shown on the page.
- The assistant explains attacks at a conceptual level for learning and defence, and declines to write working malware or exploit code.
- No language model is fully resistant to prompt injection or jailbreaks. Test it before sharing it with others.
- By default the web page is only reachable from your own computer.
