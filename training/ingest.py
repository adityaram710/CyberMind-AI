from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # C:\AI-Projects\CyberMind-AI
DATA_DIR = ROOT / "dataset"
DB_DIR = ROOT / "vectordb"
MODELS_DIR = ROOT / "models"
EMBED_MODEL = "Snowflake/snowflake-arctic-embed-l-v2.0"
COLLECTION = "cybermind"

CHUNK_SIZE = 1200      # characters per passage
CHUNK_OVERLAP = 200    # characters shared between neighbouring passages


def read_file(path):
    """Return a list of (text, page_number) pairs. page_number is 0 for non-PDFs."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return [(page.extract_text() or "", i + 1) for i, page in enumerate(reader.pages)]
    return [(path.read_text(encoding="utf-8", errors="ignore"), 0)]


def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into passages of about `size` characters, breaking at paragraph ends where possible."""
    text = text.replace("\r\n", "\n").strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            for sep in ("\n\n", "\n", ". "):
                cut = text.rfind(sep, start + size // 2, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        chunk = text[start:end].strip()
        if len(chunk) > 50:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def collect_passages():
    files = sorted(p for p in DATA_DIR.rglob("*") if p.suffix.lower() in (".md", ".txt", ".pdf"))
    ids, docs, metas = [], [], []
    for path in files:
        rel = str(path.relative_to(DATA_DIR))
        count = 0
        for text, page in read_file(path):
            for chunk in split_text(text):
                ids.append(f"{rel}::{page}::{count}")
                docs.append(chunk)
                metas.append({"source": rel, "page": page})
                count += 1
        print(f"  {rel}: {count} passages")
    return files, ids, docs, metas


def main():
    import torch
    import chromadb
    from chromadb.config import Settings
    from sentence_transformers import SentenceTransformer

    print(f"Reading documents from {DATA_DIR} ...")
    files, ids, docs, metas = collect_passages()
    if not docs:
        print("No .md, .txt or .pdf files found in the dataset folder.")
        return

    print("\nLoading embedding model ...")
    # Load on the CPU first, halve it, then move to the GPU (keeps GPU memory low)
    model = SentenceTransformer(EMBED_MODEL, device="cpu", cache_folder=str(MODELS_DIR))
    model = model.to(torch.bfloat16).to("cuda")
    model.max_seq_length = 1024

    print(f"Creating embeddings for {len(docs)} passages ...")
    embeddings = model.encode(docs, batch_size=8, normalize_embeddings=True, show_progress_bar=True)

    print("Saving to the search database ...")
    client = chromadb.PersistentClient(path=str(DB_DIR), settings=Settings(anonymized_telemetry=False))
    try:
        client.delete_collection(COLLECTION)   # start fresh each run
    except Exception:
        pass
    collection = client.create_collection(COLLECTION)
    for i in range(0, len(docs), 500):
        collection.add(
            ids=ids[i:i + 500],
            documents=docs[i:i + 500],
            embeddings=embeddings[i:i + 500].tolist(),
            metadatas=metas[i:i + 500],
        )

    print(f"\nDone. {len(files)} files, {collection.count()} passages stored in {DB_DIR}")
    print(f"Peak GPU memory used: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")


if __name__ == "__main__":
    main()