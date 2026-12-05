import torch
from sentence_transformers import SentenceTransformer

print("Loading embedding model... (first run downloads about 1.1 GB)")
model = SentenceTransformer(
    "Snowflake/snowflake-arctic-embed-l-v2.0",
    device="cuda",
    cache_folder="models",
)
model = model.to(torch.bfloat16)  # halves memory use

docs = [
    "SQL injection happens when user input is placed directly into a database query, "
    "letting an attacker change the query and read or modify data.",
    "Cross-site scripting (XSS) lets an attacker run JavaScript in another user's browser "
    "by injecting it into a web page.",
    "Phishing emails trick people into revealing passwords by pretending to come from a trusted sender.",
]

question = "How can an attacker read data from a database through a login form?"

q = model.encode([question], prompt_name="query")
d = model.encode(docs)
scores = model.similarity(q, d)[0]

print("\nQuestion:", question)
for score, doc in sorted(zip(scores.tolist(), docs), reverse=True):
    print(f"  {score:.3f}  {doc[:60]}...")

print(f"\nPeak GPU memory used: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")