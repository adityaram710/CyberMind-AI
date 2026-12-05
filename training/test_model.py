import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "Qwen/Qwen3-4B-Instruct-2507"

# Load the model in 4-bit so it fits in 6 GB of GPU memory
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

print("Loading model... (first run downloads about 8 GB)")
tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir="models")
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    cache_dir="models",
    use_kernels=False,
)

question = "Explain what a SQL injection vulnerability is in 3 sentences."
messages = [{"role": "user", "content": question}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
).to(model.device)

print("Generating answer...")
output = model.generate(**inputs, max_new_tokens=200)
answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

print("\nQuestion:", question)
print("Answer:", answer)
print(f"\nPeak GPU memory used: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")