import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

print("Step 1: importing torch...")
import torch
print("Step 2: importing transformers...")
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
print("Step 3: building quant config...")
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)
print("Step 4: loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
print("Step 5: loading model (4-bit)... this is the likely crash point")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct",
    quantization_config=quant_config,
    device_map="auto",
)
print("Step 6: model loaded successfully!")
print(model.device)