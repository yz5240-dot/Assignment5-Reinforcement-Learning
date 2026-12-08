from pathlib import Path
import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import load_file
from threading import Lock

root=Path(__file__).resolve().parent
ck=root/"checkpoints"
base="openai-community/gpt2"
tokenizer=AutoTokenizer.from_pretrained(ck/"tokenizer")
model=AutoModelForCausalLM.from_pretrained(ck/"full_model" if (ck/"full_model").exists() else base)
if not (ck/"full_model").exists():
    delta=load_file(str(ck/"rl_delta.safetensors"))
    parameters=dict(model.named_parameters())
    with torch.no_grad():
        for key,value in delta.items(): parameters[key].copy_(value)
model.eval()
lock=Lock()
app=FastAPI(title="Assignment 5 - RL Text Generation")
class Request(BaseModel):
    start_word: str=Field(min_length=1,max_length=500)
    length: int=Field(default=48,ge=1,le=96)
@app.get("/")
def home(): return {"assignment":5,"docs":"/docs"}
@app.get("/health")
def health(): return {"status":"ok","model":"GPT-2 RL"}
@app.post("/generate_with_llm")
@app.post("/generate")
def generate(request:Request):
    x=tokenizer("Question: "+request.start_word.strip()+"\n",return_tensors="pt",truncation=True,max_length=160)
    with lock, torch.inference_mode():
        out=model.generate(**x,max_new_tokens=request.length,do_sample=False,pad_token_id=tokenizer.eos_token_id)
    text=tokenizer.decode(out[0,x.input_ids.shape[1]:],skip_special_tokens=True).strip()
    return {"generated_text":text,"format_ok":text.startswith("Answer:") and text.endswith(".") and len(text[len("Answer:"):].split())>=3}
