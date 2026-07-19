import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import os

def download_and_save(model_id="gpt2", out_pt="gpt2_fp32.pt", out_tokenizer_dir="tokenizer"):
    print(f"Downloading {model_id}...")
    model = GPT2LMHeadModel.from_pretrained(model_id)
    tokenizer = GPT2Tokenizer.from_pretrained(model_id)
    
    print(f"Saving FP32 state_dict to {out_pt}...")
    torch.save(model.state_dict(), out_pt)
    
    print(f"Saving tokenizer to {out_tokenizer_dir}/...")
    if not os.path.exists(out_tokenizer_dir):
        os.makedirs(out_tokenizer_dir)
    tokenizer.save_pretrained(out_tokenizer_dir)
    
    print("Download and save complete!")

if __name__ == "__main__":
    download_and_save()
