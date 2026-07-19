import struct
import numpy as np
import torch
from transformers import GPT2Tokenizer
import os

def export_bin(in_pt="gpt2_1.58b.pt", out_bin="gpt2_1.58b.bin", tokenizer_dir="tokenizer", out_vocab="vocab.txt"):
    print(f"Loading {in_pt}...")
    state_dict = torch.load(in_pt, weights_only=False)
    tokenizer = GPT2Tokenizer.from_pretrained(tokenizer_dir)
    
    print("Exporting Vocabulary...")
    id_to_bytes = {}
    for i in range(tokenizer.vocab_size):
        text = tokenizer.decode([i])
        id_to_bytes[i] = text.encode('utf-8')
        
    with open(out_vocab, "wb") as f:
        for i in range(tokenizer.vocab_size):
            b = id_to_bytes.get(i, b"")
            f.write(struct.pack("<I", len(b)))
            f.write(b)
            
    print(f"Exporting Weights to {out_bin}...")
    f = open(out_bin, "wb")
    
    magic = b"GPT2"
    version = 1
    vocab_size = 50257
    n_ctx = 1024
    n_embd = 768
    n_head = 12
    n_layer = 12
    
    header = struct.pack("<4siiiiii", magic, version, vocab_size, n_ctx, n_embd, n_head, n_layer)
    header += b"\x00" * (256 - len(header))
    f.write(header)
    
    def write_fp32(key):
        data = state_dict[key].flatten()
        f.write(data.tobytes())
        
    def write_quant(key):
        gamma = state_dict[key + "_gamma"]
        w_q = state_dict[key + "_q"].flatten()
        f.write(struct.pack("<f", gamma))
        f.write(w_q.tobytes())

    # Write embeddings
    write_fp32("transformer.wte.weight")
    write_fp32("transformer.wpe.weight")
    
    # Write layers
    for i in range(n_layer):
        prefix = f"transformer.h.{i}."
        print(f"  Exporting Layer {i}...")
        
        write_fp32(prefix + "ln_1.weight")
        write_fp32(prefix + "ln_1.bias")
        
        write_quant(prefix + "attn.c_attn.weight")
        write_fp32(prefix + "attn.c_attn.bias")
        
        write_quant(prefix + "attn.c_proj.weight")
        write_fp32(prefix + "attn.c_proj.bias")
        
        write_fp32(prefix + "ln_2.weight")
        write_fp32(prefix + "ln_2.bias")
        
        write_quant(prefix + "mlp.c_fc.weight")
        write_fp32(prefix + "mlp.c_fc.bias")
        
        write_quant(prefix + "mlp.c_proj.weight")
        write_fp32(prefix + "mlp.c_proj.bias")
        
    write_fp32("transformer.ln_f.weight")
    write_fp32("transformer.ln_f.bias")
    
    f.close()
    
    new_size = os.path.getsize(out_bin) / (1024 * 1024)
    print(f"Export Complete! Final Binary Size: {new_size:.2f} MB")

if __name__ == "__main__":
    export_bin()
