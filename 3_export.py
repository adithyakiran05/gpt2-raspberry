import struct
import numpy as np
import torch
from transformers import GPT2Tokenizer
import os

def export_bin(in_pt="gpt2_4b.pt", out_bin="gpt2_4b.bin", tokenizer_dir="tokenizer", out_vocab="vocab.txt"):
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
        f.write(struct.pack("<f", gamma))
        
        w_q = state_dict[key + "_q"].flatten()
        # Pack two 4-bit integers (-8 to 7) into one uint8 byte
        # (val & 0x0F) extracts the lower 4 bits.
        # byte = (w0 & 0x0F) | ((w1 & 0x0F) << 4)
        assert len(w_q) % 2 == 0, "Weight length must be even to pack into bytes"
        
        # Reshape to (N/2, 2)
        w_q_pairs = w_q.reshape(-1, 2)
        w0 = w_q_pairs[:, 0].astype(np.uint8) & 0x0F
        w1 = w_q_pairs[:, 1].astype(np.uint8) & 0x0F
        packed = (w0 | (w1 << 4)).astype(np.uint8)
        
        f.write(packed.tobytes())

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
