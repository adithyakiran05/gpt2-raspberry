import torch
import numpy as np

def quantize_4bit(w):
    """
    Quantizes a PyTorch tensor to 4-bit (-7 to 7).
    w: shape (out_features, in_features)
    Returns:
        w_q: int8 numpy array of shape (out_features, in_features) containing values -7 to 7
        gamma: float32 scaling factor
    """
    max_val = w.abs().max().item()
    if max_val == 0:
        return np.zeros_like(w.cpu().numpy(), dtype=np.int8), 1.0
        
    scale = max_val / 7.0
    w_scaled = w / scale
    w_quant = torch.round(w_scaled).clamp(-7, 7)
    
    return w_quant.detach().cpu().numpy().astype(np.int8), float(scale)

def quantize_state_dict(in_pt="gpt2_fp32.pt", out_pt="gpt2_4b.pt"):
    print(f"Loading {in_pt}...")
    state_dict = torch.load(in_pt, weights_only=True)
    quantized_dict = {}
    
    print("Quantizing weights...")
    for key, tensor in state_dict.items():
        if "weight" in key and len(tensor.shape) == 2 and "wte" not in key and "wpe" not in key:
            print(f"  Quantizing {key}...")
            tensor_t = tensor.T
            w_q, gamma = quantize_4bit(tensor_t)
            quantized_dict[key + "_q"] = w_q
            quantized_dict[key + "_gamma"] = gamma
        else:
            print(f"  Keeping {key} in FP32...")
            quantized_dict[key] = tensor.detach().cpu().numpy().astype(np.float32)
            
    print(f"Saving quantized dict to {out_pt}...")
    torch.save(quantized_dict, out_pt)
    print("Quantization complete!")

if __name__ == "__main__":
    quantize_state_dict()
