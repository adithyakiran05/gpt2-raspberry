import torch
import numpy as np

def quantize_1_58(w):
    """
    Quantizes a PyTorch tensor to 1.58 bit (-1, 0, 1).
    w: shape (out_features, in_features)
    Returns:
        w_q: int8 numpy array of shape (out_features, in_features)
        gamma: float32 scaling factor
    """
    gamma = w.abs().mean().item()
    if gamma == 0:
        return np.zeros_like(w.cpu().numpy(), dtype=np.int8), 1.0
        
    w_scaled = w / gamma
    w_quant = torch.round(w_scaled).clamp(-1, 1)
    
    return w_quant.detach().cpu().numpy().astype(np.int8), float(gamma)

def quantize_state_dict(in_pt="gpt2_fp32.pt", out_pt="gpt2_1.58b.pt"):
    print(f"Loading {in_pt}...")
    state_dict = torch.load(in_pt, weights_only=True)
    quantized_dict = {}
    
    print("Quantizing weights...")
    for key, tensor in state_dict.items():
        # Quantize only standard linear/conv weights
        # Note: GPT-2 uses Conv1D, so weights are (in_features, out_features)
        # We'll quantize them and store them as numpy arrays in the dict to save space.
        
        # In GPT-2, attention and mlp weights end in .weight and are 2D. 
        # Embeddings are also 2D (.wte.weight, .wpe.weight).
        # We DO NOT want to quantize embeddings.
        if "weight" in key and len(tensor.shape) == 2 and "wte" not in key and "wpe" not in key:
            print(f"  Quantizing {key}...")
            # We transpose them to (out, in) here so the C++ engine has an easier time later,
            # or we can leave that to the export script. Let's transpose here.
            tensor_t = tensor.T
            w_q, gamma = quantize_1_58(tensor_t)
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
