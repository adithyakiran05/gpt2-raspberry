import struct
import numpy as np

def load_vocab(path, vocab_size):
    vocab = {}
    with open(path, "rb") as f:
        for i in range(vocab_size):
            len_b = f.read(4)
            if not len_b:
                break
            length = struct.unpack("<I", len_b)[0]
            b = f.read(length)
            vocab[i] = b.decode('utf-8', errors='replace')
    return vocab

class QuantizedLinear:
    def __init__(self):
        self.gamma = None
        self.q_weight = None
        self.bias = None

class FP32Linear:
    def __init__(self):
        self.weight = None
        self.bias = None

def layer_norm(x, weight, bias):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return weight * (x - mean) / np.sqrt(var + 1e-5) + bias

def linear_quantized(x, q: QuantizedLinear):
    # w_q shape is (out_features, in_features)
    # x shape is (in_features)
    # y = x @ W^T + b => np.dot(W, x) + b
    # w_q is stored as int8, we do matrix multiplication
    return (q.q_weight.astype(np.float32) @ x) * q.gamma + q.bias

def read_fp32(f, size):
    data = f.read(size * 4)
    return np.frombuffer(data, dtype=np.float32).copy()

def read_quant(f, in_features, out_features):
    q = QuantizedLinear()
    data = f.read(4)
    q.gamma = struct.unpack("<f", data)[0]
    data = f.read(in_features * out_features)
    q.q_weight = np.frombuffer(data, dtype=np.int8).reshape(out_features, in_features).copy()
    return q

def load_model(path):
    print("Loading model...")
    with open(path, "rb") as f:
        header = f.read(256)
        magic, version, vocab_size, n_ctx, n_embd, n_head, n_layer = struct.unpack_from("<4siiiiii", header)
        
        model = {
            'n_embd': n_embd,
            'n_head': n_head,
            'n_layer': n_layer,
            'vocab_size': vocab_size
        }
        
        model['wte'] = read_fp32(f, vocab_size * n_embd).reshape(vocab_size, n_embd)
        model['wpe'] = read_fp32(f, n_ctx * n_embd).reshape(n_ctx, n_embd)
        
        blocks = []
        for i in range(n_layer):
            b = {}
            b['ln_1'] = FP32Linear()
            b['ln_1'].weight = read_fp32(f, n_embd)
            b['ln_1'].bias = read_fp32(f, n_embd)
            
            b['c_attn'] = read_quant(f, n_embd, 3 * n_embd)
            b['c_attn'].bias = read_fp32(f, 3 * n_embd)
            
            b['c_proj'] = read_quant(f, n_embd, n_embd)
            b['c_proj'].bias = read_fp32(f, n_embd)
            
            b['ln_2'] = FP32Linear()
            b['ln_2'].weight = read_fp32(f, n_embd)
            b['ln_2'].bias = read_fp32(f, n_embd)
            
            b['c_fc'] = read_quant(f, n_embd, 4 * n_embd)
            b['c_fc'].bias = read_fp32(f, 4 * n_embd)
            
            b['c_proj_mlp'] = read_quant(f, 4 * n_embd, n_embd)
            b['c_proj_mlp'].bias = read_fp32(f, n_embd)
            
            blocks.append(b)
            
        model['blocks'] = blocks
        
        model['ln_f'] = FP32Linear()
        model['ln_f'].weight = read_fp32(f, n_embd)
        model['ln_f'].bias = read_fp32(f, n_embd)
        
    return model

def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))

def softmax(x):
    x_max = np.max(x)
    e_x = np.exp(x - x_max)
    return e_x / np.sum(e_x)

def forward_gpt2(model, tokens):
    seq_len = len(tokens)
    n_embd = model['n_embd']
    n_head = model['n_head']
    head_size = n_embd // n_head
    
    x = np.zeros((seq_len, n_embd), dtype=np.float32)
    for t, tok in enumerate(tokens):
        x[t] = model['wte'][tok] + model['wpe'][t]
        
    for l in range(model['n_layer']):
        b = model['blocks'][l]
        
        qkv = np.zeros((seq_len, 3 * n_embd), dtype=np.float32)
        for t in range(seq_len):
            x_norm = layer_norm(x[t], b['ln_1'].weight, b['ln_1'].bias)
            qkv[t] = linear_quantized(x_norm, b['c_attn'])
            
        q = qkv[:, :n_embd]
        k = qkv[:, n_embd:2*n_embd]
        v = qkv[:, 2*n_embd:]
        
        t = seq_len - 1
        att_out = np.zeros(n_embd, dtype=np.float32)
        for h in range(n_head):
            q_head = q[t, h*head_size:(h+1)*head_size]
            att = np.zeros(seq_len, dtype=np.float32)
            for t2 in range(seq_len):
                k_head = k[t2, h*head_size:(h+1)*head_size]
                att[t2] = np.dot(q_head, k_head) / np.sqrt(head_size)
                
            att = softmax(att)
            
            out_head = np.zeros(head_size, dtype=np.float32)
            for t2 in range(seq_len):
                v_head = v[t2, h*head_size:(h+1)*head_size]
                out_head += att[t2] * v_head
                
            att_out[h*head_size:(h+1)*head_size] = out_head
            
        c_proj_out = linear_quantized(att_out, b['c_proj'])
        x[t] += c_proj_out
        
        x_norm = layer_norm(x[t], b['ln_2'].weight, b['ln_2'].bias)
        mlp_hidden = linear_quantized(x_norm, b['c_fc'])
        mlp_hidden = gelu(mlp_hidden)
        mlp_out = linear_quantized(mlp_hidden, b['c_proj_mlp'])
        x[t] += mlp_out
        
    x_final = layer_norm(x[-1], model['ln_f'].weight, model['ln_f'].bias)
    logits = np.dot(model['wte'], x_final)
    return logits

def sample(logits, temperature=0.7):
    if temperature == 0:
        return np.argmax(logits)
    logits = logits / temperature
    probs = softmax(logits)
    return np.random.choice(len(probs), p=probs)

if __name__ == "__main__":
    np.random.seed(42)
    model = load_model("gpt2_1.58b.bin")
    vocab = load_vocab("vocab.txt", model['vocab_size'])
    
    tokens = [464, 3037, 286] # "The history of"
    print("Prompt: ", "".join([vocab[t] for t in tokens]))
    print("---")
    
    for _ in range(15):
        logits = forward_gpt2(model, tokens)
        next_tok = sample(logits, 0.7)
        tokens.append(next_tok)
        print(vocab[next_tok], end="", flush=True)
    print()
