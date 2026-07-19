#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <stdint.h>
#include <vector>
#include <string>

// --- Memory and Types ---
typedef struct {
    float gamma;
    int8_t* q_weight; // quantized weights -1, 0, 1
    float* bias;      // fp32 bias
} QuantizedLinear;

typedef struct {
    float* weight; // fp32
    float* bias;
} FP32Linear;

typedef struct {
    FP32Linear ln_1;
    QuantizedLinear c_attn;
    QuantizedLinear c_proj;
    FP32Linear ln_2;
    QuantizedLinear c_fc;
    QuantizedLinear c_proj_mlp;
} TransformerBlock;

typedef struct {
    int vocab_size;
    int n_ctx;
    int n_embd;
    int n_head;
    int n_layer;
    
    float* wte; // Token embeddings
    float* wpe; // Positional embeddings
    
    TransformerBlock* blocks;
    
    FP32Linear ln_f;
} GPT2Model;

// --- Tokenizer ---
std::vector<std::string> vocab;
void load_vocab(const char* path, int vocab_size) {
    FILE* f = fopen(path, "rb");
    if (!f) { printf("Failed to open %s\n", path); exit(1); }
    vocab.resize(vocab_size);
    for (int i = 0; i < vocab_size; i++) {
        uint32_t len;
        if(fread(&len, sizeof(uint32_t), 1, f) != 1) break;
        char* buf = (char*)malloc(len + 1);
        fread(buf, 1, len, f);
        buf[len] = '\0';
        vocab[i] = std::string(buf, len);
        free(buf);
    }
    fclose(f);
}

// --- Math Operations ---
void gelu(float* x, int size) {
    for (int i = 0; i < size; i++) {
        float val = x[i];
        x[i] = 0.5f * val * (1.0f + tanhf(sqrtf(2.0f / 3.141592653589793f) * (val + 0.044715f * val * val * val)));
    }
}

void softmax(float* x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

void layer_norm(float* out, float* x, float* weight, float* bias, int size) {
    float mean = 0.0f;
    for (int i = 0; i < size; i++) mean += x[i];
    mean /= size;
    
    float var = 0.0f;
    for (int i = 0; i < size; i++) {
        float diff = x[i] - mean;
        var += diff * diff;
    }
    var /= size;
    float inv_std = 1.0f / sqrtf(var + 1e-5f);
    
    for (int i = 0; i < size; i++) {
        out[i] = weight[i] * (x[i] - mean) * inv_std + bias[i];
    }
}

// 4-bit packed quantized matrix multiplication
// y = x * W^T + b
void linear_quantized(float* y, float* x, QuantizedLinear* q, int in_features, int out_features) {
    for (int o = 0; o < out_features; o++) {
        float sum = 0.0f;
        uint8_t* w_row = (uint8_t*)q->q_weight + (o * in_features) / 2;
        for (int i = 0; i < in_features; i += 2) {
            uint8_t b = w_row[i / 2];
            
            int8_t w0 = b & 0x0F;
            if (w0 >= 8) w0 -= 16; // sign extend
            
            int8_t w1 = b >> 4;
            if (w1 >= 8) w1 -= 16;
            
            sum += x[i] * (float)w0;
            sum += x[i + 1] * (float)w1;
        }
        y[o] = sum * q->gamma + q->bias[o];
    }
}

// --- File I/O ---
void read_fp32(FILE* f, float** ptr, int size) {
    *ptr = (float*)malloc(size * sizeof(float));
    fread(*ptr, sizeof(float), size, f);
}

void read_quant(FILE* f, QuantizedLinear* q, int in_features, int out_features) {
    fread(&q->gamma, sizeof(float), 1, f);
    // 4-bit packing means we need half the bytes
    int num_bytes = (in_features * out_features) / 2;
    q->q_weight = (int8_t*)malloc(num_bytes);
    fread(q->q_weight, 1, num_bytes, f);
}

void load_model(const char* path, GPT2Model* model) {
    FILE* f = fopen(path, "rb");
    if (!f) { printf("Failed to open %s\n", path); exit(1); }
    
    char magic[4];
    fread(magic, 1, 4, f);
    if (strncmp(magic, "GPT2", 4) != 0) { printf("Invalid magic\n"); exit(1); }
    
    int version;
    fread(&version, sizeof(int), 1, f);
    fread(&model->vocab_size, sizeof(int), 1, f);
    fread(&model->n_ctx, sizeof(int), 1, f);
    fread(&model->n_embd, sizeof(int), 1, f);
    fread(&model->n_head, sizeof(int), 1, f);
    fread(&model->n_layer, sizeof(int), 1, f);
    
    fseek(f, 256, SEEK_SET); // skip header
    
    printf("Loading embeddings...\n");
    read_fp32(f, &model->wte, model->vocab_size * model->n_embd);
    read_fp32(f, &model->wpe, model->n_ctx * model->n_embd);
    
    model->blocks = (TransformerBlock*)malloc(model->n_layer * sizeof(TransformerBlock));
    for (int i = 0; i < model->n_layer; i++) {
        printf("Loading layer %d...\n", i);
        TransformerBlock* b = &model->blocks[i];
        
        read_fp32(f, &b->ln_1.weight, model->n_embd);
        read_fp32(f, &b->ln_1.bias, model->n_embd);
        read_quant(f, &b->c_attn, model->n_embd, 3 * model->n_embd);
        read_fp32(f, &b->c_attn.bias, 3 * model->n_embd);
        read_quant(f, &b->c_proj, model->n_embd, model->n_embd);
        read_fp32(f, &b->c_proj.bias, model->n_embd);
        read_fp32(f, &b->ln_2.weight, model->n_embd);
        read_fp32(f, &b->ln_2.bias, model->n_embd);
        read_quant(f, &b->c_fc, model->n_embd, 4 * model->n_embd);
        read_fp32(f, &b->c_fc.bias, 4 * model->n_embd);
        read_quant(f, &b->c_proj_mlp, 4 * model->n_embd, model->n_embd);
        read_fp32(f, &b->c_proj_mlp.bias, model->n_embd);
    }
    
    read_fp32(f, &model->ln_f.weight, model->n_embd);
    read_fp32(f, &model->ln_f.bias, model->n_embd);
    fclose(f);
}

// --- Inference ---
int sample(float* logits, int size, float temperature) {
    if (temperature == 0.0f) {
        int best = 0;
        for (int i = 1; i < size; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
    for (int i = 0; i < size; i++) logits[i] /= temperature;
    softmax(logits, size);
    float r = (float)rand() / (float)RAND_MAX;
    float cdf = 0.0f;
    for (int i = 0; i < size; i++) {
        cdf += logits[i];
        if (r < cdf) return i;
    }
    return size - 1;
}

void forward_gpt2(GPT2Model* model, int* tokens, int seq_len, float* logits) {
    int n_embd = model->n_embd;
    int n_head = model->n_head;
    int head_size = n_embd / n_head;
    
    float* x = (float*)malloc(seq_len * n_embd * sizeof(float));
    for (int t = 0; t < seq_len; t++) {
        int tok = tokens[t];
        for (int i = 0; i < n_embd; i++) {
            x[t * n_embd + i] = model->wte[tok * n_embd + i] + model->wpe[t * n_embd + i];
        }
    }
    
    float* x_norm = (float*)malloc(seq_len * n_embd * sizeof(float));
    float* qkv = (float*)malloc(3 * n_embd * sizeof(float));
    float* q = (float*)malloc(seq_len * n_embd * sizeof(float));
    float* k = (float*)malloc(seq_len * n_embd * sizeof(float));
    float* v = (float*)malloc(seq_len * n_embd * sizeof(float));
    float* att = (float*)malloc(seq_len * sizeof(float));
    float* att_out = (float*)malloc(n_embd * sizeof(float));
    float* mlp_hidden = (float*)malloc(4 * n_embd * sizeof(float));
    float* mlp_out = (float*)malloc(n_embd * sizeof(float));
    
    for (int l = 0; l < model->n_layer; l++) {
        TransformerBlock* b = &model->blocks[l];
        for (int t = 0; t < seq_len; t++) {
            layer_norm(&x_norm[t * n_embd], &x[t * n_embd], b->ln_1.weight, b->ln_1.bias, n_embd);
            linear_quantized(qkv, &x_norm[t * n_embd], &b->c_attn, n_embd, 3 * n_embd);
            for(int i=0; i<n_embd; i++) {
                q[t * n_embd + i] = qkv[i];
                k[t * n_embd + i] = qkv[n_embd + i];
                v[t * n_embd + i] = qkv[2 * n_embd + i];
            }
        }
        
        int t = seq_len - 1;
        for (int h = 0; h < n_head; h++) {
            float* q_head = &q[t * n_embd + h * head_size];
            for (int t2 = 0; t2 <= t; t2++) {
                float* k_head = &k[t2 * n_embd + h * head_size];
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) score += q_head[i] * k_head[i];
                att[t2] = score / sqrtf((float)head_size);
            }
            softmax(att, t + 1);
            for (int i = 0; i < head_size; i++) {
                float sum = 0.0f;
                for (int t2 = 0; t2 <= t; t2++) {
                    float* v_head = &v[t2 * n_embd + h * head_size];
                    sum += att[t2] * v_head[i];
                }
                att_out[h * head_size + i] = sum;
            }
        }
        
        linear_quantized(qkv, att_out, &b->c_proj, n_embd, n_embd);
        for (int i = 0; i < n_embd; i++) x[t * n_embd + i] += qkv[i];
        
        layer_norm(att_out, &x[t * n_embd], b->ln_2.weight, b->ln_2.bias, n_embd);
        linear_quantized(mlp_hidden, att_out, &b->c_fc, n_embd, 4 * n_embd);
        gelu(mlp_hidden, 4 * n_embd);
        linear_quantized(mlp_out, mlp_hidden, &b->c_proj_mlp, 4 * n_embd, n_embd);
        for (int i = 0; i < n_embd; i++) x[t * n_embd + i] += mlp_out[i];
    }
    
    layer_norm(att_out, &x[(seq_len - 1) * n_embd], model->ln_f.weight, model->ln_f.bias, n_embd);
    
    for (int i = 0; i < model->vocab_size; i++) {
        float sum = 0.0f;
        for (int j = 0; j < n_embd; j++) sum += att_out[j] * model->wte[i * n_embd + j];
        logits[i] = sum;
    }
    
    free(x); free(x_norm); free(qkv); free(q); free(k); free(v); 
    free(att); free(att_out); free(mlp_hidden); free(mlp_out);
}

int main(int argc, char** argv) {
    srand(time(NULL));
    
    GPT2Model model;
    load_model("gpt2_4b.bin", &model);
    load_vocab("vocab.txt", model.vocab_size);
    
    int max_tokens = 30;
    std::vector<int> tokens = { 464, 3037, 286 }; // "The history of"
    
    printf("Prompt: ");
    for(int t : tokens) printf("%s", vocab[t].c_str());
    printf("\n---\n");
    
    float* logits = (float*)malloc(model.vocab_size * sizeof(float));
    for (int i = 0; i < max_tokens; i++) {
        forward_gpt2(&model, tokens.data(), tokens.size(), logits);
        int next_tok = sample(logits, model.vocab_size, 0.7f);
        tokens.push_back(next_tok);
        printf("%s", vocab[next_tok].c_str());
        fflush(stdout);
    }
    printf("\n");
    free(logits);
    return 0;
}
