# GPT-2 on Raspberry Pi Zero W (1.58-bit)

This repository contains a highly modular pipeline for downloading, quantizing, and exporting GPT-2 (124M) down to 1.58-bits (ternary weights) for execution on ultra-low resource hardware like the Raspberry Pi Zero W.

## Overview

The pipeline is split into four distinct scripts:
1. `1_download.py`: Downloads the standard GPT-2 model from Hugging Face and saves the raw FP32 weights.
2. `2_quantize.py`: Quantizes the FP32 Linear/Conv1D weights to 1.58-bits (-1, 0, 1), preserving LayerNorms and Embeddings in FP32.
3. `3_export.py`: Flattens and packs the quantized weights and tokenizer vocabulary into an ultra-fast `.bin` format.
4. `inference.cpp`: A blazing fast, zero-dependency C++ engine that loads the `.bin` file, allocates exact memory up-front, and performs math using additions/subtractions instead of float multiplication for the ternary weights.

## How to run on Raspberry Pi Zero W

1. Ensure you have the `gpt2_1.58b.bin` and `vocab.txt` files generated.
2. Transfer them along with `inference.cpp` to your Raspberry Pi.
3. Compile the C++ engine:
```bash
g++ -O3 inference.cpp -o inference
```
4. Run it:
```bash
./inference
```
