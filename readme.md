# Transformer Text Generation Model

This repository implements a **decoder-only Transformer language model** in PyTorch, trained on a collection of public-domain books from Project Gutenberg. The design follows modern large language model practices while remaining practical to train on **limited GPU memory** by using  [gradient accumulation](#training-with-gradient-accumulation-low-gpu-memory).

---

## Table of Contents

- [Model Architecture](#model-architecture)
  - [Tokenization and Embeddings](#tokenization-and-embeddings)
  - [Positional Encoding](#positional-encoding)
  - [Attention Mechanism](#attention-mechanism)
  - [Decoder Layers](#decoder-layers)
  - [Feed-Forward Network](#feed-forward-network)
  - [Output Head](#output-head)
- [Training with Gradient Accumulation (Low GPU Memory)](#training-with-gradient-accumulation-low-gpu-memory)
- [Sample Model Outputs](#sample-model-outputs)
- [Summary](#summary)

---

## Model Architecture

The model is a **causal (autoregressive) Transformer** composed entirely of stacked decoder blocks.

### Tokenization and Embeddings
- Input text is tokenized using a **Byte Pair Encoding (BPE)** tokenizer with a vocabulary size of 10,000.
- Tokens are mapped to dense vectors using a learned embedding layer.
- Padding tokens are ignored during loss computation.

### Positional Encoding
- The model uses **Rotary Positional Embeddings (RoPE)**.
- Positional information is applied directly to the query and key vectors inside the attention mechanism.
- RoPE improves generalization to longer sequences compared to absolute positional embeddings.

### Attention Mechanism
- Self-attention is implemented using **Grouped Query Attention (GQA)**.
- The number of query heads is larger than the number of key/value heads, reducing memory and computation costs.
- Attention is causal, ensuring tokens only attend to previous tokens.
- PyTorch’s `scaled_dot_product_attention` is used with GQA enabled.

### Decoder Layers
Each decoder layer consists of:
- RMS normalization before attention
- Causal self-attention with GQA and RoPE
- Residual connection
- RMS normalization before the feed-forward network
- A **SwiGLU** feed-forward network for improved expressiveness
- Residual connection

### Feed-Forward Network
- The feed-forward block uses **SwiGLU** instead of ReLU or GELU.
- This improves training stability and representation capacity.

### Output Head
- A final RMS normalization layer
- A linear projection to vocabulary size to produce logits for next-token prediction

---

## Training with Gradient Accumulation (Low GPU Memory)

To enable training on GPUs with limited VRAM, **gradient accumulation** is used.

- The physical batch size is kept small to fit in memory.
- Gradients are accumulated over multiple forward and backward passes.
- An optimizer step is performed only after a fixed number of accumulation steps.

This results in a larger **effective batch size** without increasing peak memory usage.

In this setup:
- Mixed precision training (AMP) further reduces memory consumption.
- Gradient clipping is applied before optimizer updates.
- Gradient accumulation allows stable training while avoiding out-of-memory errors.

This approach makes it possible to train a reasonably large Transformer model on consumer-grade GPUs.

---

## Sample Model Outputs

Below are example text generations produced by the trained model.

**Output Example 1**

![Model Output 1](Assets/textop1.png)

**Output Example 2**

![Model Output 2](Assets/textop2.png)

---

## Summary

The model combines modern Transformer components such as RoPE, Grouped Query Attention, RMSNorm, and SwiGLU, and uses gradient accumulation with mixed precision to remain memory-efficient during training. The implementation is designed to be both educational and practical for low-resource hardware environments.
