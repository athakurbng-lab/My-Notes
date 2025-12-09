# Language Model Training and Inference: From Concept to Code

**Source:** [Cameron R. Wolfe, Ph.D. - Deep (Learning) Focus](https://cameronrwolfe.substack.com/p/language-model-training-and-inference)

## Overview
This article provides a deep dive into **Next Token Prediction**, the fundamental concept behind causal language models (LLMs). It covers the conceptual understanding of how next token prediction functions during both training and inference, followed by a practical look at a PyTorch implementation based on **NanoGPT** (a minimal GPT-2 implementation).

## 1. Relevant Background Concepts
To understand LLMs, familiarity with the following is essential:
*   **Transformer Architecture**: Specifically the **Decoder-Only** variant (e.g., GPT models).
*   **Self-Attention**: The core mechanism, specifically **Multi-headed Causal Self-Attention**, which allows the model to attend to previous tokens.
*   **PyTorch & Distributed Training**: Understanding **Distributed Data Parallel (DDP)** and **Automatic Mixed Precision (AMP)** is crucial for efficient training of large models.

## 2. Understanding Next Token Prediction
Next token prediction is the objective of predicting the next word or sub-word in a sequence given the previous context.

### Tokens and Vocabularies
*   **Token**: The basic unit of text (word or sub-word).
*   **Tokenizer**: A tool (e.g., BPE, Byte-Level BPE) trained on a corpus to break text into tokens.
*   **Vocabulary**: A fixed set of unique tokens known by the model.
*   **Embeddings**:
    *   **Token Embeddings**: Vector representation of each token.
    *   **Positional Embeddings**: Added to token embeddings to give the model information about the position of each token in the sequence.

### Language Model Pretraining
*   **Objective**: Self-supervised learning where the model predicts the next token in a sequence from a large unlabeled corpus.
*   **Process**:
    1.  Input sequence is tokenized and embedded.
    2.  Passed through a **Decoder-Only Transformer**.
    3.  Output vectors are passed to a linear layer (head) to produce logits for the vocabulary size.
    4.  **Softmax** converts logits to probabilities.
    5.  **Loss**: The model optimizes potential probability of the correct next token (CrossEntropy loss).
*   **Parallelism**: Due to causal masking, prediction for the entire sequence happens in a single forward pass.

### Autoregressive Inference Process
Generates text by iteratively predicting one token at a time:
1.  Predict next token probabilities.
2.  **Sampling**: Choose the next token based on a strategy (e.g., Greedy, Temperature sampling, Top-K, Nucleus/Top-P).
3.  Append the new token to the input sequence.
4.  Repeat until a stop condition (token or length) is met.

## 3. Creating a Minimal Implementation (NanoGPT)
The article explores an implementation based on Andrej Karpathy's **NanoGPT**.

### The Decoder-Only Transformer Architecture
*   **Configuration**: Hyperparameters like `block_size` (context window), `n_layer`, `n_head`, `n_embd`.
*   **Block Structure**:
    1.  LayerNorm -> Multi-headed Causal Self-Attention.
    2.  LayerNorm -> Feed-forward Network (usually 4x wider than embedding dim).
    3.  Residual connections around both.
*   **Model Definition**: Includes token and positional embedding layers, a stack of transformer blocks, and a final LayerNorm.
*   **Weight Tying**: The linear output head shares weights with the input token embeddings to save parameters.

### Implementing Next Token Prediction
*   **Forward Pass**:
    *   Takes `idx` (input tokens) and `targets` (ground truth).
    *   Computes embeddings (token + pos) -> dropout -> transformer blocks -> norm.
    *   **Training**: Computes CrossEntropy loss between logits and targets.
    *   **Inference**: Returns logits for the last position to sample the next token.

### Training Loop
*   **Distributed Training**: Uses DDP to parallelize across GPUs.
*   **Gradient Accumulation**: Simulates larger batch sizes by accumulating gradients over multiple small steps before updating weights.
*   **Learning Rate Schedule**: distinct warm-up phase followed by a cosine decay.
*   **Optimization**: Uses standard PyTorch optimizers (e.g., AdamW) and AMP for efficiency (float16/bfloat16).

---
*Notes by Abhishek Thakur*
