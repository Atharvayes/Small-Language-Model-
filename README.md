# Small-Language-Model-

# Small Language Model (SLM) From Scratch

## Overview

This project focuses on building and training a **Small Language Model (SLM) from scratch** using PyTorch and a GPT-based Transformer architecture.

The model is trained on the [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories), a synthetic dataset containing short stories generated using GPT-3.5 and GPT-4. The dataset primarily consists of simple vocabulary and sentence structures, making it suitable for experimenting with language modelling and text generation.

The objective is to understand the internal workings of Large Language Models (LLMs) by implementing the complete pipeline, from dataset preprocessing and tokenization to Transformer architecture, model training, and text generation.

## Key Features

- **Custom GPT Architecture:** Implemented a GPT-style Transformer model using PyTorch.
- **Dataset Processing:** Loaded and processed the TinyStories dataset from Hugging Face.
- **Tokenization:** Used the GPT-2 tokenizer through `tiktoken` to convert text into token IDs.
- **Efficient Data Storage:** Stored tokenized data in binary files using NumPy memory mapping.
- **Causal Self-Attention:** Implemented masked multi-head self-attention to enable autoregressive text generation.
- **Custom Training Pipeline:** Implemented the training loop with gradient accumulation, gradient clipping, and mixed-precision training.
- **Learning Rate Scheduling:** Used linear warmup followed by cosine annealing.
- **Model Evaluation:** Monitored training and validation loss to track model performance.
- **Text Generation:** Generated new stories using the trained model and autoregressive decoding.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Model architecture and training |
| Hugging Face Datasets | Dataset loading and processing |
| TinyStories | Training dataset |
| tiktoken | GPT-2 tokenization |
| NumPy | Binary data storage and memory mapping |
| Matplotlib | Training and validation loss visualization |
| tqdm | Training progress monitoring |
| Google Colab | Development and GPU-based training |

## Model Architecture

The project implements a GPT-style decoder-only Transformer architecture.

The model consists of the following components:

### 1. Token Embeddings
Converts token IDs into dense vector representations.

### 2. Positional Embeddings
Provides positional information to the model so that it can understand the ordering of tokens.

### 3. Causal Self-Attention
Implements multi-head self-attention with causal masking, ensuring that each token can only attend to previous tokens and itself.

### 4. Feed-Forward Network (MLP)
Uses a two-layer feed-forward network with GELU activation to process token representations.

### 5. Layer Normalization
Applies normalization to stabilize training.

### 6. Residual Connections
Uses residual connections around attention and feed-forward blocks to improve gradient flow.

### Model Configuration

The notebook defines the following model configuration:

| Parameter | Value |
|---|---:|
| Vocabulary Size | 50,257 |
| Context Length | 128 |
| Transformer Layers | 6 |
| Attention Heads | 6 |
| Embedding Dimension | 384 |
| Dropout | 0.1 |
| Bias | True |

## Project Workflow

The complete pipeline consists of the following stages:

1. **Dataset Loading:** Load TinyStories from Hugging Face.
2. **Tokenization:** Convert text into GPT-2 token IDs.
3. **Data Serialization:** Store token IDs in binary files (`train.bin` and `validation.bin`).
4. **Batch Generation:** Generate input-target sequences using a sliding context window.
5. **Model Construction:** Initialize the GPT-based Transformer architecture.
6. **Training Configuration:** Configure optimizer, learning rate scheduler, gradient accumulation, and mixed precision.
7. **Model Pretraining:** Train the model using autoregressive next-token prediction.
8. **Evaluation:** Calculate training and validation loss periodically.
9. **Checkpointing:** Save model parameters whenever validation loss improves.
10. **Inference:** Load the best checkpoint and generate new text from a given prompt.

## Training Configuration

The notebook uses the following training hyperparameters:

| Parameter | Value |
|---|---:|
| Learning Rate | 1e-4 |
| Maximum Iterations | 20,000 |
| Warmup Steps | 1,000 |
| Evaluation Interval | 500 |
| Batch Size | 32 |
| Block Size | 128 |
| Gradient Accumulation Steps | 32 |
| Weight Decay | 0.1 |
| Adam Beta Values | (0.9, 0.95) |
| Gradient Clipping | 0.5 |
| Random Seed | 42 |

### Optimization Techniques

- **AdamW Optimizer:** Used for parameter optimization with weight decay regularization.
- **Linear Learning Rate Warmup:** Gradually increases the learning rate during initial training.
- **Cosine Annealing:** Decays the learning rate after warmup.
- **Gradient Accumulation:** Accumulates gradients across multiple batches before updating model parameters.
- **Gradient Clipping:** Restricts gradient norms to improve training stability.
- **Mixed Precision Training:** Uses FP16/BF16 autocasting where supported to improve computational efficiency.
- **Checkpointing:** Retains the model checkpoint with the best observed validation loss.

## Training and Evaluation

The model is trained using the next-token prediction objective.

Given a sequence of tokens:

`[t1, t2, t3, t4, ...]`

The model learns to predict the next token at each position:

- Input: `[t1, t2, t3]`
- Target: `[t2, t3, t4]`

The training objective is to minimize cross-entropy loss between predicted token distributions and actual next tokens.

Training and validation loss are periodically calculated and plotted using Matplotlib to monitor convergence and potential overfitting.

## Inference and Text Generation

After training, the best-performing checkpoint is loaded for inference.

The model accepts a text prompt, converts it into GPT-2 token IDs, and generates subsequent tokens autoregressively.

Example prompts:

**Prompt 1:**
`Once upon a time there was a pumpkin.`

**Prompt 2:**
`A little girl went to the woods`

The generated token sequence is decoded back into human-readable text using `tiktoken`.

## Getting Started

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd <repository-name>
```

### 2. Install Dependencies

```bash
pip install torch datasets tiktoken numpy tqdm matplotlib
```

### 3. Open the Notebook

Open `SLM_Scratch.ipynb` using Google Colab or Jupyter Notebook.

### 4. Execute the Pipeline

Run the notebook sequentially:

- Load the TinyStories dataset.
- Tokenize and serialize the dataset.
- Generate training batches.
- Initialize the Transformer model.
- Configure the training pipeline.
- Pretrain the model.
- Evaluate training and validation loss.
- Generate text using the trained checkpoint.

A CUDA-enabled GPU is recommended for training efficiency.

## Project Structure

```text
SLM-Scratch/
│
├── SLM_Scratch.ipynb       # Complete implementation
│
├── train.bin              # Tokenized training data
├── validation.bin         # Tokenized validation data
│
├── best_model_params.pt   # Best model checkpoint
│
└── README.md
```

*Note: The binary datasets and model checkpoint are generated during execution and are not necessarily included in the repository.*

## Learning Outcomes

Through this project, the following concepts are explored:

- Understanding the architecture and internal components of GPT models.
- Implementing decoder-only Transformer architectures from scratch.
- Understanding causal masking and multi-head self-attention.
- Building efficient tokenization and dataset preprocessing pipelines.
- Understanding autoregressive next-token prediction.
- Implementing custom PyTorch training loops.
- Applying optimization techniques for efficient model training.
- Evaluating model performance through training and validation loss.
- Performing autoregressive text generation using trained model weights.

## Future Improvements

- Experiment with larger context windows and model configurations.
- Implement more advanced decoding strategies such as Top-K and Top-P sampling.
- Introduce learning rate and hyperparameter experimentation.
- Track experiments using Weights & Biases.
- Implement model checkpointing and training resumption.
- Evaluate generated text for coherence, diversity, and repetition.
- Explore instruction fine-tuning and supervised fine-tuning.

---

**Project Focus:** Understanding and implementing the end-to-end lifecycle of a GPT-style Small Language Model, from raw text data to a trained generative language model.
