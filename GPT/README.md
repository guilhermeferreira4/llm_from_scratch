# GPT

This folder assembles a GPT-style model: it takes token IDs and returns, for each position, a score for every token in the vocabulary. The model isn't trained yet, so the text it generates is meaningless.

```
token IDs → token + positional embeddings → transformer blocks → layer norm → output layer → logits
```

## Files

### `gpt.py`: the model

| Class | What it does |
|---|---|
| `LayerNorm(emb_dim)` | Normalizes each vector to mean 0 and variance 1, then applies a trainable scale and shift. |
| `GELU()` | GELU activation, using the tanh approximation. |
| `FeedForward(cfg)` | Linear layer that expands to `4 * emb_dim`, GELU, and a linear layer back to `emb_dim`. |
| `TransformerBlock(cfg)` | Multi-head causal attention followed by the feed-forward network. |
| `GPTModel(cfg)` | Embeddings, `n_layers` transformer blocks, a final layer norm and the output layer. |

Each half of a `TransformerBlock` normalizes its input first (pre-LayerNorm), applies attention or the feed-forward network, then dropout, and adds the original input back (shortcut connection).

`MultiHeadAttention` comes from [`attention/self_attention.py`](../attention/self_attention.py). `GPTModel` has its own embedding layers and doesn't use `embedding/embedder.py`.

### Configuration

`gpt.py` uses the sizes of the smallest GPT-2 model:

| Key | Value | Meaning |
|---|---|---|
| `vocab_size` | 50257 | GPT-2 vocabulary size |
| `context_length` | 1024 | Maximum number of tokens in a sequence |
| `emb_dim` | 768 | Size of each embedding vector |
| `n_heads` | 12 | Attention heads per block |
| `n_layers` | 12 | Number of transformer blocks |
| `drop_rate` | 0.1 | Dropout probability |
| `qkv_bias` | `False` | Bias in the query, key and value layer |

The input has shape `(batch_size, num_tokens)` and the output `(batch_size, num_tokens, vocab_size)`.

```python
import torch
from GPT.gpt import GPTModel

cfg = {
    'vocab_size': 50257, 'context_length': 1024, 'emb_dim': 768,
    'n_heads': 12, 'n_layers': 12, 'drop_rate': 0.1, 'qkv_bias': False,
}

model = GPTModel(cfg)
token_ids = torch.tensor([[6109, 3626, 6100, 345]])  # "Every effort moves you"
print(model(token_ids).shape)  # torch.Size([1, 4, 50257])
```

### `main.ipynb`: step-by-step notebook

Builds the model one piece at a time:

1. A placeholder model that shows the overall structure.
2. Layer normalization and GELU, with a plot comparing GELU and ReLU.
3. The feed-forward network.
4. Shortcut connections, showing their effect on the gradients.
5. The transformer block and the full `GPTModel`.
6. Parameter count and model size.
7. Text generation with `generate_text`, which picks the most likely token at each step (greedy decoding). This function exists only in the notebook.

## Model size

The model has 162,972,672 parameters, about 622 MB as 32-bit floats. Without the output layer the count is 124,375,296, which is where the name `GPT_CONFIG_124M` comes from: GPT-2 reuses the token embedding weights in its output layer (weight tying). The code for weight tying is commented out.

## Known issue

`TransformerBlock` keeps its two `LayerNorm` modules in a plain Python list, so PyTorch doesn't register them. Their weights aren't trained or saved, `model.to(device)` doesn't move them (the model fails on a GPU) and they aren't counted above. Using `nn.ModuleList` fixes it:

```python
self.norm = nn.ModuleList([LayerNorm(cfg['emb_dim']) for _ in range(2)])
```

## Usage

This project uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies, which are declared in `pyproject.toml`. It requires Python 3.14 or newer, and PyTorch is the ROCm build for AMD `gfx1102` GPUs.

```bash
uv sync
```

Run the script from the project root, as a module, so that it can import the `attention` folder:

```bash
uv run python -m GPT.gpt
```

It passes two sentences through the model and prints the token IDs, the output shape and the logits. The first run needs an internet connection, when `tiktoken` downloads the GPT-2 vocabulary.

To open the notebook:

```bash
uv run jupyter lab GPT/main.ipynb
```
