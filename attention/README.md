# Attention

This folder implements the attention mechanism, which turns each token's embedding into a context vector that carries information from other tokens. It follows [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

```
embedding vectors → queries, keys, values → attention weights → context vectors
                          (self_attention.py)
```

![attention](attention.svg)

## Files

### `self_attention.py`: attention modules

Defines three `torch.nn.Module` classes. In all of them, `d_in` is the size of each input vector and `d_out` is the size of each output vector.

| Class | Input shape | Output shape |
|---|---|---|
| `SelfAttention(d_in, d_out)` | `(num_tokens, d_in)` or `(batch_size, num_tokens, d_in)` | same, with `d_out` in the last dimension |
| `CausalAttention(d_in, d_out, context_length)` | `(num_tokens, d_in)` | `(num_tokens, d_out)` |
| `MultiHeadAttention(d_in, d_out, context_length, num_heads, dropout=0, qkv_bias=False)` | `(batch_size, num_tokens, d_in)` | `(batch_size, num_tokens, d_out)` |

- **`SelfAttention`**: scaled dot-product self-attention with trainable query, key and value weights. Every token attends to every token.
- **`CausalAttention`**: adds a causal mask, so a token can't attend to the tokens after it. It takes a single sequence, without a batch dimension.
- **`MultiHeadAttention`**: causal attention with several heads computed at once. `d_out` is split between the heads, so it must be divisible by `num_heads`. An output projection mixes the results of the heads.

`num_tokens` can't be larger than `context_length` in the two causal classes. `MultiHeadAttention` can apply dropout to the attention weights; it is off by default (`dropout=0`).

```python
import torch

from self_attention import MultiHeadAttention
mha = MultiHeadAttention(d_in=3, d_out=6, context_length=5, num_heads=3)
batch = torch.randn(2, 5, 3)
print(mha(batch).shape)  # torch.Size([2, 5, 6])
```

### `self_attention.ipynb`: step-by-step notes

Builds the same ideas from scratch, with the math behind them: attention without trainable weights, the weight matrices, the causal mask and multi-head attention. It also includes `MultiHeadAttentionWrapper`, which concatenates separate heads.

## Usage

This project uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies, which are declared in `pyproject.toml`. It requires Python 3.14 or newer, and PyTorch is the ROCm build for AMD `gfx1102` GPUs.

Install the dependencies:

```bash
uv sync
```

Then run either of these from inside the `attention` folder:

```bash
uv run python self_attention.py            # outputs of SelfAttention and CausalAttention
uv run jupyter lab self_attention.ipynb    # opens the notebook
```
