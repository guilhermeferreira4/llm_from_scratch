# Embedding

This folder turns token IDs into embedding vectors, the numeric representation a model works with.

```
token IDs → embedding lookup → embedding vectors
                 (embedder.py)
```

## Files

### `embedder.py`: token embeddings

Defines the `BasicEmbedding` class, a small wrapper around PyTorch's `torch.nn.Embedding`.

`BasicEmbedding(d_in, d_out)` creates a lookup table with one row per token ID.

- `d_in`: number of rows in the table (the vocabulary size). Token IDs must be between `0` and `d_in - 1`.
- `d_out`: number of values in each vector (the embedding dimension).
- `weight`: the table itself, with shape `(d_in, d_out)`. It starts with random values, which are meant to be learned during training.

`create_embeddings(tokens)` takes a tensor of token IDs and returns the matching rows of the table. The output has the shape of the input plus a last dimension of size `d_out`.

```python
import torch
from embedder import BasicEmbedding

embedding = BasicEmbedding(d_in=1847, d_out=5)
embeddings = embedding.create_embeddings(torch.tensor([461, 900, 1845]))
print(embeddings.shape)  # torch.Size([3, 5])
```

## What the example script does

1. Sets the random seed to `0`, so repeated runs in the same environment give the same values.
2. Draws 10 random token IDs from `461` to `1845` (`torch.randint` excludes the upper bound, `1846`).
3. Creates a table with `1847` rows and `5` columns.
4. Prints the token IDs and their embeddings, a tensor of shape `(10, 5)`.

The IDs are random and don't come from real text. To embed the output of the GPT-2 tokenizer used in the `preprocessing` folder, set `d_in` to `50257`, the size of the GPT-2 vocabulary.

## Usage

This project uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies, which are declared in `pyproject.toml`. It requires Python 3.14 or newer, and PyTorch is the ROCm build for AMD `gfx1102` GPUs.

Install the dependencies:

```bash
uv sync
```

Then run the script from inside the `embedding` folder:

```bash
uv run python embedder.py
```
