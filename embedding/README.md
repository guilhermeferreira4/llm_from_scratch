# Embedding

This folder turns token IDs into embedding vectors that also encode each token's position. These vectors are the numeric representation a model works with.

```
token IDs → token embeddings + positional embeddings → embedding vectors
                        (embedder.py)
```

## Files

### `embedder.py`: token and positional embeddings

Defines the `BasicEmbedding` class, a small wrapper around PyTorch's `torch.nn.Embedding`.

`BasicEmbedding(d_in, d_out)` stores the sizes of the embedding tables.

- `d_in`: the vocabulary size. Token IDs must be between `0` and `d_in - 1`.
- `d_out`: number of values in each vector (the embedding dimension).

`create_embeddings(tokens, context_length)` takes a tensor of token IDs and returns their embeddings with positional information added:

1. Creates a token embedding table of shape `(d_in, d_out)` and saves it in `weight`.
2. Creates a positional embedding table of shape `(context_length, d_out)`, with one row per position.
3. Looks up the vector for each token and adds the vector for its position.

The last dimension of `tokens` must be `context_length`, so both a single sequence and a batch of shape `(batch_size, context_length)` work. The output has the shape of the input plus a last dimension of size `d_out`.

Both tables are created with random values on every call. Calling the method twice with the same tokens gives different results, and the values can't be learned during training. `weight` only exists after the first call.

```python
import torch
from embedder import BasicEmbedding

embedding = BasicEmbedding(d_in=1847, d_out=5)
tokens = torch.tensor([461, 900, 1845])
embeddings = embedding.create_embeddings(tokens, context_length=3)
print(embeddings.shape)  # torch.Size([3, 5])
```

## What the example script does

1. Sets the random seed to `0`, so repeated runs in the same environment give the same values.
2. Draws 10 random token IDs from `461` to `1845` (`torch.randint` excludes the upper bound, `1846`).
3. Creates a `BasicEmbedding` with a vocabulary of `1847` tokens and vectors of size `5`.
4. Prints the token IDs and their embeddings with positions added, using a context length of `10`. The result has shape `(10, 5)`.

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
