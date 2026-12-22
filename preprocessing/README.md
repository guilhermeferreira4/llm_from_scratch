# Preprocessing

The first step of building an LLM from scratch: turning raw text into batches of input and target token IDs that a model can train on.

```
raw text → token IDs → sliding-window samples → batches
          (preprocessing.py)          (dataset.py)
```

## Files

### `preprocessing.py`: tokenization

Defines the `Preprocessing` class, which converts a string into a list of integer token IDs.

- By default it uses the GPT-2 byte pair encoding (BPE) tokenizer from `tiktoken`.
- You can pass another tokenizer through the `tokenizer` argument. It needs an `encode(text)` method.
- The result is stored in `token_ids`, and the tokenizer in `tokenizer`.

```python
from preprocessing import Preprocessing

preprocessing = Preprocessing("I like to eat bananas with coffee")
print(preprocessing.token_ids)
```

### `dataset.py`: dataset and dataloader

**`BasicDataset(tokens, window=1, stride=1)`** is a PyTorch `Dataset` that slides a window over the token IDs to build training samples.

- `window`: number of tokens in each input and target (the context length).
- `stride`: number of positions the window moves between samples.
- Each target is its input shifted one token to the right, so at every position the model learns to predict the next token.
- All samples are built as tensors when the dataset is created. Indexing returns an `(input, target)` pair.

**`create_dataloader(dataset, batch_size=4, num_workers=0, shuffle=False, drop_last=True)`** wraps the dataset in a PyTorch `DataLoader`. With `drop_last=True`, a final batch smaller than `batch_size` is discarded.

## How the sliding window works

The example below uses words in place of token IDs and assumes one token per word, with `window=2` and `stride=1`:

| Sample | Input | Target |
|---|---|---|
| 0 | `I like` | `like to` |
| 1 | `like to` | `to eat` |
| 2 | `to eat` | `eat bananas` |
| 3 | `eat bananas` | `bananas with` |
| 4 | `bananas with` | `with coffee` |

With `batch_size=2`, this gives two batches (samples 0–1 and 2–3). Sample 4 is dropped because it cannot fill a batch.

## Usage

This project uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies, which are declared in `pyproject.toml`:

- Python 3.14 or newer.
- PyTorch 2.12.0 built for ROCm 7.14.0, with device packages for AMD `gfx1102` GPUs, downloaded from AMD's package index. On different hardware, these dependencies need to be changed.
- `numpy` and `tiktoken` from PyPI.

Install the dependencies:

```bash
uv sync
```

Then run either script from inside the `preprocessing` folder:

```bash
uv run python preprocessing.py   # prints the token IDs of the example sentence
uv run python dataset.py         # prints the first batch of inputs and targets
```

`tiktoken` downloads the GPT-2 vocabulary the first time it is used, so that run needs an internet connection.
