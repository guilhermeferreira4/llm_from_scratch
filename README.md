# llm_from_scratch

A large language model built from scratch in Python with PyTorch, one component at a time. The goal is a small GPT-style model that predicts the next token and can be trained to generate text.

The project is a work in progress. It has the data preparation, the attention mechanism and a complete GPT model. The model isn't trained yet, so the text it generates is meaningless.

## Current state

```
raw text → token IDs → (input, target) batches        token IDs → GPT model → logits
└──────────── preprocessing/ ────────────────┘                    └── GPT/ ──┘
```

| Component | File | What it does |
|---|---|---|
| Tokenizer | `preprocessing/preprocessing.py` | `Preprocessing` converts text into token IDs, using the GPT-2 BPE tokenizer from `tiktoken` by default. |
| Dataset and dataloader | `preprocessing/dataset.py` | `BasicDataset` slides a window of `context_length` tokens over the IDs. Each target is its input shifted one token to the right. `create_dataloader` groups the samples into batches. |
| Embeddings | `embedding/embedder.py` | `BasicEmbedding` is an `nn.Module` that adds a learnable positional embedding to each token embedding. |
| Attention | `attention/self_attention.py` | Self-attention, causal attention and multi-head attention. |
| GPT model | `GPT/gpt.py` | `GPTModel` stacks transformer blocks between the embeddings and an output layer over the vocabulary. |
| Text generation | `GPT/main.ipynb` | `generate_text` picks the most likely token at each step (greedy decoding). |

The data pipeline isn't connected to the model yet. `GPTModel` uses `MultiHeadAttention` from `attention/` and has its own embedding layers. `main.py` is still a placeholder.

The repository also includes `the-verdict.txt`, Edith Wharton's short story "The Verdict", as sample text. The code doesn't read it yet.

## Project structure

```
llm_from_scratch/
├── attention/
│   ├── self_attention.py      # attention modules
│   └── self_attention.ipynb   # step-by-step notes
├── embedding/
│   └── embedder.py            # token and positional embeddings
├── GPT/
│   ├── gpt.py                 # GPT model
│   └── main.ipynb             # step-by-step notes and text generation
├── preprocessing/
│   ├── __init__.py            # exports Preprocessing
│   ├── dataset.py             # dataset and dataloader
│   └── preprocessing.py       # tokenization
├── main.py                    # placeholder entry point
├── the-verdict.txt            # sample text
├── pyproject.toml             # dependencies
└── uv.lock                    # locked versions
```

More details: [preprocessing](preprocessing/README.md) ([Português](preprocessing/README.pt-BR.md)), [embedding](embedding/README.md) ([Português](embedding/README.pt-BR.md)), [attention](attention/README.md) ([Português](attention/README.pt-BR.md)) and [GPT](GPT/README.md) ([Português](GPT/README.pt-BR.md)).

## Setup

The project uses [uv](https://docs.astral.sh/uv/) and requires:

- Python 3.14 or newer.
- An AMD `gfx1102` GPU with ROCm. `pyproject.toml` pins PyTorch 2.12.0 built for ROCm 7.14.0, from AMD's package index. For other hardware, change these dependencies.

```bash
git clone https://github.com/guilhermeferreira4/llm_from_scratch.git
cd llm_from_scratch
uv sync
```

Run the examples from the project root:

```bash
uv run python preprocessing/preprocessing.py   # token IDs of a sentence
uv run python preprocessing/dataset.py         # first batch of inputs and targets
uv run python embedding/embedder.py            # embeddings for random token IDs
uv run python attention/self_attention.py      # self-attention and causal attention outputs
uv run python -m GPT.gpt                       # logits from the untrained model
```

The preprocessing and GPT examples need an internet connection on their first run, when `tiktoken` downloads the GPT-2 vocabulary.

## Roadmap

### 1. Attention
- [x] Scaled dot-product self-attention with trainable query, key and value weights
- [x] Causal mask, so a token can't attend to the tokens after it
- [x] Dropout on the attention weights
- [x] Multi-head attention

### 2. Model
- [x] Layer normalization
- [x] Position-wise feed-forward network
- [x] Transformer block with residual connections
- [x] GPT-style model: embeddings, stacked blocks and an output layer over the vocabulary
- [x] Text generation, starting with greedy decoding (in the notebook)

### 3. Training
- [ ] Load `the-verdict.txt` and split it into training and validation sets
- [ ] Training loop with cross-entropy loss and the AdamW optimizer
- [ ] Track training and validation loss
- [ ] Run training on the GPU
- [ ] Save and load checkpoints
- [ ] Connect everything in `main.py`

### 4. After the first trained model
- [ ] Sampling with temperature and top-k
- [ ] Train on a larger dataset. One short story is enough to test the training loop, but the model will mostly memorize it.

## Reference

Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017. The paper describes an encoder-decoder Transformer. A GPT-style model uses only a decoder, without the attention over encoder outputs.

## License

[MIT](LICENSE)
