# llm_from_scratch

Um LLM desenvolvido do zero em Python com PyTorch, um componente de cada vez. O objetivo é construir um modelo pequeno no estilo GPT que prevê o próximo token e pode ser treinado para gerar texto.

O projeto ainda está em desenvolvimento. Ele já tem a preparação dos dados, o mecanismo de atenção e um modelo GPT completo. O modelo ainda não foi treinado, então o texto que ele gera não faz sentido.

## Estado atual

```text
raw text → token IDs → (input, target) batches        token IDs → GPT model → logits
└──────────── preprocessing/ ────────────────┘                    └── GPT/ ──┘
```

| Componente | Arquivo | Descrição |
|---|---|---|
| Tokenizer | `preprocessing/preprocessing.py` | `Preprocessing` converte texto em token IDs, utilizando por padrão o tokenizer BPE do GPT-2 fornecido pelo `tiktoken`. |
| Dataset e dataloader | `preprocessing/dataset.py` | `BasicDataset` percorre os IDs com uma window de `context_length` tokens. Cada target corresponde ao input deslocado uma posição à direita. `create_dataloader` agrupa as amostras em batches. |
| Embeddings | `embedding/embedder.py` | `BasicEmbedding` é um `nn.Module` que adiciona um positional embedding treinável a cada token embedding. |
| Attention | `attention/self_attention.py` | Self-attention, causal attention e multi-head attention. |
| Modelo GPT | `GPT/gpt.py` | `GPTModel` empilha transformer blocks entre os embeddings e uma output layer sobre o vocabulário. |
| Geração de texto | `GPT/main.ipynb` | `generate_text` escolhe o token mais provável a cada passo (greedy decoding). |

O pipeline de dados ainda não está conectado ao modelo. O `GPTModel` usa o `MultiHeadAttention` de `attention/` e tem suas próprias camadas de embedding. O `main.py` continua sendo apenas um placeholder.

O repositório também inclui `the-verdict.txt`, o conto "The Verdict", de Edith Wharton, como texto de exemplo. O código ainda não faz a leitura desse arquivo.

## Estrutura do projeto

```text
llm_from_scratch/
├── attention/
│   ├── self_attention.py      # módulos de atenção
│   └── self_attention.ipynb   # anotações passo a passo
├── embedding/
│   └── embedder.py            # token e positional embeddings
├── GPT/
│   ├── gpt.py                 # modelo GPT
│   └── main.ipynb             # anotações passo a passo e geração de texto
├── preprocessing/
│   ├── __init__.py            # exporta Preprocessing
│   ├── dataset.py             # dataset e dataloader
│   └── preprocessing.py       # tokenization
├── main.py                    # ponto de entrada (placeholder)
├── the-verdict.txt            # texto de exemplo
├── pyproject.toml             # dependências
└── uv.lock                    # versões fixadas
```

Mais detalhes: [preprocessing](preprocessing/README.md) ([Português](preprocessing/README.pt-BR.md)), [embedding](embedding/README.md) ([Português](embedding/README.pt-BR.md)), [attention](attention/README.md) ([Português](attention/README.pt-BR.md)) e [GPT](GPT/README.md) ([Português](GPT/README.pt-BR.md)).

## Configuração

O projeto utiliza [uv](https://docs.astral.sh/uv/) e requer:

- Python 3.14 ou mais recente.
- Uma GPU AMD `gfx1102` com ROCm. O `pyproject.toml` fixa o PyTorch 2.12.0 compilado para ROCm 7.14.0, obtido pelo package index da AMD. Para outros hardwares, altere essas dependências.

```bash
git clone https://github.com/guilhermeferreira4/llm_from_scratch.git
cd llm_from_scratch
uv sync
```

Execute os exemplos a partir da raiz do projeto:

```bash
uv run python preprocessing/preprocessing.py   # token IDs de uma frase
uv run python preprocessing/dataset.py         # primeiro batch de inputs e targets
uv run python embedding/embedder.py            # embeddings para token IDs aleatórios
uv run python attention/self_attention.py      # saídas de self-attention e causal attention
uv run python -m GPT.gpt                       # logits do modelo não treinado
```

Os exemplos de preprocessing e GPT precisam de uma conexão com a internet na primeira execução, quando o `tiktoken` baixa o vocabulário do GPT-2.

## Roadmap

### 1. Attention
- [x] Scaled dot-product self-attention com pesos treináveis de query, key e value
- [x] Causal mask, para que um token não possa prestar atenção aos tokens que vêm depois dele
- [x] Dropout aplicado aos attention weights
- [x] Multi-head attention

### 2. Model
- [x] Layer normalization
- [x] Position-wise feed-forward network
- [x] Transformer block com residual connections
- [x] Modelo no estilo GPT: embeddings, blocos empilhados e uma output layer sobre o vocabulário
- [x] Geração de texto, começando com greedy decoding (no notebook)

### 3. Training
- [ ] Carregar `the-verdict.txt` e dividi-lo em training e validation sets
- [ ] Training loop com cross-entropy loss e o optimizer AdamW
- [ ] Acompanhar a training loss e a validation loss
- [ ] Executar o treinamento na GPU
- [ ] Salvar e carregar checkpoints
- [ ] Conectar todos os componentes no `main.py`

### 4. Após o primeiro modelo treinado
- [ ] Sampling com temperature e top-k
- [ ] Treinar com um dataset maior. Um conto curto é suficiente para testar o training loop, mas o modelo provavelmente irá apenas memorizá-lo.

## Referência

Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017. O artigo descreve um Transformer encoder-decoder. Um modelo no estilo GPT utiliza apenas um decoder.

## Licença

[MIT](LICENSE)
