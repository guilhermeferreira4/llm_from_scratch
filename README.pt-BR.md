# llm_from_scratch

Um LLM desenvolvido do zero em Python com PyTorch, um componente de cada vez. O objetivo é construir um modelo pequeno no estilo GPT que prevê o próximo token e pode ser treinado para gerar texto.

O projeto ainda está em desenvolvimento. Atualmente, ele consegue preparar dados de treinamento e criar input embeddings. Ainda não possui um modelo nem um training loop.

## Estado atual

```text
raw text → token IDs → (input, target) batches → token + positional embeddings
└──────────── preprocessing/ ────────────────┘   └──────── embedding/ ────────┘
```

| Componente | Arquivo | Descrição |
|---|---|---|
| Tokenizer | `preprocessing/preprocessing.py` | `Preprocessing` converte texto em token IDs, utilizando por padrão o tokenizer BPE do GPT-2 fornecido pelo `tiktoken`. |
| Dataset e dataloader | `preprocessing/dataset.py` | `BasicDataset` percorre os IDs com uma window de `context_length` tokens. Cada target corresponde ao input deslocado uma posição à direita. `create_dataloader` agrupa as amostras em batches. |
| Embeddings | `embedding/embedder.py` | `BasicEmbedding` é um `nn.Module` que adiciona um positional embedding treinável a cada token embedding. |

Cada script possui um pequeno exemplo próprio. Eles ainda não estão conectados em um único pipeline, e o `main.py` continua sendo apenas um placeholder.

O repositório também inclui `the-verdict.txt`, o conto "The Verdict", de Edith Wharton, como texto de exemplo. O código ainda não faz a leitura desse arquivo.

## Estrutura do projeto

```text
llm_from_scratch/
├── embedding/
│   └── embedder.py         # token e positional embeddings
├── preprocessing/
│   ├── __init__.py         # exporta Preprocessing
│   ├── dataset.py          # dataset e dataloader
│   └── preprocessing.py    # tokenization
├── main.py                 # ponto de entrada (placeholder)
├── the-verdict.txt         # texto de exemplo
├── pyproject.toml          # dependências
└── uv.lock                 # versões fixadas
```

Mais detalhes: [preprocessing](preprocessing/README.md) ([Português](preprocessing/README.pt-BR.md)) e [embedding](embedding/README.md) ([Português](embedding/README.pt-BR.md)).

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
```

Os dois primeiros exemplos precisam de uma conexão com a internet na primeira execução, quando o `tiktoken` baixa o vocabulário do GPT-2.

## Roadmap

### 1. Attention
- [ ] Scaled dot-product self-attention com pesos treináveis de query, key e value
- [ ] Causal mask, para que um token não possa prestar atenção aos tokens que vêm depois dele
- [ ] Dropout aplicado aos attention weights
- [ ] Multi-head attention

### 2. Model
- [ ] Layer normalization
- [ ] Position-wise feed-forward network
- [ ] Transformer block com residual connections
- [ ] Modelo no estilo GPT: embeddings, blocos empilhados e uma output layer sobre o vocabulário
- [ ] Geração de texto, começando com greedy decoding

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
