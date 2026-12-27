# GPT

Esta pasta monta um modelo no estilo GPT: ele recebe token IDs e retorna, para cada posição, uma pontuação para cada token do vocabulário. O modelo ainda não foi treinado, então o texto que ele gera não faz sentido.

```text
token IDs → token + positional embeddings → transformer blocks → layer norm → output layer → logits
```

## Arquivos

### `gpt.py`: o modelo

| Classe | Descrição |
|---|---|
| `LayerNorm(emb_dim)` | Normaliza cada vetor para média 0 e variância 1 e depois aplica scale e shift treináveis. |
| `GELU()` | Função de ativação GELU, usando a aproximação com tanh. |
| `FeedForward(cfg)` | Camada linear que expande para `4 * emb_dim`, GELU e uma camada linear que volta para `emb_dim`. |
| `TransformerBlock(cfg)` | Multi-head causal attention seguida da feed-forward network. |
| `GPTModel(cfg)` | Embeddings, `n_layers` transformer blocks, um layer norm final e a output layer. |

Cada metade de um `TransformerBlock` primeiro normaliza a entrada (pre-LayerNorm), aplica a attention ou a feed-forward network, depois o dropout, e soma a entrada original (shortcut connection).

O `MultiHeadAttention` vem de [`attention/self_attention.py`](../attention/self_attention.py). O `GPTModel` tem suas próprias camadas de embedding e não usa o `embedding/embedder.py`.

### Configuração do modelo

O `gpt.py` usa os tamanhos do menor modelo GPT-2:

| Chave | Valor | Significado |
|---|---|---|
| `vocab_size` | 50257 | Tamanho do vocabulário do GPT-2 |
| `context_length` | 1024 | Número máximo de tokens em uma sequência |
| `emb_dim` | 768 | Tamanho de cada vetor de embedding |
| `n_heads` | 12 | Attention heads por bloco |
| `n_layers` | 12 | Número de transformer blocks |
| `drop_rate` | 0.1 | Probabilidade de dropout |
| `qkv_bias` | `False` | Bias na camada de query, key e value |

A entrada tem formato `(batch_size, num_tokens)` e a saída `(batch_size, num_tokens, vocab_size)`.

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

### `main.ipynb`: notebook passo a passo

Constrói o modelo uma parte de cada vez:

1. Um modelo provisório que mostra a estrutura geral.
2. Layer normalization e GELU, com um gráfico comparando GELU e ReLU.
3. A feed-forward network.
4. Shortcut connections, mostrando o efeito delas nos gradientes.
5. O transformer block e o `GPTModel` completo.
6. Contagem de parâmetros e tamanho do modelo.
7. Geração de texto com `generate_text`, que escolhe o token mais provável a cada passo (greedy decoding). Essa função existe apenas no notebook.

## Tamanho do modelo

O modelo tem 162.972.672 parâmetros, cerca de 622 MB em floats de 32 bits. Sem a output layer são 124.375.296, e é daí que vem o nome `GPT_CONFIG_124M`: o GPT-2 reutiliza os pesos do token embedding na output layer (weight tying). O código do weight tying está comentado.

## Problema conhecido

O `TransformerBlock` guarda seus dois módulos `LayerNorm` em uma lista comum do Python, então o PyTorch não os registra. Os pesos deles não são treinados nem salvos, o `model.to(device)` não os move (o modelo falha em uma GPU) e eles não entram na contagem acima. Usar `nn.ModuleList` resolve:

```python
self.norm = nn.ModuleList([LayerNorm(cfg['emb_dim']) for _ in range(2)])
```

## Como usar

Este projeto usa o [uv](https://docs.astral.sh/uv/) para gerenciar o Python e as dependências, que são declaradas no `pyproject.toml`. É necessário Python 3.14 ou mais recente, e o PyTorch é a versão compilada com ROCm para GPUs AMD `gfx1102`.

```bash
uv sync
```

Execute o script a partir da raiz do projeto, como módulo, para que ele consiga importar a pasta `attention`:

```bash
uv run python -m GPT.gpt
```

Ele passa duas frases pelo modelo e imprime os token IDs, o formato da saída e os logits. A primeira execução precisa de conexão com a internet, quando o `tiktoken` baixa o vocabulário do GPT-2.

Para abrir o notebook:

```bash
uv run jupyter lab GPT/main.ipynb
```
