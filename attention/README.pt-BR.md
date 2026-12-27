# Attention

Esta pasta implementa o mecanismo de atenção, que transforma o embedding de cada token em um vetor de contexto com informações de outros tokens. A implementação segue o artigo [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

```
vetores de embedding → queries, keys, values → pesos de atenção → vetores de contexto
                              (self_attention.py)
```

![attention](attention.svg)

## Arquivos

### `self_attention.py`: módulos de atenção

Define três classes `torch.nn.Module`. Em todas, `d_in` é o tamanho de cada vetor de entrada e `d_out` é o tamanho de cada vetor de saída.

| Classe | Formato da entrada | Formato da saída |
|---|---|---|
| `SelfAttention(d_in, d_out)` | `(num_tokens, d_in)` ou `(batch_size, num_tokens, d_in)` | o mesmo, com `d_out` na última dimensão |
| `CausalAttention(d_in, d_out, context_length)` | `(num_tokens, d_in)` | `(num_tokens, d_out)` |
| `MultiHeadAttention(d_in, d_out, context_length, num_heads, dropout=0, qkv_bias=False)` | `(batch_size, num_tokens, d_in)` | `(batch_size, num_tokens, d_out)` |

- **`SelfAttention`**: *scaled dot-product self-attention* com pesos treináveis de query, key e value. Cada token presta atenção a todos os tokens.
- **`CausalAttention`**: acrescenta uma máscara causal, para que um token não preste atenção aos tokens que vêm depois dele. Recebe uma única sequência, sem a dimensão de lote.
- **`MultiHeadAttention`**: atenção causal com várias cabeças calculadas de uma só vez. `d_out` é dividido entre as cabeças, por isso precisa ser divisível por `num_heads`. Uma projeção de saída combina os resultados das cabeças.

`num_tokens` não pode ser maior que `context_length` nas duas classes causais. O `MultiHeadAttention` pode aplicar dropout nos pesos de atenção; por padrão ele fica desligado (`dropout=0`).

```python
import torch

from self_attention import MultiHeadAttention
mha = MultiHeadAttention(d_in=3, d_out=6, context_length=5, num_heads=3)
batch = torch.randn(2, 5, 3)
print(mha(batch).shape)  # torch.Size([2, 5, 6])
```

### `self_attention.ipynb`: anotações passo a passo

Constrói as mesmas ideias do zero, com a matemática por trás delas: atenção sem pesos treináveis, as matrizes de pesos, a máscara causal e *multi-head attention*. Também inclui o `MultiHeadAttentionWrapper`, que concatena cabeças separadas.

## Como usar

Este projeto usa o [uv](https://docs.astral.sh/uv/) para gerenciar o Python e as dependências, que são declaradas no `pyproject.toml`. É necessário Python 3.14 ou mais recente, e o PyTorch é a versão compilada com ROCm para GPUs AMD `gfx1102`.

Instale as dependências:

```bash
uv sync
```

Depois, execute um destes comandos de dentro da pasta `attention`:

```bash
uv run python self_attention.py            # saídas de SelfAttention e CausalAttention
uv run jupyter lab self_attention.ipynb    # abre o notebook
```
