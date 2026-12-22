# Embedding

Esta pasta transforma IDs de tokens em vetores de embedding, a representação numérica com a qual o modelo trabalha.

```
IDs de tokens → consulta na tabela de embeddings → vetores de embedding
                        (embedder.py)
```

## Arquivos

### `embedder.py`: embeddings de tokens

Define a classe `BasicEmbedding`, um pequeno wrapper do `torch.nn.Embedding` do PyTorch.

`BasicEmbedding(d_in, d_out)` cria uma tabela de consulta com uma linha para cada ID de token.

- `d_in`: número de linhas da tabela (o tamanho do vocabulário). Os IDs de tokens precisam estar entre `0` e `d_in - 1`.
- `d_out`: número de valores em cada vetor (a dimensão do embedding).
- `weight`: a própria tabela, com formato `(d_in, d_out)`. Ela começa com valores aleatórios, que devem ser aprendidos durante o treinamento.

`create_embeddings(tokens)` recebe um tensor de IDs de tokens e retorna as linhas correspondentes da tabela. A saída tem o formato da entrada acrescido de uma última dimensão de tamanho `d_out`.

```python
import torch
from embedder import BasicEmbedding

embedding = BasicEmbedding(d_in=1847, d_out=5)
embeddings = embedding.create_embeddings(torch.tensor([461, 900, 1845]))
print(embeddings.shape)  # torch.Size([3, 5])
```

## O que o script de exemplo faz

1. Define a semente aleatória como `0`, para que execuções repetidas no mesmo ambiente gerem os mesmos valores.
2. Sorteia 10 IDs de tokens de `461` a `1845` (o `torch.randint` exclui o limite superior, `1846`).
3. Cria uma tabela com `1847` linhas e `5` colunas.
4. Imprime os IDs de tokens e os respectivos embeddings, um tensor de formato `(10, 5)`.

Os IDs são aleatórios e não vêm de um texto real. Para gerar embeddings da saída do tokenizador do GPT-2 usado na pasta `preprocessing`, defina `d_in` como `50257`, o tamanho do vocabulário do GPT-2.

## Como usar

Este projeto usa o [uv](https://docs.astral.sh/uv/) para gerenciar o Python e as dependências, que são declaradas no `pyproject.toml`. É necessário Python 3.14 ou mais recente, e o PyTorch é a versão compilada com ROCm para GPUs AMD `gfx1102`.

Instale as dependências:

```bash
uv sync
```

Depois, execute o script de dentro da pasta `embedding`:

```bash
uv run python embedder.py
```
