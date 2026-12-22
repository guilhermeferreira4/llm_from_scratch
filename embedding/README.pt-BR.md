# Embedding

Esta pasta transforma IDs de tokens em vetores de embedding que também codificam a posição de cada token. Esses vetores são a representação numérica com a qual o modelo trabalha.

```
IDs de tokens → embeddings de tokens + embeddings posicionais → vetores de embedding
                               (embedder.py)
```

## Arquivos

### `embedder.py`: embeddings de tokens e posicionais

Define a classe `BasicEmbedding`, um pequeno wrapper do `torch.nn.Embedding` do PyTorch.

`BasicEmbedding(d_in, d_out)` armazena os tamanhos das tabelas de embeddings.

- `d_in`: o tamanho do vocabulário. Os IDs de tokens precisam estar entre `0` e `d_in - 1`.
- `d_out`: número de valores em cada vetor (a dimensão do embedding).

`create_embeddings(tokens, context_length)` recebe um tensor de IDs de tokens e retorna os embeddings com a informação de posição somada:

1. Cria uma tabela de embeddings de tokens com formato `(d_in, d_out)` e a guarda em `weight`.
2. Cria uma tabela de embeddings posicionais com formato `(context_length, d_out)`, com uma linha para cada posição.
3. Busca o vetor de cada token e soma a ele o vetor da sua posição.

A última dimensão de `tokens` precisa ser igual a `context_length`, então funcionam tanto uma única sequência quanto um lote de formato `(batch_size, context_length)`. A saída tem o formato da entrada acrescido de uma última dimensão de tamanho `d_out`.

As duas tabelas são criadas com valores aleatórios a cada chamada. Chamar o método duas vezes com os mesmos tokens gera resultados diferentes, e os valores não podem ser aprendidos durante o treinamento. O atributo `weight` só existe após a primeira chamada.

```python
import torch
from embedder import BasicEmbedding

embedding = BasicEmbedding(d_in=1847, d_out=5)
tokens = torch.tensor([461, 900, 1845])
embeddings = embedding.create_embeddings(tokens, context_length=3)
print(embeddings.shape)  # torch.Size([3, 5])
```

## O que o script de exemplo faz

1. Define a semente aleatória como `0`, para que execuções repetidas no mesmo ambiente gerem os mesmos valores.
2. Sorteia 10 IDs de tokens de `461` a `1845` (o `torch.randint` exclui o limite superior, `1846`).
3. Cria um `BasicEmbedding` com um vocabulário de `1847` tokens e vetores de tamanho `5`.
4. Imprime os IDs de tokens e os respectivos embeddings já somados às posições, usando um tamanho de contexto de `10`. O resultado tem formato `(10, 5)`.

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
