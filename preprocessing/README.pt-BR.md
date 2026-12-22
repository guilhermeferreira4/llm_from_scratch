# Pré-processamento

A primeira etapa para construir um LLM do zero: transformar texto bruto em lotes de IDs de tokens de entrada e de alvo, com os quais um modelo possa ser treinado.

```
texto bruto → IDs de tokens → amostras por janela deslizante → lotes
            (preprocessing.py)              (dataset.py)
```

## Arquivos

### `preprocessing.py`: tokenização

Define a classe `Preprocessing`, que converte uma string em uma lista de IDs de tokens (números inteiros).

- Por padrão, usa o tokenizador BPE (*byte pair encoding*) do GPT-2, disponível na biblioteca `tiktoken`.
- É possível passar outro tokenizador pelo argumento `tokenizer`. Ele precisa ter um método `encode(text)`.
- O resultado fica armazenado em `token_ids`, e o tokenizador em `tokenizer`.

```python
from preprocessing import Preprocessing

preprocessing = Preprocessing("I like to eat bananas with coffee")
print(preprocessing.token_ids)
```

### `dataset.py`: dataset e dataloader

**`BasicDataset(tokens, window=1, stride=1)`** é um `Dataset` do PyTorch que desliza uma janela sobre os IDs de tokens para criar as amostras de treinamento.

- `window`: número de tokens em cada entrada e em cada alvo (o tamanho do contexto).
- `stride`: número de posições que a janela avança entre uma amostra e outra.
- Cada alvo é a sua entrada deslocada um token para a direita. Assim, em cada posição, o modelo aprende a prever o próximo token.
- Todas as amostras são convertidas em tensores na criação do dataset. Ao acessar um índice, é retornado um par `(entrada, alvo)`.

**`create_dataloader(dataset, batch_size=4, num_workers=0, shuffle=False, drop_last=True)`** encapsula o dataset em um `DataLoader` do PyTorch. Com `drop_last=True`, um lote final menor que `batch_size` é descartado.

## Como funciona a janela deslizante

O exemplo abaixo usa palavras no lugar dos IDs de tokens e supõe um token por palavra, com `window=2` e `stride=1`:

| Amostra | Entrada | Alvo |
|---|---|---|
| 0 | `I like` | `like to` |
| 1 | `like to` | `to eat` |
| 2 | `to eat` | `eat bananas` |
| 3 | `eat bananas` | `bananas with` |
| 4 | `bananas with` | `with coffee` |

Com `batch_size=2`, são gerados dois lotes (amostras 0–1 e 2–3). A amostra 4 é descartada porque não completa um lote.

## Como usar

Este projeto usa o [uv](https://docs.astral.sh/uv/) para gerenciar o Python e as dependências, que são declaradas no `pyproject.toml`:

- Python 3.14 ou mais recente.
- PyTorch 2.12.0 compilado para ROCm 7.14.0, com pacotes específicos para GPUs AMD `gfx1102`, baixado do índice de pacotes da AMD. Em outro hardware, essas dependências precisam ser alteradas.
- `numpy` e `tiktoken`, do PyPI.

Instale as dependências:

```bash
uv sync
```

Depois, execute qualquer um dos scripts de dentro da pasta `preprocessing`:

```bash
uv run python preprocessing.py   # imprime os IDs de tokens da frase de exemplo
uv run python dataset.py         # imprime o primeiro lote de entradas e alvos
```

O `tiktoken` baixa o vocabulário do GPT-2 na primeira vez em que é usado, por isso essa execução precisa de conexão com a internet.
