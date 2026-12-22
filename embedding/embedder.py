import torch
from torch.nn import Embedding


class BasicEmbedding:
    def __init__(self, d_in, d_out):
        self._embedding = Embedding(d_in, d_out)
        self.weight = self._embedding.weight

    def create_embeddings(self, tokens):
        return self._embedding(tokens)

if __name__ == "__main__":
    torch.manual_seed(0)
    token_ids = torch.randint(low=461, high=1846, size=(10,))
    print(token_ids)

    embedding = BasicEmbedding(1846 + 1, 5)
    embeddings = embedding.create_embeddings(token_ids)
    print(embeddings)
