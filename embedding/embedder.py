import torch
from torch import nn


class BasicEmbedding(nn.Module):
    def __init__(self, d_in, d_out, context_length):
        super().__init__()
        self.embedding = nn.Embedding(d_in, d_out)
        self.pos_embedding = nn.Embedding(context_length, d_out)

    def forward(self, tokens):
        positions = torch.arange(tokens.shape[-1], device=tokens.device)
        return self.embedding(tokens) + self.pos_embedding(positions)


if __name__ == "__main__":
    torch.manual_seed(0)
    token_ids = torch.randint(low=461, high=1846, size=(10,))
    print(token_ids)

    embedding = BasicEmbedding(1846 + 1, 5, 10)
    embeddings = embedding(token_ids)
    print(embeddings)
