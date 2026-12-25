import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, d_in, d_out):
        # Usually d_in = d_out
        super().__init__()
        self.W_q, self.W_k, self.W_v = (nn.Linear(d_in, d_out, bias=False) for _ in range(3))

    def forward(self, x):
        Q, K, V = self.W_q(x), self.W_k(x), self.W_v(x)
        scores = Q @ K.transpose(-2, -1)
        weights = torch.softmax(scores / K.shape[-1]**0.5, dim=-1)
        return weights @ V

if __name__ == "__main__":
    inputs = torch.randn((5, 3))
    attention = SelfAttention(d_in=3, d_out=3)
    print(attention(inputs))
