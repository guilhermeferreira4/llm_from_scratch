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

class CausalAttention(nn.Module):
    # context_length is the number of rows of inputs
    def __init__(self, d_in, d_out, context_length):
        super().__init__()
        self.W_q, self.W_k, self.W_v = (nn.Linear(d_in, d_out, bias=False) for _ in range(3))
        self.register_buffer(
            'mask',
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        num_tokens = x.shape[0]
        Q, K, V = self.W_q(x), self.W_k(x), self.W_v(x)
        scores = Q @ K.transpose(-2, -1)
        scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf
        )
        weights = torch.softmax(scores / K.shape[-1]**0.5, dim=-1)
        return weights @ V


if __name__ == "__main__":
    torch.manual_seed(0)
    inputs = torch.randn((5, 3))
    attention = SelfAttention(d_in=3, d_out=3)
    causal = CausalAttention(d_in=3, d_out=3, context_length=5)
    print(attention(inputs))
    print(causal(inputs))
