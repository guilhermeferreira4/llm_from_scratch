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

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, num_heads, dropout=0, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, 'd_out must be divisible by num_heads'

        self.num_heads = num_heads
        self.W_qkv = nn.Linear(d_in, 3 * d_out, bias=qkv_bias) # 3 tensors of d_in components
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(d_out, d_out)
        self.register_buffer(
            'mask',
            torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1)
        )


    def forward(self, x):
        batch_size, context_length, _, = x.shape
        # (batch_size, context_length, 3*d_out) -> (batch_size, context_length, 3, num_heads, head_dim) -> (3, batch_size, num_heads, context_length, head_dim)
        Q, K, V = self.W_qkv(x).view(batch_size, context_length, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        
        scores = Q @ K.transpose(-2, -1) / K.shape[-1]**0.5
        scores = scores.masked_fill(self.mask[:context_length, :context_length], -torch.inf)
        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        context = weights @ V

        # (batch_size, num_heads, context_length, head_dim) -> (batch_size, context_length, d_out)
        return self.out_proj(context.transpose(1, 2).flatten(2))

if __name__ == "__main__":
    torch.manual_seed(0)
    inputs = torch.randn((5, 3))
    attention = SelfAttention(d_in=3, d_out=3)
    causal = CausalAttention(d_in=3, d_out=3, context_length=5)
    print(attention(inputs))
    print(causal(inputs))
