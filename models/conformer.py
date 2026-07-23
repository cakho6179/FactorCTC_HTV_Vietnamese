import torch
import torch.nn as nn
import torch.nn.functional as F

class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class ConformerFeedForward(nn.Module):
    def __init__(self, d_model, ff_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, ff_dim),
            Swish(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return x + 0.5 * self.net(x)

class ConformerConvModule(nn.Module):
    def __init__(self, d_model, kernel_size=31, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, 1)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2, groups=d_model)
        self.bn = nn.BatchNorm1d(d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        res = x
        x = self.norm(x).transpose(1, 2)
        x = self.pw1(x)
        x1, x2 = x.chunk(2, dim=1)
        x = x1 * torch.sigmoid(x2)  # GLU activation
        x = self.dw(x)
        x = self.bn(x)
        x = x * torch.sigmoid(x)
        x = self.pw2(x)
        x = self.drop(x).transpose(1, 2)
        return res + x

class ConformerBlock(nn.Module):
    def __init__(self, d_model, ff_dim, n_heads=8, conv_kernel_size=31, dropout=0.1):
        super().__init__()
        self.ff1 = ConformerFeedForward(d_model, ff_dim, dropout)
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)
        self.conv = ConformerConvModule(d_model, conv_kernel_size, dropout)
        self.ff2 = ConformerFeedForward(d_model, ff_dim, dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.ff1(x)
        res = x
        x = self.attn_norm(x)
        x, _ = self.attn(x, x, x)
        x = res + self.attn_drop(x)
        x = self.conv(x)
        x = self.ff2(x)
        return self.norm(x)

class ConformerEncoder(nn.Module):
    """
    Conformer Encoder combining Multi-Head Self-Attention (global context)
    and Depth-wise Convolutions (local stroke topology).
    """
    def __init__(self, d_model=512, ff_dim=2048, n_layers=4, n_heads=8, conv_kernel_size=31, dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList([
            ConformerBlock(d_model, ff_dim, n_heads, conv_kernel_size, dropout)
            for _ in range(n_layers)
        ])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x
