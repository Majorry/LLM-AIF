# -*- coding: utf-8 -*-
import numpy as np
import torch
import torch.nn as nn
import cvxopt
import cvxopt.solvers
from sklearn.ensemble import IsolationForest
import torch.nn.functional as F
import math
from typing import Optional, Tuple


# =========================================
# SVDD Model
# =========================================
class SVDD:
    def __init__(self, C, kernel="rbf", gamma="scale"):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.iteration_logs = []

    def fit(self, X):
        original_shape = X.shape
        print(f"SVDD fit - Input shape: {original_shape}")
        if len(X.shape) > 2:
            n_samples = X.shape[0]
            X = X.reshape(n_samples, -1)
            print(f"SVDD fit - Flattened shape: {X.shape}")

        self.X_train = X

        if self.kernel == "rbf":
            if self.gamma == "scale":
                self.gamma_val = 1 / (X.shape[1] * X.var())
            else:
                self.gamma_val = self.gamma
            self.K = np.exp(-self.gamma_val * np.linalg.norm(X[:, None] - X, axis=2) ** 2).astype(np.double)
        else:
            raise ValueError("Unsupported kernel")

        print(f"Kernel K shape: {self.K.shape}")

        n = X.shape[0]
        P = cvxopt.matrix(2 * self.K.astype(np.double))
        q = cvxopt.matrix(-np.diag(self.K).astype(np.double))
        A = cvxopt.matrix(np.ones((1, n), dtype=np.double))
        b = cvxopt.matrix(1.0, tc='d')
        G = cvxopt.matrix(np.vstack((-np.eye(n), np.eye(n))).astype(np.double))
        h = cvxopt.matrix(np.hstack((np.zeros(n), np.ones(n) * self.C)).astype(np.double))

        from io import StringIO
        from contextlib import redirect_stdout
        buf = StringIO()
        with redirect_stdout(buf):
            sol = cvxopt.solvers.qp(P, q, G, h, A, b)
        output = buf.getvalue()
        self.iteration_logs = output.splitlines()

        alphas = np.array(sol['x']).flatten()
        self.alphas = alphas

        support_vector_indices = np.where((alphas > 1e-5) & (alphas < self.C - 1e-5))[0]
        if len(support_vector_indices) == 0:
            support_vector_indices = np.where(alphas > 1e-5)[0]

        sv_index = support_vector_indices[0]
        self.R2 = self.K[sv_index, sv_index] - 2 * np.sum(alphas * self.K[:, sv_index]) + \
                  np.sum(np.outer(alphas, alphas) * self.K)

    def decision_function(self, X_test):
        original_shape = X_test.shape
        print(f"SVDD decision_function - Input shape: {original_shape}")
        if len(X_test.shape) > 2:
            n_samples = X_test.shape[0]
            X_test = X_test.reshape(n_samples, -1)
            print(f"SVDD decision_function - Flattened shape: {X_test.shape}")

        if X_test.shape[1] != self.X_train.shape[1]:
            raise ValueError(f"X_test feature dim {X_test.shape[1]} vs X_train {self.X_train.shape[1]}")

        if self.kernel == "rbf":
            K_test = np.exp(-self.gamma_val * np.linalg.norm(X_test[:, None] - self.X_train, axis=2) ** 2)
        else:
            raise ValueError("Unsupported kernel")

        distances = 1 - 2 * np.dot(K_test, self.alphas) + np.sum(np.outer(self.alphas, self.alphas) * self.K)
        return self.R2 - distances

    def predict(self, X_test):
        decision_values = self.decision_function(X_test)
        y_pred = np.where(decision_values >= 0, 1, -1)
        return y_pred


# =========================================
# Adaptive Isolation Forest
# =========================================
class AdaptiveIsolationForest(IsolationForest):
    def __init__(self, **kwargs):
        super().__init__(contamination='auto', **kwargs)
        self.threshold_ = None

    def fit(self, X, y=None):
        super().fit(X, y)
        scores = -self.score_samples(X)
        Q1 = np.percentile(scores, 25)
        Q3 = np.percentile(scores, 75)
        IQR = Q3 - Q1
        self.threshold_ = Q3 + 1.5 * IQR
        print(f"[Adaptive IF] Auto threshold: {self.threshold_:.6f} (IQR method)")
        return self

    def predict(self, X):
        scores = -self.score_samples(X)
        return np.where(scores > self.threshold_, -1, 1)

    def decision_function(self, X):
        scores = -self.score_samples(X)
        return self.threshold_ - scores


# =========================================
# Simplified Transformer Components
# =========================================
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-8):
        super(RMSNorm, self).__init__()
        self.eps = eps
        self.d = d
        self.scale = nn.Parameter(torch.ones(d))
        self.register_parameter("scale", self.scale)

    def forward(self, x):
        norm_x = x.norm(2, dim=-1, keepdim=True)
        rms_x = norm_x * self.d ** (-1.0 / 2)
        x_normed = x / (rms_x + self.eps)
        return self.scale * x_normed


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=8188):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class LeakyReLU(nn.Module):
    __constants__ = ["inplace", "negative_slope"]
    negative_slope: float

    def __init__(self, negative_slope: float = 1e-2, inplace: bool = False):
        super().__init__()
        self.negative_slope = negative_slope
        self.inplace = inplace

    def forward(self, input: torch.Tensor):
        return torch.where(input >= 0.0, input, input * self.negative_slope)

    def extra_repr(self) -> str:
        inplace_str = ", inplace=True" if self.inplace else ""
        return "negative_slope={}{}".format(self.negative_slope, inplace_str)


class SASAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, head_dim, causal=False, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.causal = causal

        # 核心改动 1：彻底删除 v_proj 和 out_proj
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # 核心改动 2：Shaped Attention 的可学习标量参数 (每个 Head 独立)
        # 论文建议初始化为 1.0
        self.alpha = nn.Parameter(torch.ones(1, num_heads, 1, 1))
        self.beta = nn.Parameter(torch.ones(1, num_heads, 1, 1))
        self.gamma = nn.Parameter(torch.ones(1, num_heads, 1, 1))

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x, attention_mask=None):
        B, L, C = x.shape

        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        # 将原始输入 x 直接 reshape 作为 value，无需线性映射
        v = x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        # 标准注意力分数计算
        attn_weights = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5)

        if self.causal:
            causal_mask = torch.tril(torch.ones(L, L, dtype=torch.bool, device=x.device))
            attn_weights = torch.where(causal_mask, attn_weights, torch.tensor(float('-inf'), device=x.device))

        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        # 获取原始的 A(X)
        A_X = F.softmax(attn_weights, dim=-1)
        A_X = self.attn_dropout(A_X)

        # 构造 Shaped Attention 所需的单位矩阵 I 和 中心化矩阵 C
        I_mat = torch.eye(L, device=x.device).view(1, 1, L, L)

        if self.causal:
            # 因果模式下的中心化矩阵 (下三角均值)
            C_mat = torch.tril(torch.ones(L, L, device=x.device))
            C_mat = C_mat / C_mat.sum(dim=-1, keepdim=True)
        else:
            # 非因果模式下的中心化矩阵 (全局均值)
            C_mat = torch.ones(L, L, device=x.device) / L
        C_mat = C_mat.view(1, 1, L, L)

        # 计算 Shaped Attention: \alpha * I + \beta * A(X) - \gamma * C
        A_shaped = self.alpha * I_mat + self.beta * A_X - self.gamma * C_mat

        # 直接将塑形后的注意力矩阵乘以上下文 V
        attn_output = torch.matmul(A_shaped, v)

        # 拼接回 (B, L, C)，无需 out_proj
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, L, C)
        attn_output = self.resid_dropout(attn_output)

        return attn_output, A_shaped


class SASParallelBlock(nn.Module):
    def __init__(self, hidden_size, inner_dim, n_head, head_dim, causal=False, dropout=0.0):
        super().__init__()

        # 核心改动 3：并行架构只需要在最前面做一次归一化
        self.ln = RMSNorm(hidden_size)

        self.attn = SASAttention(hidden_size, n_head, head_dim, causal=causal, dropout=dropout)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, inner_dim),
            LeakyReLU(negative_slope=0),
            nn.Linear(inner_dim, hidden_size),
            nn.Dropout(dropout)
        )

        # 核心改动 4：可学习的残差增益 (替代 Skip Connection)
        self.attn_resid_gain = nn.Parameter(torch.tensor(1.0))
        # 根据论文，为了模拟 Pre-LN Skip 的隐式降权效果，MLP 的增益初始化为较小的值 (如 0.1)
        self.mlp_resid_gain = nn.Parameter(torch.tensor(0.1))

    def forward(self, hidden_states):
        # 并行架构，共享归一化后的输入
        normed_states = self.ln(hidden_states)

        # 同时进行 Attention 和 MLP 计算
        attn_output, _ = self.attn(normed_states)
        mlp_output = self.mlp(normed_states)

        # 直接按照可学习权重相加，不需要 + hidden_states (去除了显式的跳跃连接)
        output = (self.attn_resid_gain * attn_output) + (self.mlp_resid_gain * mlp_output)

        return (output,)


class TransformerConfig:
    def __init__(self):
        self.hidden_size = 256
        self.n_inner = 1024
        self.n_head = 8
        self.head_dim = self.hidden_size // self.n_head
        self.norm_type = "rmsnorm"
        self.norm_position = "pre"
        self.activation_function = "leaky_relu"
        self.lrelu_neg_slope = 0
        self.resid_pdrop = 0
        self.attn_block_resid_gain = 1.0
        self.attn_block_skip_gain = 0.0
        self.mlp_block_resid_gain = 1.0
        self.mlp_block_skip_gain = 0.0
        self.parallel_layers = False


# =========================================
# CSI Transformer Encoder (Masked CSI Modeling)
# =========================================
class CSITransformerEncoder(nn.Module):
    def __init__(self, input_channels=2, d_model=256, n_head=8, n_layer=6,
                 seq_len=8188, mask_ratio=0.15, downsample_factor=8):
        super(CSITransformerEncoder, self).__init__()

        self.input_channels = input_channels
        self.d_model = d_model
        self.seq_len = seq_len
        self.mask_ratio = mask_ratio
        self.downsample_factor = downsample_factor
        self.downsample_len = seq_len // downsample_factor  # ~1023 after downsample

        # Input projection: (B, 2, 8188) -> (B, d_model, seq_len)
        self.input_proj = nn.Conv1d(input_channels, d_model, kernel_size=1)

        # Downsampling: reduce sequence length before transformer
        self.downsample = nn.Conv1d(d_model, d_model, kernel_size=downsample_factor,
                                     stride=downsample_factor)

        # Positional encoding - use reduced sequence length
        self.pos_embed = PositionalEncoding(d_model, self.downsample_len)

        # [MASK] token embedding
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.mask_token, std=0.02)

        # Stack of simplified transformer blocks
        head_dim = d_model // n_head
        inner_dim = d_model * 4
        self.blocks = nn.ModuleList([
            SASParallelBlock(
                hidden_size=d_model,
                inner_dim=inner_dim,
                n_head=n_head,
                head_dim=head_dim,
                causal=False,
                dropout=0
            ) for _ in range(n_layer)
        ])

        # Final layer norm
        self.final_norm = RMSNorm(d_model)

        # Output projection: reconstruct original channels
        self.output_proj = nn.Conv1d(d_model, input_channels, kernel_size=1)

    def forward(self, x, mask_ratio=None, return_features=False):
        if mask_ratio is None:
            mask_ratio = self.mask_ratio

        B, C, L = x.shape
        original_x = x.clone()

        # Input projection: (B, C, L) -> (B, d_model, L)
        x_proj = self.input_proj(x)

        # Downsample: (B, d_model, L) -> (B, d_model, L//downsample_factor)
        x_down = self.downsample(x_proj)  # (B, d_model, L')

        # Transpose for transformer: (B, L', d_model)
        x_down = x_down.transpose(1, 2)

        # Generate random masks on downsampled sequence
        L_prime = x_down.shape[1]
        noise = torch.rand(B, L_prime, device=x.device)
        mask = noise < mask_ratio  # (B, L') - True for masked positions
        mask = mask.float()

        # Apply mask: replace with [MASK] token
        masked_x = x_down.clone()
        mask_expanded = mask.unsqueeze(-1)  # (B, L', 1)
        masked_x = masked_x * (1 - mask_expanded) + self.mask_token * mask_expanded

        # Add positional encoding
        masked_x = self.pos_embed(masked_x)

        # Pass through transformer blocks
        for block in self.blocks:
            masked_x = block(masked_x)[0]

        masked_x = self.final_norm(masked_x)

        # For features: return mean-pooled features (no reconstruction needed)
        if return_features:
            features = masked_x.mean(dim=1)  # (B, d_model)
            return features

        # Upsample back to original length: (B, L', d_model) -> (B, d_model, L') -> (B, d_model, L)
        masked_x_trans = masked_x.transpose(1, 2)  # (B, d_model, L')
        recon = F.interpolate(masked_x_trans, size=L, mode='linear', align_corners=False)
        recon = self.output_proj(recon)  # (B, C, L)

        # Compute MSE loss
        # Downsample original for loss computation to match mask positions
        x_for_loss = F.interpolate(original_x, size=L_prime, mode='linear', align_corners=False)
        mask_for_loss = mask.unsqueeze(1)  # (B, 1, L')

        if mask.sum() == 0:
            # No masking - compute full MSE loss for evaluation
            loss = ((recon[:, :, :L_prime] - x_for_loss) ** 2).mean()
        else:
            # Compute MSE loss only on masked positions
            loss = ((recon[:, :, :L_prime] - x_for_loss) ** 2 * mask_for_loss).sum() / (mask.sum() + 1e-8)

        return recon, loss, mask

    def get_features(self, x):
        with torch.no_grad():
            return self.forward(x, mask_ratio=0.0, return_features=True)
