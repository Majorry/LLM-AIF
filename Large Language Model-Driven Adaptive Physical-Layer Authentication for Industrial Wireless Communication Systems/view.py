# -*- coding: utf-8 -*-
"""
可视化：CSI幅度信号及其Mask遮盖效果
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import torch
matplotlib.use('Agg')

# =========================================
# 参数设置
# =========================================
SIGNAL_LENGTH = 500
MASK_RATIO = 0.15

# =========================================
# 1. 生成任意长度的幅度信号
# =========================================
np.random.seed(42)
t = np.arange(SIGNAL_LENGTH)

signal = (
    2 * np.sin(0.02 * t) +
    1.5 * np.sin(0.1 * t + 0.5) +
    0.8 * np.sin(0.3 * t + 1.2) +
    0.3 * np.random.randn(SIGNAL_LENGTH)
)
signal = (signal - signal.min()) / (signal.max() - signal.min())

# =========================================
# 2. 生成15%的随机布尔Mask
# =========================================
mask = np.random.rand(SIGNAL_LENGTH) < MASK_RATIO

# =========================================
# 3. 应用Mask
# =========================================
masked_signal = signal.copy()
masked_signal[mask] = 0

# =========================================
# 4. 绘制原始信号图
# =========================================
fig1, ax1 = plt.subplots(figsize=(12, 3))
fig1.patch.set_alpha(0)
ax1.patch.set_alpha(0)
ax1.plot(t, signal, color='#1f77b4', linewidth=1.5)
ax1.set_xlim(0, SIGNAL_LENGTH)
ax1.axis('off')
plt.tight_layout(pad=0)
fig1.savefig('./signal_original.svg', format='svg', bbox_inches='tight', pad_inches=0, transparent=True)
print("[OK] signal_original.svg")
plt.close(fig1)

# =========================================
# 5. 绘制Mask后的信号图
# =========================================
fig2, ax2 = plt.subplots(figsize=(12, 3))
fig2.patch.set_alpha(0)
ax2.patch.set_alpha(0)
ax2.plot(t, signal, color='#1f77b4', linewidth=1.5, alpha=0.3)
ax2.plot(t, masked_signal, color='#ff7f0e', linewidth=1.5)
ax2.set_xlim(0, SIGNAL_LENGTH)
ax2.axis('off')
plt.tight_layout(pad=0)
fig2.savefig('./signal_masked.svg', format='svg', bbox_inches='tight', pad_inches=0, transparent=True)
print("[OK] signal_masked.svg")
plt.close(fig2)

# =========================================
# 6. 计算SimplifiedGPT2模型参数量和大小
# =========================================
print("\n" + "="*50)
print("SimplifiedGPT2 模型参数计算")
print("="*50)

from model import CSITransformerEncoder

# 模型配置
input_channels = 2
d_model = 128
n_head = 4
n_layer = 2
seq_len = 8188

# 创建模型
model = CSITransformerEncoder(
    input_channels=input_channels,
    d_model=d_model,
    n_head=n_head,
    n_layer=n_layer,
    seq_len=seq_len,
    mask_ratio=0.15
)

# 计算参数量
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

# 计算模型大小（MB）
param_size_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
model_size_mb = param_size_bytes / (1024 ** 2)

# 计算每个模块的参数量
print(f"\n模型配置:")
print(f"  - 输入通道数: {input_channels}")
print(f"  - 模型维度(d_model): {d_model}")
print(f"  - 注意力头数(n_head): {n_head}")
print(f"  - 层数(n_layer): {n_layer}")
print(f"  - 序列长度(seq_len): {seq_len}")
print(f"  - 每头维度(head_dim): {d_model // n_head}")
print(f"  - FFN内部维度(inner_dim): {d_model * 4}")

print(f"\n参数量统计:")
print(f"  - 总参数量: {total_params:,} ({total_params/1e6:.2f}M)")
print(f"  - 可训练参数: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
print(f"  - 非可训练参数: {total_params - trainable_params:,}")

print(f"\n模型大小:")
print(f"  - FP32参数大小: {model_size_mb:.2f} MB")
print(f"  - INT8量化后大小: {model_size_mb/4:.2f} MB")
print(f"  - 参数量级参考: {'Tiny' if total_params < 1e6 else 'Small' if total_params < 1e7 else 'Medium' if total_params < 1e8 else 'Large'}模型")

# 各层参数量分解
print(f"\n各层参数量分解:")
head_dim = d_model // n_head
inner_dim = d_model * 4

# Input projection: (input_channels -> d_model)
input_proj_params = input_channels * d_model
# Downsample: d_model -> d_model, kernel=8, stride=8
downsample_params = d_model * d_model * 8
# Positional encoding: d_model * seq_len
pos_embed_params = d_model * (seq_len // 8)
# Mask token: d_model
mask_token_params = d_model
# Each SimplifiedGPT2Block:
#   - Attention: q_proj(k_proj/v_proj/out_proj) = 4 * d_model * d_model
#   - QK_norm: 2 * head_dim
#   - MLP: c_fc(c_proj) = 2 * d_model * inner_dim
attn_params_per_layer = 4 * d_model * d_model + 2 * head_dim
mlp_params_per_layer = 2 * d_model * inner_dim
block_params_per_layer = attn_params_per_layer + mlp_params_per_layer
total_block_params = block_params_per_layer * n_layer
# Final norm: d_model
final_norm_params = d_model
# Output projection: d_model -> input_channels
output_proj_params = d_model * input_channels

print(f"  - Input Projection: {input_proj_params:,}")
print(f"  - Downsample Conv: {downsample_params:,}")
print(f"  - Positional Encoding: {pos_embed_params:,}")
print(f"  - Mask Token: {mask_token_params:,}")
print(f"  - {n_layer}x SimplifiedGPT2Block: {total_block_params:,}")
print(f"    - Attention/QK-Norm per block: {attn_params_per_layer:,}")
print(f"    - MLP per block: {mlp_params_per_layer:,}")
print(f"  - Final RMSNorm: {final_norm_params:,}")
print(f"  - Output Projection: {output_proj_params:,}")
print(f"  --------------------------------")
print(f"  - 总计: {input_proj_params + downsample_params + pos_embed_params + mask_token_params + total_block_params + final_norm_params + output_proj_params:,}")

print("\n" + "="*50)
