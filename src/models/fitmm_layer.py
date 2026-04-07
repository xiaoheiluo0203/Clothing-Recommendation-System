import torch
import torch.nn as nn
import torch.fft

class FITMMLayer(nn.Module):
    """
    FITMM: Frequency-domain Multi-modal Feature Disentanglement Layer
    频域多模态特征解耦层
    """
    def __init__(self, input_dim, hidden_dim, drop_rate=0.1):
        super(FITMMLayer, self).__init__()
        self.input_dim = input_dim
        
        # 1. 频域滤波器参数 (Learnable Frequency Filter)
        # 对于实数 FFT (rfft)，输出维数是 (input_dim // 2) + 1
        freq_dim = (input_dim // 2) + 1
        
        # 初始化一个可学习的权重，用来作为频域的“筛子”
        # 我们用 nn.Parameter 让模型自己学哪些频率重要，哪些是噪音
        self.freq_filter = nn.Parameter(torch.randn(1, freq_dim))
        
        # 2. 降维与特征对齐网络
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.dropout = nn.Dropout(drop_rate)
        self.layernorm = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()

    def forward(self, x):
        """
        x: 原生模态特征, Shape: (N, input_dim)
        """
        # ===================== 频域解耦核心逻辑 =====================
        # [Step 1] 空域 -> 频域变换 (1D Real FFT)
        # x_freq 是复数张量 (Complex tensor)
        x_freq = torch.fft.rfft(x, dim=1)
        
        # [Step 2] 频域自适应滤波
        # 用 sigmoid 将滤波器权重压缩到 (0, 1) 之间，代表每个频率成分的“通过率”
        filter_weight = torch.sigmoid(self.freq_filter)
        
        # 将原始频率成分与滤波权重按位相乘 (过滤掉噪音频率)
        x_filtered_freq = x_freq * filter_weight
        
        # [Step 3] 频域 -> 空域逆变换 (Inverse Real FFT)
        # 恢复成干净的实数特征
        x_denoised = torch.fft.irfft(x_filtered_freq, n=self.input_dim, dim=1)
        
        # ===================== 对齐与输出 =====================
        # 投影到推荐系统统一的隐层维度 (e.g., 64 维)
        out = self.dropout(x_denoised)
        out = self.proj(out)
        out = self.act(out)
        out = self.layernorm(out)
        
        return out