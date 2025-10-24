import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def createtofinstance(tof_data):
    
    ST1 = np.vstack([tof_data[1],tof_data[0]])
    zeros = np.zeros((8,8))
    ST2 = np.hstack([tof_data[4],zeros,tof_data[2]])
    zeros1 = np.zeros((8,8))
    zeros2 = np.zeros((8,8))
    zeros3 = np.zeros((16,8))
    zeros4 = np.zeros((16,8))
    ST1 = np.hstack([zeros3,ST1,zeros4])
    ST3 = np.hstack([zeros1,tof_data[3],zeros2])
    return np.vstack([ST1,ST2,ST3])

def batch_createtofinstance(batch_tensor):
    B, T, _, _, _ = batch_tensor.shape
    output = torch.zeros((B, T, 32, 24))
    for b in range(B):
        for t in range(T):
            tof_np = batch_tensor[b, t].numpy()
            out_np = createtofinstance(tof_np)
            output[b, t] = torch.tensor(out_np.copy())
            # output[b, t] = torch.tensor(out_np)
    return output


class MultiScaleConv(nn.Module):
    def __init__(self):
        super(MultiScaleConv, self).__init__()

        # Parallel convolutions with different kernel sizes
        self.conv3 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(16)

        self.conv5 = nn.Conv2d(1, 16, kernel_size=5, padding=2)
        self.bn5 = nn.BatchNorm2d(16)

        self.conv7 = nn.Conv2d(1, 16, kernel_size=7, padding=3)
        self.bn7 = nn.BatchNorm2d(16)

        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()

    def forward(self, x):
        # x: [B*T, 1, 32, 24]
        x3 = self.relu(self.pool(self.bn3(self.conv3(x))))  # [B*T, 16, 16, 12]
        x5 = self.relu(self.pool(self.bn5(self.conv5(x))))
        x7 = self.relu(self.pool(self.bn7(self.conv7(x))))

        x = torch.cat([x3, x5, x7], dim=1)  # [B*T, 48, 16, 12]
        return x


class TemporalAttention(nn.Module):
    def __init__(self, hidden_size):
        super(TemporalAttention, self).__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, lstm_output):  # [B, T, H]
        weights = torch.softmax(self.attn(lstm_output), dim=1)  # [B, T, 1]
        context = torch.sum(weights * lstm_output, dim=1)       # [B, H]
        return context


class ConvLSTMModel(nn.Module):
    def __init__(self, lstm_hidden_size=64, num_classes=18):
        super(ConvLSTMModel, self).__init__()

        self.spatial_extractor = MultiScaleConv()

        # Output size after Conv + Pool: 48 * 16 * 12
        self.flattened_feature_size = 48 * 16 * 12

        # Bidirectional LSTM
        self.lstm = nn.LSTM(input_size=self.flattened_feature_size,
                            hidden_size=lstm_hidden_size,
                            batch_first=True,
                            bidirectional=True)

        self.dropout = nn.Dropout(0.3)

        # Attention
        self.attn = TemporalAttention(hidden_size=lstm_hidden_size * 2)

        # Final classifier
        self.fc = nn.Linear(lstm_hidden_size * 2, num_classes)

    def forward(self, x):
        B, T, H, W = x.shape

        x = x.view(B * T, 1, H, W)
        x = self.spatial_extractor(x)  # [B*T, 48, 16, 12]

        # Flatten spatial dims
        x = x.view(B, T, -1)  # [B, T, feature_size]

        # LSTM
        lstm_out, _ = self.lstm(x)  # [B, T, 2*hidden_size]

        # Apply attention
        return lstm_out




class TemporalAttention(nn.Module):
    def __init__(self, hidden_size):
        super(TemporalAttention, self).__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, lstm_output):  # [B, T, H]
        weights = torch.softmax(self.attn(lstm_output), dim=1)  # [B, T, 1]
        context = torch.sum(weights * lstm_output, dim=1)       # [B, H]
        return context


class EnhancedSEBlock(nn.Module):
    """
    An enhanced Squeeze-and-Excitation block that uses both average and max pooling,
    inspired by the reference implementation.
    """
    def __init__(self, channels, reduction=8, demo_dim=None):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.use_demo = demo_dim is not None
        in_features = channels * 2 + (demo_dim if self.use_demo else 0)

        self.excitation = nn.Sequential(
            nn.Linear(in_features, channels // reduction, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, x, demo=None):
        
        b, c, _ = x.size()
        avg_y = self.avg_pool(x).view(b, c)
        max_y = self.max_pool(x).view(b, c)
        y = torch.cat([avg_y, max_y], dim=1)  # [B, 2C]
        if self.use_demo and demo is not None:
            y = torch.cat([y, demo], dim=1)    # concat demo features
        y = self.excitation(y)  # [B, C]
        y = y.view(b, c, 1)
        return x * y.expand_as(x)

    
class MultiScaleConv1d(nn.Module):
    """Multi-scale temporal convolution block"""
    def __init__(self, in_channels, out_channels, kernel_sizes=[3, 5, 7]):
        super().__init__()
        self.convs = nn.ModuleList()
        for ks in kernel_sizes:
            self.convs.append(nn.Sequential(
                nn.Conv1d(in_channels, out_channels, ks, padding=ks//2, bias=False),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True)
            ))
        
    def forward(self, x):
        outputs = [conv(x) for conv in self.convs]
        return torch.cat(outputs, dim=1)


class ResidualSEBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_size=2, dropout=0.3,demo_dim=None):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size//2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # Use the new EnhancedSEBlock
        self.se = EnhancedSEBlock(out_channels, reduction=8,demo_dim=demo_dim)
        
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        
        # self.pool = nn.MaxPool1d(pool_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, demo=None):
        shortcut = self.shortcut(x)
        
        out = F.relu(self.bn1(self.conv1(x)))
        # print(out.shape)
        out = self.bn2(self.conv2(out))
        # print(out.shape)

        out = self.se(out, demo)
        # print(out.shape)

        out += shortcut
        out = F.relu(out)
        
        # out = self.pool(out)
        out = self.dropout(out)
        
        return out

class MetaFeatureExtractor(nn.Module):
    """Extract statistical meta-features from input sequence"""
    def forward(self, x):
        # x shape: (B, L, C)
        mean = torch.mean(x, dim=1)
        std = torch.std(x, dim=1)
        max_val, _ = torch.max(x, dim=1)
        min_val, _ = torch.min(x, dim=1)
        
        # Calculate slope: (last - first) / seq_len
        seq_len = x.size(1)
        if seq_len > 1:
            slope = (x[:, -1, :] - x[:, 0, :]) / (seq_len - 1)
        else:
            slope = torch.zeros_like(x[:, 0, :])
        
        return torch.cat([mean, std, max_val, min_val, slope], dim=1)


class AttentionLayer(nn.Module):
    """Pools the output of a sequence-based layer (like LSTM or Attention) over the time dimension."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        # x shape: (batch, seq_len, hidden_dim)
        scores = torch.tanh(self.attention(x))
        weights = F.softmax(scores.squeeze(-1), dim=1)
        context = torch.sum(x * weights.unsqueeze(-1), dim=1)
        return context
    

