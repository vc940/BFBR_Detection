#!/usr/bin/env python
# coding: utf-8

# In[157]:


import gc
import math
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import polars as pl
import plotly.express as px
import plotly.io as pio
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as R
import random
from uuid import uuid4

from glob import glob
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
import re
import warnings
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pio.renderers.default = 'iframe'
warnings.filterwarnings("ignore")
train = 1


# In[ ]:





# In[158]:


def extract_number(cell):
    return np.fromstring(cell.strip("[]"), sep=" ")

# Apply to all columns except the first one
if train:
    logits = pd.read_csv("logits_.csv", engine="python",encoding = "utf-8")
    logits.iloc[:, 1:] = logits.iloc[:, 1:].applymap(extract_number)


# In[ ]:





# In[ ]:





# In[ ]:





# In[159]:


import torch
import torch.nn as nn
import torch.nn.functional as F

class EnhancedSEBlock(nn.Module):
    """
    An enhanced Squeeze-and-Excitation block that uses both average and max pooling,
    inspired by the reference implementation.
    """
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels * 2, channels // reduction, bias=False),
            nn.SiLU(inplace=True),  # Using SiLU (swish) as in TF reference
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _ = x.size()
        avg_y = self.avg_pool(x).view(b, c)
        max_y = self.max_pool(x).view(b, c)
        y = torch.cat([avg_y, max_y], dim=1)
        y = self.excitation(y).view(b, c, 1)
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
    def __init__(self, in_channels, out_channels, kernel_size, pool_size=2, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size//2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # Use the new EnhancedSEBlock
        self.se = EnhancedSEBlock(out_channels, reduction=8)
        
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        
        self.pool = nn.MaxPool1d(pool_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        shortcut = self.shortcut(x)
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        out = self.se(out)
        
        out += shortcut
        out = F.relu(out)
        
        out = self.pool(out)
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


# In[160]:


class ModelVariant_GRU(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        num_channels = 6  # Hardcoded for IMU data

        # 1. 
        self.meta_extractor = MetaFeatureExtractor()
        self.meta_dense = nn.Sequential(
            nn.Linear(5 * num_channels, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
            

        # 2. 
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    # 输出通道数减少，从16*3=48 -> 12*3=36
                    MultiScaleConv1d(1, 12, kernel_sizes=[1,3, 5, 7,9,13,15]),
                    # 输出通道数相应调整
                    ResidualSEBlock(84, 120, 3, dropout=0.3),
                    ResidualSEBlock(120, 48, 3, dropout=0.3),
                )
                for _ in range(num_channels)
            ]
        )

        # 3. 序列核心：使用BiGRU替换BiLSTM，并移除MultiHeadAttention
        self.bigru = nn.GRU(
            input_size=48 * num_channels,
            hidden_size=128,  # 保持hidden_size
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )

        # 4. Attention Pooling层保持不变
        self.attention_pooling = AttentionLayer(256)  # 128 * 2 for bidirectional

        # 5. 
        self.head_1 = nn.Sequential(
            nn.Linear(256 + 32, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

        self.head_2 = nn.Sequential(
            nn.Linear(256 + 32, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),  # For regression task
        )

    def forward(self, x: torch.Tensor):
        # Meta features
        meta = self.meta_extractor(x)
        meta_proj = self.meta_dense(meta)

        branch_outputs = []
        for i in range(x.shape[2]):
            channel_input = x[:, :, i].unsqueeze(1)
            processed = self.branches[i](channel_input)
            branch_outputs.append(processed.transpose(1, 2))

        combined = torch.cat(branch_outputs, dim=2)

        # BiGRU processing
        gru_out, _ = self.bigru(combined)  # (B, L/k, 256)

        # Attention pooling
        pooled_output = self.attention_pooling(gru_out)  # (B, 256)

        # Combine with meta features
        fused = torch.cat([pooled_output, meta_proj], dim=1)

        # Final predictions
        z1 = self.head_1(fused)
        # z2 = self.head_2(fused)
        return z1


# In[ ]:





# In[161]:


import torch
import torch.nn as nn
import torch.nn.functional as F

class EnhancedSEBlock(nn.Module):
    """
    An enhanced Squeeze-and-Excitation block that uses both average and max pooling,
    inspired by the reference implementation.
    """
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels * 2, channels // reduction, bias=False),
            nn.SiLU(inplace=True),  # Using SiLU (swish) as in TF reference
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _ = x.size()
        avg_y = self.avg_pool(x).view(b, c)
        max_y = self.max_pool(x).view(b, c)
        y = torch.cat([avg_y, max_y], dim=1)
        y = self.excitation(y).view(b, c, 1)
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
    def __init__(self, in_channels, out_channels, kernel_size, pool_size=2, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size//2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # Use the new EnhancedSEBlock
        self.se = EnhancedSEBlock(out_channels, reduction=8)
        
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        
        self.pool = nn.MaxPool1d(pool_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        shortcut = self.shortcut(x)
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        out = self.se(out)
        
        out += shortcut
        out = F.relu(out)
        
        out = self.pool(out)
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
class ModelVariant_GRU(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        num_channels = 30  # Hardcoded for IMU data

        # 1. 
        self.meta_extractor = MetaFeatureExtractor()
        self.meta_dense = nn.Sequential(
            nn.Linear(5*num_channels, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
            

        # 2. 
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    # 输出通道数减少，从16*3=48 -> 12*3=36
                    MultiScaleConv1d(1, 12, kernel_sizes=[3, 5, 7]),
                    # 输出通道数相应调整
                    ResidualSEBlock(36, 48, 3, dropout=0.3),
                    # ResidualSEBlock(48, 48, 3, dropout=0.3),
                )
                for _ in range(num_channels)
            ]
        )

        # 3. 序列核心：使用BiGRU替换BiLSTM，并移除MultiHeadAttention
        self.bigru = nn.GRU(
            input_size=48 * num_channels,
            hidden_size=128,  # 保持hidden_size
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.channel_fuser = nn.Sequential(
            nn.Conv1d(1440, 1440, kernel_size=1),
            nn.BatchNorm1d(1440),
            nn.ReLU()
        )

        # 4. Attention Pooling层保持不变
        self.attention_pooling = AttentionLayer(256)  # 128 * 2 for bidirectional

        # 5. 
        self.head_1 = nn.Sequential(
            nn.Linear(256 + 32, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

        self.head_2 = nn.Sequential(
            nn.Linear(256 + 32, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),  # For regression task
        )

    def forward(self, x: torch.Tensor):
        # Meta features
        meta = self.meta_extractor(x)
        meta_proj = self.meta_dense(meta)

        branch_outputs = []
        for i in range(x.shape[2]):
            channel_input = x[:, :, i].unsqueeze(1)
            processed = self.branches[i](channel_input)
            branch_outputs.append(processed.transpose(1, 2))

        x = torch.cat(branch_outputs, dim=2)
        x = x.transpose(1, 2)       # [B, T, 624]
        x = self.channel_fuser(x)  # [B, 624, T] → conv → [B, 624, T]
        combined = x.transpose(1, 2)    
        # BiGRU processing
        gru_out, _ = self.bigru(combined)  # (B, L/k, 256)

        # Attention pooling
        pooled_output = self.attention_pooling(gru_out)  # (B, 256)

        # Combine with meta features
        fused = torch.cat([pooled_output, meta_proj], dim=1)

        # Final predictions
        z1 = self.head_1(fused)
        # z2 = self.head_2(fused)
        return z1


# In[162]:


import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = pe.unsqueeze(0)  # shape: (1, max_len, d_model)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)].to(x.device)
        return x

class GestureTransformer(nn.Module):
    def __init__(self, input_dim=13, d_model=64, nhead=4, num_layers=4, num_classes=9, dropout=0.1):
        super(GestureTransformer, self).__init__()
        
        self.input_proj = nn.Linear(input_dim, d_model)  # (13 → d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.global_pool = nn.AdaptiveAvgPool1d(1)  # (B, d_model, T) → (B, d_model, 1)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        # x: (B, 200, 13)
        x = self.input_proj(x)          # → (B, 200, d_model)
        x = self.pos_encoder(x)         # Add positional encoding
        x = self.transformer_encoder(x) # → (B, 200, d_model)

        x = x.transpose(1, 2)           # → (B, d_model, 200)
        x = self.global_pool(x).squeeze(-1)  # → (B, d_model)
        x = self.fc(x)                  # → (B, 9)
        return x


# In[163]:


def compute_angular_acceleration_from_df(df, quat_cols=['rot_x', 'rot_y', 'rot_z', 'rot_w'], delta_t=1):
    # Convert to numpy array with shape (N, 4) in [x, y, z, w] order
    quats = df[quat_cols].values

    # Step 1: Compute Angular Velocity
    angular_velocities = []
    for i in range(len(quats)-1):
        q1 = R.from_quat(quats[i])
        q2 = R.from_quat(quats[i+1])
        dq = q1.inv() * q2
        omega = dq.as_rotvec() / delta_t  # shape (3,)
        angular_velocities.append(omega)
    
    angular_velocities = np.array(angular_velocities)

    # Step 2: Compute Angular Acceleration (derivative of angular velocity)
    angular_acc = np.diff(angular_velocities, axis=0) / delta_t  # shape (N-2, 3)

    # Pad to match original DataFrame length (optional)
    gx = np.pad(angular_acc[:, 0], (2, 0), mode='constant', constant_values=0)
    gy = np.pad(angular_acc[:, 1], (2, 0), mode='constant', constant_values=0)
    gz = np.pad(angular_acc[:, 2], (2, 0), mode='constant', constant_values=0)

    # Add to DataFrame
    df['gx'] = gx
    df['gy'] = gy
    df['gz'] = gz

    return df


# In[164]:


def remove_gravity_from_acc(acc_data, rot_data):

    if isinstance(acc_data, pd.DataFrame):
        acc_values = acc_data[['acc_x', 'acc_y', 'acc_z']].values
    else:
        acc_values = acc_data

    if isinstance(rot_data, pd.DataFrame):
        quat_values = rot_data[['rot_x', 'rot_y', 'rot_z', 'rot_w']].values
    else:
        quat_values = rot_data

    num_samples = acc_values.shape[0]
    linear_accel = np.zeros_like(acc_values)
    
    gravity_world = np.array([0, 0, 9.81])

    for i in range(num_samples):
        if np.all(np.isnan(quat_values[i])) or np.all(np.isclose(quat_values[i], 0)):
            linear_accel[i, :] = acc_values[i, :] 
            continue

        try:
            rotation = R.from_quat(quat_values[i])
            gravity_sensor_frame = rotation.apply(gravity_world, inverse=True)
            linear_accel[i, :] = acc_values[i, :] - gravity_sensor_frame
        except ValueError:
             linear_accel[i, :] = acc_values[i, :]
             
    return linear_accel


# In[165]:


def quaternion_to_euler_from_row(row):
    x = row['rot_x']
    y = row['rot_y']
    z = row['rot_z']
    w = row['rot_w']

    # Roll (x-axis)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # Pitch (y-axis)
    sinp = 2 * (w * y - z * x)
    sinp = np.clip(sinp, -1.0, 1.0)
    pitch = np.arcsin(sinp)

    # Yaw (z-axis)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return pd.Series([roll, pitch, yaw])


# In[166]:


def compute_angular_acceleration(df, quat_cols=['rot_x', 'rot_y', 'rot_z', 'rot_w'], delta_t=1):
    all_dfs = []

    for seq_id, group in df.groupby('sequence_id'):
        group = group.copy()
        quats = group[quat_cols].values

        angular_velocities = []
        for i in range(len(quats)-1):
            q1 = R.from_quat(quats[i])
            q2 = R.from_quat(quats[i+1])
            dq = q1.inv() * q2
            omega = dq.as_rotvec() / delta_t
            angular_velocities.append(omega)

        angular_velocities = np.array(angular_velocities)
        
        # Handle cases with fewer than 2 points
        if len(angular_velocities) < 2:
            angular_acc = np.zeros((len(group), 3))
        else:
            angular_acc = np.diff(angular_velocities, axis=0) / delta_t
            angular_acc = np.vstack([np.zeros((2, 3)), angular_acc])  # Pad to match

        group[['gx', 'gy', 'gz']] = angular_acc
        all_dfs.append(group)

    return pd.concat(all_dfs, ignore_index=True)


# In[167]:


from sklearn.preprocessing import LabelEncoder
import pandas as pd
import pandas as pd
from sklearn.metrics import f1_score


class ParticipantVisibleError(Exception):
    """Errors raised here will be shown directly to the competitor."""
    pass


class CompetitionMetric:
    """Hierarchical macro F1 for the CMI 2025 challenge."""
    def __init__(self):
        self.target_gestures = [
            'Above ear - pull hair',
            'Cheek - pinch skin',
            'Eyebrow - pull hair',
            'Eyelash - pull hair',
            'Forehead - pull hairline',
            'Forehead - scratch',
            'Neck - pinch skin',
            'Neck - scratch',
        ]
        self.non_target_gestures = [
            'Write name on leg',
            'Wave hello',
            'Glasses on/off',
            'Text on phone',
            'Write name in air',
            'Feel around in tray and pull out an object',
            'Scratch knee/leg skin',
            'Pull air toward your face',
            'Drink from bottle/cup',
            'Pinch knee/leg skin'
        ]
        self.all_classes = self.target_gestures + self.non_target_gestures

    def calculate_hierarchical_f1(
        self,
        sol: pd.DataFrame,
        sub: pd.DataFrame
    ) -> float:

        # Validate gestures
        invalid_types = {i for i in sub['gesture'].unique() if i not in self.all_classes}
        if invalid_types:
            raise ParticipantVisibleError(
                f"Invalid gesture values in submission: {invalid_types}"
            )

        # Compute binary F1 (Target vs Non-Target)
        y_true_bin = sol['gesture'].isin(self.target_gestures).values
        y_pred_bin = sub['gesture'].isin(self.target_gestures).values
        f1_binary = f1_score(
            y_true_bin,
            y_pred_bin,
            pos_label=True,
            zero_division=0,
            average='binary'
        )

        # Build multi-class labels for gestures
        y_true_mc = sol['gesture'].apply(lambda x: x if x in self.target_gestures else 'non_target')
        y_pred_mc = sub['gesture'].apply(lambda x: x if x in self.target_gestures else 'non_target')

        # Compute macro F1 over all gesture classes
        f1_macro = f1_score(
            y_true_mc,
            y_pred_mc,
            average='macro',
            zero_division=0
        )
        return 0.5 * f1_binary + 0.5 * f1_macro


def score(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str
) -> float:
    """
    Compute hierarchical macro F1 for the CMI 2025 challenge.

    Expected input:
      - solution and submission as pandas.DataFrame
      - Column 'sequence_id': unique identifier for each sequence
      - 'gesture': one of the eight target gestures or "Non-Target"

    This metric averages:
    1. Binary F1 on SequenceType (Target vs Non-Target)
    2. Macro F1 on gesture (mapping non-targets to "Non-Target")

    Raises ParticipantVisibleError for invalid submissions,
    including invalid SequenceType or gesture values.


    Examples
    --------
    >>> import pandas as pd
    >>> row_id_column_name = "id"
    >>> solution = pd.DataFrame({'id': range(4), 'gesture': ['Eyebrow - pull hair']*4})
    >>> submission = pd.DataFrame({'id': range(4), 'gesture': ['Forehead - pull hairline']*4})
    >>> score(solution, submission, row_id_column_name=row_id_column_name)
    0.5
    >>> submission = pd.DataFrame({'id': range(4), 'gesture': ['Text on phone']*4})
    >>> score(solution, submission, row_id_column_name=row_id_column_name)
    0.0
    >>> score(solution, solution, row_id_column_name=row_id_column_name)
    1.0
    """
    # Validate required columns
    for col in (row_id_column_name, 'gesture'):
        if col not in solution.columns:
            raise ParticipantVisibleError(f"Solution file missing required column: '{col}'")
        if col not in submission.columns:
            raise ParticipantVisibleError(f"Submission file missing required column: '{col}'")

    metric = CompetitionMetric()
    return metric.calculate_hierarchical_f1(solution, submission) 
def score_from_le(y_true_le, y_pred_le, le):
    """
    Convert label-encoded predictions and ground truths to original gesture labels
    and compute the competition score.

    Parameters:
    - y_true_le: List or array of encoded true labels
    - y_pred_le: List or array of encoded predicted labels
    - le: Fitted LabelEncoder used to encode gestures

    Returns:
    - Float score (0.0 to 1.0) as per the CMI 2025 challenge metric
    """
    
    # Convert encoded values to original strings
    y_true = le.inverse_transform(y_true_le)
    y_pred = le.inverse_transform(y_pred_le)

    # Build DataFrames with fake row ids
    df_true = pd.DataFrame({
        "id": range(len(y_true)),
        "gesture": y_true
    })
    

    df_pred = pd.DataFrame({
        "id": range(len(y_pred)),
        "gesture": y_pred
    })

    # Use provided metric
    return score(df_true, df_pred, row_id_column_name="id")


# 

# In[168]:


import numpy as np
from scipy.spatial.transform import Rotation as R
def qcorrect(q_orig):
# Original quaternion: [x, y, z, w] (check your order!)
    
    # 180° rotation around Y
    q_flip = R.from_euler('y', 180, degrees=True).as_quat()  # returns [x, y, z, w]
    
    # Apply the rotation
    r_orig = R.from_quat(q_orig)
    r_flip = R.from_quat(q_flip)
    r_corrected = r_flip * r_orig   # quaternion multiplication
    
    q_corrected = r_corrected.as_quat()
    return q_corrected


# In[ ]:





# In[192]:


if train:
    data = pd.read_csv("train.csv")
   
# data.loc[data.sequence_type == "Non-Target", 'gesture'] = "Non-Target"
# else:
#     data = pd.read_csv("/kaggle/input/cmi-detect-behavior-with-sensor-data/test.csv")


# In[193]:


import pandas as pd
import numpy as np

def fill_nan_with_closest_sequence(df):
    filled_df = []
    
    for (subject, gesture), group in df.groupby(['subject', 'gesture']):
        seq_groups = {seq_id: seq for seq_id, seq in group.groupby('sequence_id')}
        
        for seq_id, seq in seq_groups.items():
            if seq[['rot_x','rot_y','rot_z','rot_w']].isna().any().any():
                target_len = len(seq)
                
                closest_seq_id, closest_seq = min(
                    ((sid, s) for sid, s in seq_groups.items() if sid != seq_id),
                    key=lambda x: abs(len(x[1]) - target_len),
                    default=(None, None)
                )
                
                if closest_seq is not None:
                    donor = closest_seq[['rot_x','rot_y','rot_z','rot_w']].values
                    idx_old = np.linspace(0, 1, len(donor))
                    idx_new = np.linspace(0, 1, target_len)
                    
                    # Resample donor to target length
                    donor_resampled = np.vstack([
                        np.interp(idx_new, idx_old, donor[:, j]) for j in range(4)
                    ]).T
                    
                    filled_values = seq[['rot_x','rot_y','rot_z','rot_w']].values
                    nan_mask = np.isnan(filled_values)
                    filled_values[nan_mask] = donor_resampled[nan_mask]
                    
                    # Normalize quaternions
                    norms = np.linalg.norm(filled_values, axis=1, keepdims=True)
                    norms[norms == 0] = 1.0
                    filled_values = filled_values / norms
                    
                    seq[['rot_x','rot_y','rot_z','rot_w']] = filled_values
            
            filled_df.append(seq)
    
    return pd.concat(filled_df).reset_index(drop=True)


# In[194]:



# In[ ]:





# In[195]:


cols = [f"rot_{i}" for i in "xyzw"]
mask = data.subject.isin(["SUBJ_045235", "SUBJ_019262"])

# Apply quaternion correction function
data.loc[mask, cols] = qcorrect(data.loc[mask, cols].values)
data.loc[mask,"acc_y"]*= -1


# In[196]:


data = data[["sequence_id","gesture","subject"]+[f"acc_{i}" for i in "xyz"]+[f"rot_{i}" for i in "xyzw"]]


# In[ ]:





# 

# In[ ]:





# 

# In[197]:


import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert
from typing import Tuple, List
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert
from typing import Tuple, List
if train:
    def compute_advanced_timeseries_features_df(
        df: pd.DataFrame,
        fs: float,
        gravity_lp_hz: float = 0.8,
        accel_cols: Tuple[str, ...] = ('acc_x', 'acc_y', 'acc_z'),
        quat_cols: Tuple[str, ...] = ('rot_x', 'rot_y', 'rot_z', 'rot_w'),
        sequence_col: str = 'sequence_id',
        bands: List[Tuple[float, float]] = [(0.5, 3.0), (3.0, 8.0), (8.0, 15.0)]
    ) -> pd.DataFrame:
        """
        Computes a rich set of instantaneous (per-sample) time-series features.
        This version correctly handles sequence_id assignment for all sequence lengths.
        """
        if sequence_col not in df.columns:
            raise ValueError(f"Sequence column '{sequence_col}' not found in DataFrame.")
    
        all_features = []
        for seq_id, group_df in df.groupby(sequence_col):
            # --- Setup ---
            features = pd.DataFrame(index=group_df.index)
    
            # FIX 1 of 2: Assign the sequence_id for the current group immediately.
            features[sequence_col] = seq_id
    
            if 'time' in group_df.columns:
                features['time'] = group_df['time']
            Ax, Ay, Az = [group_df[c].astype(float).values for c in accel_cols]
            qx, qy, qz, qw = [group_df[c].astype(float).values for c in quat_cols]
    
            if len(group_df) < 5:
                continue
    
            # --- 1. BASE FEATURES ---
            b_lp, a_lp = butter(2, gravity_lp_hz / (fs * 0.5), btype='low')
            # Filter only if the group is long enough for the gravity filter
            padlen_lp = 3 * (max(len(a_lp), len(b_lp)) - 1)
            if len(Ax) <= padlen_lp:
                continue
                
            Ax_lp, Ay_lp, Az_lp = [filtfilt(b_lp, a_lp, A) for A in (Ax, Ay, Az)]
            g_mag = np.sqrt(Ax_lp**2 + Ay_lp**2 + Az_lp**2) + 1e-9
            gx, gy, gz = Ax_lp/g_mag, Ay_lp/g_mag, Az_lp/g_mag
            a_dot_g = Ax*gx + Ay*gy + Az*gz
            Ax_h, Ay_h, Az_h = Ax - a_dot_g*gx, Ay - a_dot_g*gy, Az - a_dot_g*gz
            features['acc_vertical'] = a_dot_g
            features['acc_horizontal_mag'] = np.sqrt(Ax_h**2 + Ay_h**2 + Az_h**2)
            
            qn = np.sqrt(qw**2 + qx**2 + qy**2 + qz**2) + 1e-12
            qw, qx, qy, qz = qw/qn, qx/qn, qy/qn, qz/qn
            dq_w, dq_x, dq_y, dq_z = [np.gradient(q, 1/fs) for q in (qw, qx, qy, qz)]
            px = dq_w*(-qx) + dq_x*qw + dq_y*(-qz) - dq_z*(-qy)
            py = dq_w*(-qy) - dq_x*(-qz) + dq_y*qw + dq_z*(-qx)
            pz = dq_w*(-qz) + dq_x*(-qy) - dq_y*(-qx) + dq_z*qw
            features['omega_mag'] = 2.0 * np.sqrt(px**2 + py**2 + pz**2)
    
            # --- 2. FREQUENCY BANDS ---
            for low, high in bands:
                b, a = butter(4, [low / (fs*0.5), high / (fs*0.5)], btype='band')
                padlen = 3 * (max(len(a), len(b)) - 1)
                signal_to_filter = features['acc_horizontal_mag'].values
                
                if len(signal_to_filter) > padlen:
                    band_signal = filtfilt(b, a, signal_to_filter)
                else:
                    band_signal = np.zeros_like(signal_to_filter)
                features[f'ah_mag_band_{low}-{high}Hz'] = band_signal
    
            # --- 3. DERIVATIVES (JERK) ---
            dt = 1.0 / fs
            jerk_x, jerk_y, jerk_z = [np.gradient(A, dt) for A in (Ax, Ay, Az)]
            features['jerk_mag'] = np.sqrt(jerk_x**2 + jerk_y**2 + jerk_z**2)
            features['angular_jerk_mag'] = np.gradient(features['omega_mag'].values, dt)
    
            # --- 4. PHASE & INSTANTANEOUS FREQUENCY ---
            analytic_signal = hilbert(features['acc_horizontal_mag'].values)
            unwrapped_phase = np.unwrap(np.angle(analytic_signal))
            instantaneous_freq = (np.gradient(unwrapped_phase) / (2.0 * np.pi)) * fs
            features['inst_freq_ah'] = instantaneous_freq
    
            all_features.append(features)
    
        if not all_features:
            return pd.DataFrame()
    
        final_df = pd.concat(all_features)
        # FIX 2 of 2: The problematic assignment line is no longer needed.
        return final_df.reset_index(drop=True)
    ### Example Usage
    
    fs = 100.0  # Sampling frequency: 100 Hz
    
    advanced_features_df = compute_advanced_timeseries_features_df(
        df=data[["sequence_id"]+[f"acc_{i}" for i in "xyz"]+[f"rot_{i}" for i in "xyzw"]],
        fs=fs
    )
    data = pd.concat([data,advanced_features_df.drop(["sequence_id"],axis=1)],axis =1)
# # 3. Display and Verify the Shape
# print("--- Input vs. Output Shape ---")
# print(f"Advanced features shape: {advanced_features_df.shape}")

# print("\n--- List of All Generated Features ---")
# print(advanced_features_df.columns.tolist())

# print("\n--- Generated Advanced Features (First 5 Timesteps) ---")
# pd.set_option('display.width', 120) # Widen pandas output for clarity
# print(advanced_features_df.head())


# In[198]:


# data.shape


# In[199]:


columns =['acc_vertical', 'acc_horizontal_mag', 'omega_mag',
       'ah_mag_band_0.5-3.0Hz', 'ah_mag_band_3.0-8.0Hz',
       'ah_mag_band_8.0-15.0Hz', 'jerk_mag', 'angular_jerk_mag',
       'inst_freq_ah']


# In[200]:


demo = pd.read_csv("train_demographics.csv")


# In[201]:


data = data.merge(demo,on= 'subject',how = "left")


# In[ ]:





# In[ ]:





# In[179]:


# data[['acc_x', 'acc_y', 'acc_z']] = (
#     data.groupby('sequence_id')[['acc_x', 'acc_y', 'acc_z']]
#     .transform(lambda x: (x - x.mean()) / x.std())
# )


# In[180]:


# def augdata(data):
#     reqges = [
#         'Cheek - pinch skin', 'Forehead - pull hairline',
#         'Neck - scratch', 'Neck - pinch skin', 'Eyelash - pull hair',
#         'Eyebrow - pull hair', 'Forehead - scratch',
#         'Above ear - pull hair'
#     ]

#     all_new_rows = []

#     for gesture in reqges:
#         dataset = data[data.gesture == gesture]
#         mapping = list(dataset["sequence_id"].unique())

#         if len(mapping) < 2:
#             print(gesture, "skipped due to insufficient data")
#             continue

#         for i in range(100):
#             sampled = random.sample(mapping, 2)
#             phase1 = dataset[(dataset.sequence_id == sampled[0]) & (dataset.phase == "Transition")]
#             phase2 = dataset[(dataset.sequence_id == sampled[1]) & (dataset.phase == "Gesture")]
#             new_df = pd.concat([phase1, phase2])
#             new_df["sequence_id"] = [str(uuid4())] * len(new_df)
#             all_new_rows.append(new_df)

#         print(gesture, "completed")

#     result = pd.concat(all_new_rows, ignore_index=True)
#     return result
# /


# In[ ]:





# In[202]:


def compute_features_from_df(df, dt=0.1):
    df = df.copy()  # Avoid modifying original

    # Acceleration Magnitude
    df['acc_mag'] = np.sqrt(df['accx']**2 + df['accy']**2 + df['accz']**2)

    # Rotation Angle from Quaternion (in degrees)
    df['rot_angle'] = 2 * np.arccos(df['rot_w'].clip(-1, 1)) * 180 / np.pi  # clip for numerical stability

    # Jerk: derivative of acceleration
    df['jerk_x'] = df['accx'].diff() / dt
    df['jerk_y'] = df['accy'].diff() / dt
    df['jerk_z'] = df['accz'].diff() / dt
    df['jerk_mag'] = np.sqrt(df['jerk_x']**2 + df['jerk_y']**2 + df['jerk_z']**2)

    return df


# In[203]:


quat_cols = ['rot_x', 'rot_y', 'rot_z', 'rot_w']

# Replace rows with NaNs with [0, 0, 0, 1]})


# In[ ]:





# In[ ]:


if train:
    data[quat_cols] = data[quat_cols].fillna({ 
        'rot_x': 0.0, 
        'rot_y': 0.0, 
        'rot_z': 0.0, 
        'rot_w': 1.0 
    })
    data[['roll', 'pitch', 'yaw']] = data.apply(quaternion_to_euler_from_row, axis=1)
    
    linear_acc = remove_gravity_from_acc(data[["acc_x","acc_y","acc_z"]],data[["rot_x","rot_y","rot_z","rot_w"]])
    linearacc = pd.DataFrame(linear_acc,columns = ["accx","accy","accz"])
    data = pd.concat([data,linearacc],axis = 1)
    data = compute_angular_acceleration(data)
    data = compute_features_from_df(data)
    


# In[ ]:





# In[ ]:





# In[ ]:





# 

# In[ ]:





# In[ ]:


imu_feat = [ 'accx','accy','accz','gx','gy','gz','rot_x','rot_y','rot_z',"rot_w","roll","pitch",'yaw']


# In[ ]:


# def datasettodf(dataset):
#     all_rows = []
    
#     for idx in range(len(dataset)):
#         X, y,seq,phase = dataset[idx]  # X: shape (70, 13), y: scalar or int
#         X_np = X   # Convert tensor to numpy
#         for t in range(X_np.shape[0]):
#             row = {f'{imu_feat[j]}': X_np[t, j] for j in range(X_np.shape[1])}
#             row['timestep'] = t
#             row['sequence_id'] = seq
#             row['gesture'] = le.inverse_transform(y)
#             row['phase'] = phase
#             all_rows.append(row)
    
#     df = pd.DataFrame(all_rows)
#     return df


# In[ ]:


grad_features = ['alphax',"alphay","alphaz"]
featurestotake = ["gx","gy","gz"]
# grad_data = pd.DataFrame(index=data.index, columns=grad_features)

# Group and apply
def compute_gradients(group):
    values = group[featurestotake].values
    grads = np.gradient(values, axis=1)  # shape: (len(features), len(group))
    return pd.DataFrame(grads, columns=grad_features, index=group.index)

# Apply to each sequence_id
# grad_data = data.groupby('sequence_id', group_keys=False).apply(compute_gradients)

# # Assign the new gradient features
# data[grad_features] = grad_data


# In[ ]:


if train:
    le = LabelEncoder()
    le.fit_transform(data.gesture.unique())
        
    data = data.fillna(0)
    grad_data = pd.DataFrame(index=data.index, columns=grad_features)
    grad_data = data.groupby('sequence_id', group_keys=False).apply(compute_gradients)
    
    # # Assign the new gradient features
    data[grad_features] = grad_data
    sequences = logits.iloc[:,0].drop_duplicates().values
    data = data[data['sequence_id'].isin(sequences)]


# In[ ]:


# crossfeats = ['acc_y_x_rot_y_', 'acc_x_x_rot_x_', 'acc_x_x_acc_y_', 'acc_y_x_rot_z_', 'rot_x_x_rot_z_', 'acc_x_x_rot_z_', 'rot_z_x_rot_w_', 'acc_x_x_rot_w_', 'rot_x_x_rot_y_',  'acc_y_x_acc_z_',  'acc_x_x_acc_z_',  'rot_x_x_rot_w_',  'acc_z_x_rot_w_', 'acc_y_x_rot_w_', 'acc_y_x_rot_x_', 'acc_z_x_rot_x_', 'rot_y_x_rot_z_', 'acc_z_x_rot_y_']


# In[ ]:


# # Acceleration x Rotation / Acceleration x Acceleration / Rotation x Rotation features
# data["acc_y_x_rot_y_"] = data['accy'] * data["rot_y"]
# data["acc_x_x_rot_x_"] = data['accx'] * data["rot_x"]
# data["acc_x_x_acc_y_"] = data['accx'] * data["accy"]
# data["acc_y_x_rot_z_"] = data["accy"] * data["rot_z"]
# data["rot_x_x_rot_z_"] = data["rot_x"] * data["rot_z"]
# data["acc_x_x_rot_z_"] = data["accx"] * data["rot_z"]
# data["rot_z_x_rot_w_"] = data["rot_z"] * data['rot_w']
# data["acc_x_x_rot_w_"] = data["accx"] * data['rot_w']
# data["rot_x_x_rot_y_"] = data['rot_x'] * data["rot_y"]
# data["acc_y_x_acc_z_"] = data["accy"] * data["accz"]
# data["acc_x_x_acc_z_"] = data["accx"] * data["accz"]
# data["rot_x_x_rot_w_"] = data["rot_x"] * data["rot_w"]
# data["acc_z_x_rot_w_"] = data["accz"] * data["rot_w"]
# data["acc_y_x_rot_w_"] = data["accy"] * data["rot_w"]
# data["acc_y_x_rot_x_"] = data["accy"] * data["rot_x"]
# data["acc_z_x_rot_x_"] = data["accz"] * data["rot_x"]
# data["rot_y_x_rot_z_"] = data["rot_y"] * data["rot_z"]
# data["acc_z_x_rot_y_"] = data["accz"] * data["rot_y"]


# In[ ]:


imu_feat = ['accx','accy','accz','gx','gy','gz','rot_x','rot_y','rot_z',"rot_w","roll","pitch",'yaw']+grad_features+["acc_mag","rot_angle","jerk_x","jerk_y","jerk_z"] + columns


# In[ ]:


rot_feats = ['gx','gy','gz','rot_x','rot_y','rot_z',"rot_w","roll","pitch",'yaw',"omega_mag","angular_jerk_mag","rot_angle",'alphax',"alphay","alphaz"]


# In[ ]:





# In[ ]:





# In[ ]:


len(imu_feat)


# In[ ]:


columns


# In[ ]:


data =data.fillna(0)


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:


if train :
 class FastGestureDataset(Dataset):
    def __init__(self, mapping, data=data, imu_feat=imu_feat,logits =logits ,le=le, seq_len=200):
        self.seq_len = seq_len
        self.X_data = []
        self.Y_data = []
        self.logits = []
        self.subjs = []
        self.sequences = []
        # Preprocess once during init
        for i in range(len(mapping)):
            seq_id = mapping.iloc[i].sequence_id
        
            gesture = mapping.iloc[i].gesture
            self.subjs.append(data[data.sequence_id == seq_id].subject.iloc[0])
            self.sequences.append(seq_id)
            temp = data[data.sequence_id == seq_id][imu_feat]
            x_seq = temp.to_numpy()[-seq_len:]
            
            # Padding if shorter than required
            if len(x_seq) < seq_len:
                pad_width = seq_len - len(x_seq)
                x_seq = np.pad(x_seq, ((pad_width, 0), (0, 0)), mode='constant')
            if i%1000==0:
                print(i)
            
            self.X_data.append(x_seq)
            self.Y_data.append(le.transform([gesture])[0])
            # print(logits[logits["Unnamed: 0"] == seq_id ].iloc[0,1:].values)
            self.logits.append(logits[logits["Unnamed: 0"] == seq_id].iloc[0].logits)
        self.X_data = np.array(self.X_data, dtype=np.float32)
        self.Y_data = np.array(self.Y_data, dtype=np.int64)
        self.logits = np.array(self.logits)
        self.subjs = np.array(self.subjs)
        self.sequences = np.array(self.sequences)
    def __len__(self):
        return len(self.X_data)

    def __getitem__(self, idx):
        return self.X_data[idx],self.Y_data[idx],self.logits[idx],self.subjs[idx],self.sequences[idx]


# In[ ]:





# In[ ]:


data = data.fillna(0)


# In[ ]:


class FastGestureDatasettest(Dataset):
    def __init__(self, mapping, data, imu_feat=imu_feat, seq_len=200):
        self.seq_len = seq_len
        self.X_data = []
        self.seqs = []
        # Preprocess once during init
        for i in range(len(mapping)):
            seq_id = mapping.iloc[i].sequence_id
        
            temp = data[data.sequence_id == seq_id][imu_feat]
            x_seq = temp.to_numpy()[-seq_len:]
            
            # Padding if shorter than required
            if len(x_seq) < seq_len:
                pad_width = seq_len - len(x_seq)
                x_seq = np.pad(x_seq, ((pad_width, 0), (0, 0)), mode='constant')
            self.seqs.append(seq_id)
            self.X_data.append(x_seq)
        self.X_data = np.array(self.X_data, dtype=np.float32)
        self.seqs = np.array(self.seqs)
    def __len__(self):
        return len(self.X_data)

    def __getitem__(self, idx):
        return self.X_data[idx],self.seqs[idx]


# In[ ]:


if train:
    mapping = data[["sequence_id","gesture"]].drop_duplicates()
    datset = FastGestureDataset(mapping)

# else:
#     mapping = data[["sequence_id"]].drop_duplicates()
#     datset = FastGestureDatasettest(mapping)


# In[ ]:


le.classes_


# In[ ]:





# In[ ]:


len(imu_feat)


# In[ ]:





# In[ ]:





# In[ ]:


import torch
import torch.nn.functional as F

def distillation_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha=0.7):
    # Supervised loss
    ce_loss = F.cross_entropy(student_logits, labels)

    # Soft targets: KL Divergence between softened probabilities
    p = F.log_softmax(student_logits / temperature, dim=1)
    q = F.softmax(teacher_logits / temperature, dim=1)
    kl_loss = F.kl_div(p, q, reduction='batchmean') * (temperature ** 2)

    return alpha * ce_loss + (1 - alpha) * kl_loss


# In[ ]:


# def mixup_data( x, y, alpha=0.4):
#     '''Returns mixed inputs, pairs of targets, and lambda'''
#     if alpha > 0:
#         lam = np.random.beta(alpha, alpha)
#     else:
#         lam = 1

#     batch_size = y.size(0)
#     index = torch.randperm(batch_size).to(y.device)
#     mixed_x = lam * x + (1 - lam) * x[index]
#     y_a, y_b = y, y[index]

#     return mixed_tof, mixed_x, y_a, y_b, lam

# def mixup_criterion(criterion, pred, y_a, y_b, lam):
#     return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# In[ ]:


suben = LabelEncoder()
suben.fit_transform(data.subject)
# data.subject = suben.transform(data.subject)


# In[ ]:





# In[ ]:
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, Subset
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import StratifiedGroupKFold
from torch.optim.lr_scheduler import ReduceLROnPlateau
from joblib import Parallel, delayed
from tqdm import tqdm

# ===== GLOBALS =====
NUM_FOLDS = 10
NUM_GPUS = torch.cuda.device_count() or 1
EPOCHS = 70

# outputs across folds
foldmeans, foldstds = [], []
sequence_ids, y_pred, y_true = [], [], []

# ===== FOLD SPLITTING (GLOBAL) =====
def prepare_folds(dataset, suben):
    """Return fold indices for StratifiedGroupKFold"""
    targets = np.array([dataset[i][1] for i in range(len(dataset))])
    subjects = suben.transform(np.array([dataset[i][-2] for i in range(len(dataset))]))

    sgkf = StratifiedGroupKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=32)
    folds = list(sgkf.split(np.zeros(len(targets)), targets, groups=subjects))
    return folds


# ===== TRAINING LOOP FOR ONE FOLD =====
def train_fold(fold, train_idx, val_idx, dataset, device_id):
    torch.cuda.set_device(device_id)
    print(f"\n==== Fold {fold+1} on GPU {device_id} ====")

    # datasets
    train_subset = Subset(dataset, train_idx)
    val_subset = Subset(dataset, val_idx)

    # class weights
    targets = [label for _, label,_,_,_ in train_subset]
    class_labels = np.unique(targets)
    class_weights = compute_class_weight("balanced", classes=class_labels, y=targets)

    # loaders
    train_loader = DataLoader(train_subset, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=128, shuffle=False)

    # model + optimizer
    model = ModelVariant_GRU(num_classes=18).to(device_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=6)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights).float().to(device_id))

    # mean/std normalization
    all_data = []
    for i in range(len(dataset)):
        x, _,_,_,_ = dataset[i]
        all_data.append(torch.tensor(x))
    all_data = torch.cat(all_data, dim=0)
    mean, std = all_data.mean(dim=0).to(device_id), all_data.std(dim=0).to(device_id)
    foldmeans.append(mean.cpu())
    foldstds.append(std.cpu())

    best_score, stall = -float("inf"), 0
    print("training_started")

    # ===== EPOCH LOOP =====
    for epoch in tqdm(range(EPOCHS), desc=f"Fold {fold+1} epochs", position=fold, leave=False):
        model.train()
        total_loss = 0
        alpha = 0.5

        # ---- Training ----
        for X_batch, y_batch, logits, _, _ in train_loader:
            X_batch, y_batch, logits = X_batch.to(device_id), y_batch.to(device_id), logits.to(device_id)
            X_batch[torch.isnan(X_batch)] = 0
            X_batch = (X_batch - mean) / std

            optimizer.zero_grad()
            out = model(X_batch)
            loss = distillation_loss(out, logits, y_batch, alpha=alpha, temperature=3)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)

        # ---- Validation ----
        model.eval()
        val_loss, y_t1, y_t2 = 0.0, [], []
        with torch.no_grad():
            for X_batch, y_batch, logits, _, _ in val_loader:
                X_batch, y_batch, logits = X_batch.to(device_id), y_batch.to(device_id), logits.to(device_id)
                X_batch[torch.isnan(X_batch)] = 0
                X_batch = (X_batch - mean) / std

                out = model(X_batch)
                preds = out.argmax(dim=1)
                y_t1.extend(preds.cpu().numpy())
                y_t2.extend(y_batch.cpu().numpy())

                loss = distillation_loss(out, logits, y_batch, alpha=alpha, temperature=3)
                val_loss += loss.item()

        score = score_from_le(y_t2, y_t1, le)
        scheduler.step(score)

        if score - best_score > 1e-4:
            best_score = score
            torch.save(model.state_dict(), f"best_hybrid{fold}.pth")
            torch.save(optimizer.state_dict(), f"best_optim{fold}.pth")
            stall = 0
            tqdm.write(f"[Fold {fold+1}] Epoch {epoch}: score={score:.4f}, train_loss={avg_train_loss:.4f}, val_loss={val_loss/len(val_loader):.4f}")
        else:
            stall += 1

    # ===== FINAL EVAL =====
    model.load_state_dict(torch.load(f"best_hybrid{fold}.pth"))
    with torch.no_grad():
        for X_batch, y_batch, _, _, seq_id in val_loader:
            X_batch, y_batch = X_batch.to(device_id), y_batch.to(device_id)
            X_batch[torch.isnan(X_batch)] = 0
            X_batch = (X_batch - mean) / std

            out = model(X_batch)
            preds = out.argmax(dim=1)
            sequence_ids.extend(seq_id)
            y_pred.extend(preds.cpu().numpy())
            y_true.extend(y_batch.cpu().numpy())

    final_score = score_from_le(y_true, y_pred, le)
    tqdm.write(f"[Fold {fold+1}] Final score: {final_score:.4f}")
    return final_score


# ===== MAIN =====
def main(dataset, suben):
    folds = prepare_folds(dataset, suben)

    results = Parallel(n_jobs=NUM_GPUS)(
        delayed(train_fold)(fold, train_idx, val_idx, dataset, fold % NUM_GPUS)
        for fold, (train_idx, val_idx) in tqdm(enumerate(folds), total=NUM_FOLDS, desc="Training folds")
    )

    print("\nAll folds finished.")
    print("Scores per fold:", results)
    print("Mean score:", np.mean(results))


if __name__ == "__main__":
    main(datset, suben)  # pass your dataset + subject encoder


# In[ ]:


# from torch.utils.data import DataLoader, Subset
# from sklearn.model_selection import StratifiedGroupKFold
# from tqdm import tqdm
# import torch
# import numpy as np
# import torch.nn.functional as F
# from sklearn.utils.class_weight import compute_class_weight

# from torch.optim.lr_scheduler import ReduceLROnPlateau

# if train == 1:
#     foldmeans = []
#     foldstds = []
#     # Dataset & Target
#     dataset = datset
#     targets = np.array([dataset[i][1] for i in range(len(dataset))])
#     subjects = suben.transform(np.array([dataset[i][-2] for i in range(len(dataset))]))
    
    
#     # Stratified K-Fold
#     sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
#     sequence_ids = []
#     y_pred = []
#     y_true = []
#     logits = []
#     for fold, (train_idx, val_idx) in enumerate(sgkf.split(np.zeros(len(targets)), targets, groups=subjects)):
#         print(f"\n==== Fold {fold + 1} ====")        
  
#         stall = 0
#         model = ModelVariant_GRU(num_classes=18).to(device)
        
#         train_subset = Subset(dataset, train_idx)
#         val_subset = Subset(dataset, val_idx)
#         targets = [label for _, label,_,_,_ in train_subset]
#         class_labels = np.unique(targets)  # unique class labels
#         class_weights = compute_class_weight(class_weight='balanced',
#                                              classes=class_labels,
#                                              y=targets)
    
#         train_loader = DataLoader(train_subset, batch_size=128, shuffle=True)
#         val_loader = DataLoader(val_subset, batch_size=128, shuffle=False)
    
#         optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)
#         scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=6, verbose=True)
#         criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights).float().to(device))
#         all_data = []

#         for i in range(len(dataset)):
#             x, _,_,_,_ = dataset[i]   # x is (T, C)
#             all_data.append(torch.tensor(x))
        
#         all_data = torch.cat(all_data, dim=0)  # shape: (total_T, C)
        
#         mean = all_data.mean(dim=0)   # (C,)
#         foldmeans.append(mean)
#         std  = all_data.std(dim=0)    # (C,)
#         foldstds.append(std)
        
#         y_t1=[]
#         y_t2 =[]
#         best_score = -float("inf")
#         print("training_started")
#         mean,std = mean.to(device), std.to(device)
#         for epoch in range(50):
#             alpha = 0.5
    
#             model.train()
#             total_loss = 0
    
#             for X_batch, y_batch,logits,_,_ in train_loader:
#                 X_batch, y_batch,logits = X_batch.to(device), y_batch.to(device),logits.to(device)
#                 X_batch[torch.isnan(X_batch)] = 0
#                 X_batch = (X_batch-mean)/std
#                 optimizer.zero_grad()
#                 out = model(X_batch)
#                 loss = distillation_loss(out,logits,y_batch,alpha = alpha,temperature=3)
#                 loss.backward()
#                 optimizer.step()
    
#                 total_loss += loss.item()
    
#             avg_train_loss = total_loss / len(train_loader)
            
#             # if epoch % 10 == 0 and epoch != 0:
#             #     for param_group in optimizer.param_groups:
#             #         param_group['lr'] /= 2
    
#             # Validation
#             model.eval()
#             correct, total = 0, 0
#             val_loss = 0.0
#             y_t1=[]
#             y_t2 =[]
#             with torch.no_grad():
#                 for X_batch, y_batch,logits,_,_ in val_loader:
#                     X_batch, y_batch,logits = X_batch.to(device), y_batch.to(device),logits.to(device)
    
#                     X_batch[torch.isnan(X_batch)] = 0
#                     X_batch = (X_batch-mean)/std
                
#                     out = model(X_batch)
#                     preds = out.argmax(dim=1)
        
#                     y_t1.extend(preds.cpu().numpy())
#                     y_t2.extend(y_batch.cpu().numpy())
        
#                     loss = distillation_loss(out,logits,y_batch,alpha = alpha,temperature=3)
#                     val_loss += loss.item()
#             scheduler.step(score_from_le(y_t2,y_t1,le))
#             if  score_from_le(y_t2, y_t1,le)-best_score>1e-4:
#                 best_score = score_from_le(y_t2,y_t1,le)
#                 torch.save(model.state_dict(),f"best_hybrid{fold}.pth")
#                 torch.save(optimizer.state_dict(),f"best_optim.pth")
#                 stall = 0
#                 print(f"EPOCS{epoch}",score_from_le(y_t2, y_t1,le),"train_loss:",avg_train_loss,"val_los:",val_loss/len(val_loader))
#             else:
#                 stall+=1
#             # if stall >18:
#         #     model.load_state_dict(torch.load(f"best_hybrid{fold}.pth"))
#         #     optimizer.load_state_dict(torch.load(f"best_optim.pth"))
#         #     for param_group in optimizer.param_groups:
#         #         param_group['lr'] /= 10
#         #     stall = 0

#         model.load_state_dict(torch.load(f"best_hybrid{fold}.pth"))
#         with torch.no_grad():
#             for X_batch, y_batch,_,_,sequence_id in val_loader:
#                 X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#                 X_batch[torch.isnan(X_batch)] = 0
#                 X_batch = (X_batch-mean)/std
    
#                 out = model(X_batch)
#                 preds = out.argmax(dim=1)
#                 sequence_ids.extend(sequence_id)
#                 y_pred.extend(preds.cpu().numpy())
#                 y_true.extend(y_batch.cpu().numpy())
    
#         print(score_from_le(y_true, y_pred,le))
# else:
#     # submission = {}
#     # dataset = datset

  
#     # y_pred = []
#     # y_true = []
    
        
#     # stall = 0
#     model_ensemble = []
#     for i in range(10):
#         model = ModelVariant_GRU(num_classes=18).to(device)
#         model.load_state_dict(torch.load(f"/kaggle/input/10-folds-0-83-cv/best_hybrid{i}.pth",map_location = device))
#         model.eval()
#         model_ensemble.append(model)
  


# 

# In[ ]:

np.save("mean.npy",np.array(foldmeans))
np.save("std.npy",np.array(foldstds))

pd.DataFrame({
    "sequence_id":sequence_ids,
    "ytrue":y_true,
    "ypred":y_pred
}).to_csv("output.csv")


# In[ ]:


gesture = ['Above ear - pull hair', 'Cheek - pinch skin',
       'Drink from bottle/cup', 'Eyebrow - pull hair',
       'Eyelash - pull hair',
       'Feel around in tray and pull out an object',
       'Forehead - pull hairline', 'Forehead - scratch', 'Glasses on/off',
       'Neck - pinch skin', 'Neck - scratch', 'Pinch knee/leg skin',
       'Pull air toward your face', 'Scratch knee/leg skin',
       'Text on phone', 'Wave hello', 'Write name in air',
       'Write name on leg']


# In[ ]:


def predict(sequence: pl.DataFrame, demographics: pl.DataFrame) -> str:
    data = sequence.to_pandas()
    quat_cols = ['rot_x', 'rot_y', 'rot_z', 'rot_w']
    
    # Replace rows with NaNs with [0, 0, 0, 1]
    data[quat_cols] = data[quat_cols].fillna({ 
        'rot_x': 0.0, 
        'rot_y': 0.0, 
        'rot_z': 0.0, 
        'rot_w': 1.0 
    })
    
    data[['roll', 'pitch', 'yaw']] = data.apply(quaternion_to_euler_from_row, axis=1)
    linear_acc = remove_gravity_from_acc(data[["acc_x","acc_y","acc_z"]],data[["rot_x","rot_y","rot_z","rot_w"]])
    linearacc = pd.DataFrame(linear_acc,columns = ["accx","accy","accz"])
    data = pd.concat([data,linearacc],axis = 1)
    data = compute_angular_acceleration(data)
    data = compute_features_from_df(data)
    data = data.fillna(0)
    grad_data = pd.DataFrame(index=data.index, columns=grad_features)
    grad_data = data.groupby('sequence_id', group_keys=False).apply(compute_gradients)
    
    # # Assign the new gradient features
    data[grad_features] = grad_data
    data = data.fillna(0)
    mapping = data[["sequence_id"]].drop_duplicates()
    datset = FastGestureDatasettest(mapping,data)
    dataset = datset
    test_loader = DataLoader(dataset, batch_size=128, shuffle=False)
        
    for X_batch,seqids in test_loader:
        X_batch= X_batch.to(device)
        X_batch[torch.isnan(X_batch)] = 0
        out = model_ensemble[0](X_batch)
        for i in range(1,9):
            out+= model_ensemble[i](X_batch)
        preds = out.argmax(dim=1)
        preds = preds.detach().cpu().numpy()
        idx = preds
    return gesture[idx[0]] 


# In[ ]:


if not train:
    inference_server = kaggle_evaluation.cmi_inference_server.CMIInferenceServer(predict)
    
    if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
        inference_server.serve()
    else:
        inference_server.run_local_gateway(
            data_paths=(
                '/kaggle/input/cmi-detect-behavior-with-sensor-data/test.csv',
                '/kaggle/input/cmi-detect-behavior-with-sensor-data/test_demographics.csv',
            )
        )
        


# In[ ]:


# from torch.utils.data import DataLoader, Subset
# from sklearn.model_selection import StratifiedKFold
# from tqdm import tqdm
# import torch
# import numpy as np
# import torch.nn.functional as F
# from sklearn.utils.class_weight import compute_class_weight

# from torch.optim.lr_scheduler import ReduceLROnPlateau
# # Dataset & Target
# dataset = datset
# targets = np.array([dataset[i][1] for i in range(len(dataset))])


# # Stratified K-Fold
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# y_pred = []
# y_true = []

# for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(targets)), targets)):
#     print(f"\n==== Fold {fold + 1} ====")
    
#     stall = 0
#     model = ModelVariant_GRU(num_classes=18).to(device)
    
#     train_subset = Subset(dataset, train_idx)
#     val_subset = Subset(dataset, val_idx)
#     targets = [label for _, label,_ in train_subset]
#     class_labels = np.unique(targets)  # unique class labels
#     class_weights = compute_class_weight(class_weight='balanced',
#                                          classes=class_labels,
#                                          y=targets)

#     train_loader = DataLoader(train_subset, batch_size=128, shuffle=True)
#     val_loader = DataLoader(val_subset, batch_size=128, shuffle=False)

#     optimizer = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
#     scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=6, verbose=True)
#     criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights).float().to(device))
    
#     y_t1=[]
#     y_t2 =[]
#     best_score = -float("inf")
#     print("training_started")
#     for epoch in range(200):
#         alpha = 0.6

#         model.train()
#         total_loss = 0

#         for X_batch, y_batch,logits in train_loader:
#             X_batch, y_batch,logits = X_batch.to(device), y_batch.to(device),logits.to(device)
#             X_batch[torch.isnan(X_batch)] = 0
#             optimizer.zero_grad()
#             X_mix, y_a, y_b, lam ,index= mixup_data(X_batch, y_batch, alpha=0.2)
#             logits_a, logits_b = logits, logits[index]
#             out = model(X_mix)
#             loss1 = distillation_loss(out, logits_a, y_a, alpha=alpha, temperature=3)
#             loss2 = distillation_loss(out, logits_b, y_b, alpha=alpha, temperature=3)
#             loss = lam * loss1 + (1 - lam) * loss2
#             loss.backward()
#             optimizer.step()

#             total_loss += loss.item()

#         avg_train_loss = total_loss / len(train_loader)
        
#         # if epoch % 10 == 0 and epoch != 0:
#         #     for param_group in optimizer.param_groups:
#         #         param_group['lr'] /= 2

#         # Validation
#         model.eval()
#         correct, total = 0, 0
#         val_loss = 0.0
#         y_t1=[]
#         y_t2 =[]
#         with torch.no_grad():
#             for X_batch, y_batch,logits in val_loader:
#                 X_batch, y_batch,logits = X_batch.to(device), y_batch.to(device),logits.to(device)

#                 X_batch[torch.isnan(X_batch)] = 0

#                 out = model(X_batch)
#                 preds = out.argmax(dim=1)
    
#                 y_t1.extend(preds.cpu().numpy())
#                 y_t2.extend(y_batch.cpu().numpy())
    
#                 loss = distillation_loss(out,logits,y_batch,alpha = alpha,temperature=3)
#                 val_loss += loss.item()
#         scheduler.step(score_from_le(y_t2,y_t1))
#         if  score_from_le(y_t2, y_t1)-best_score>1e-2:
#             best_score = score_from_le(y_t2,y_t1)
#             torch.save(model.state_dict(),f"best_hybrid{fold}.pth")
#             torch.save(optimizer.state_dict(),f"best_optim.pth")
#             stall = 0
#             print(f"EPOCS{epoch}",score_from_le(y_t2, y_t1),"train_loss:",avg_train_loss,"val_los:",val_loss/len(val_loader))
#         else:
#             stall+=1
#         # if stall >18:
#         #     model.load_state_dict(torch.load(f"best_hybrid{fold}.pth"))
#         #     optimizer.load_state_dict(torch.load(f"best_optim.pth"))
#         #     for param_group in optimizer.param_groups:
#         #         param_group['lr'] /= 10
#         #     stall = 0

#     model.load_state_dict(torch.load(f"best_hybrid{fold}.pth"))
#     with torch.no_grad():
#         for X_batch, y_batch,_ in val_loader:
#             X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#             X_batch[torch.isnan(X_batch)] = 0
            

#             out = model(X_batch)
#             preds = out.argmax(dim=1)

#             y_pred.extend(preds.cpu().numpy())
#             y_true.extend(y_batch.cpu().numpy())

#     print(score_from_le(y_true, y_pred))
    


# In[ ]:


# logits[0]


# 

# In[ ]:


# logits =torch.tensor([-0.2574, -0.3861, -0.7101, -0.6217, -1.0293, -0.7472, -0.2308,  0.3771,
#          2.1321])


# temperatures = [1, 2, 4, 10]

# plt.figure(figsize=(10, 5))
# for T in temperatures:
#     probs = F.softmax(logits / T, dim=0).detach().numpy()
#     plt.plot(probs, label=f"T={T}", marker='o')

# plt.title("Softmax Distribution at Different Temperatures")
# plt.xlabel("Class")
# plt.ylabel("Probability")
# plt.legend()
# plt.grid(True)
# plt.show()


# In[ ]:


# from torch.utils.data import DataLoader, Subset
# from sklearn.model_selection import StratifiedKFold
# from tqdm import tqdm
# import torch
# import numpy as np
# import torch.nn.functional as F
# from sklearn.utils.class_weight import compute_class_weight

# sequence_labels = data.groupby("sequence_id")["gesture"].first()  # one label per sequence
# sequence_ids = sequence_labels.index.values
# labels = sequence_labels.values

# # STEP 2: Perform Stratified K-Fold on sequences
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
#     print(f"\n==== Fold {fold + 1} ====")

#     # STEP 3: Get sequence IDs for this fold
#     train_seq_ids = sequence_ids[train_idx]
#     val_seq_ids = sequence_ids[val_idx]

#     # STEP 4: Get full DataFrame slices
#     train_df = data[data["sequence_id"].isin(train_seq_ids)].reset_index(drop=True)
#     val_df = data[data["sequence_id"].isin(val_seq_ids)].reset_index(drop=True)
#     augmentation = augdata(train_df)
#     train_df = pd.concat([train_df,augmentation])
#     train_subset = FastGestureDataset(train_df[["sequence_id","gesture"]].drop_duplicates(),train_df)
#     val_subset = FastGestureDataset(val_df[["sequence_id","gesture"]].drop_duplicates(),val_df)
    
#     stall = 0
#     model = ModelVariant_GRU(num_classes=9).to(device)
#     targets = [label for _, label in train_subset]
#     class_labels = np.unique(targets)  # unique class labels
#     class_weights = compute_class_weight(class_weight='balanced',
#                                          classes=class_labels,
#                                          y=targets)

#     train_loader = DataLoader(train_subset, batch_size=128, shuffle=True)
#     val_loader = DataLoader(val_subset, batch_size=128, shuffle=False)

#     optimizer = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
#     criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights).float().to(device))
    
#     y_t1=[]
#     y_t2 =[]
#     best_score = -float("inf")
#     print("training_started")
#     for epoch in range(70):
#         model.train()
#         total_loss = 0

#         for X_batch, y_batch in train_loader:
#             X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#             X_batch[torch.isnan(X_batch)] = 0
#             optimizer.zero_grad()
#             out = model(X_batch)
#             loss = criterion(out, y_batch)
#             loss.backward()
#             optimizer.step()

#             total_loss += loss.item()

#         avg_train_loss = total_loss / len(train_loader)

#         if epoch % 10 == 0 and epoch != 0:
#             for param_group in optimizer.param_groups:
#                 param_group['lr'] /= 2

#         # Validation
#         model.eval()
#         correct, total = 0, 0
#         val_loss = 0.0
#         y_t1=[]
#         y_t2 =[]
#         with torch.no_grad():
#             for X_batch, y_batch in val_loader:
#                 X_batch, y_batch = X_batch.to(device), y_batch.to(device)

#                 X_batch[torch.isnan(X_batch)] = 0

#                 out = model(X_batch)
#                 preds = out.argmax(dim=1)
    
#                 y_t1.extend(preds.cpu().numpy())
#                 y_t2.extend(y_batch.cpu().numpy())
    
#                 loss = criterion(out, y_batch)
#                 val_loss += loss.item()
#         if best_score < score_from_le(y_t2, y_t1):
#             best_score = score_from_le(y_t2,y_t1)
#             torch.save(model.state_dict(),f"best_hybrid{fold}.pth")
#             torch.save(optimizer.state_dict(),f"best_optim.pth")
#             stall = 0
#             print(score_from_le(y_t2, y_t1))
#         else:
#             stall+=1
#         if stall >18:
#             model.load_state_dict(torch.load(f"best_hybrid{fold}.pth"))
#             optimizer.load_state_dict(torch.load(f"best_optim.pth"))
#             for param_group in optimizer.param_groups:
#                 param_group['lr'] /= 10
#             stall = 0

#     model.load_state_dict(torch.load(f"best_hybrid{fold}.pth"))
#     with torch.no_grad():
#         for X_batch, y_batch in val_loader:
#             X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#             X_batch[torch.isnan(X_batch)] = 0
            

#             out = model(X_batch)
#             preds = out.argmax(dim=1)

#             y_pred.extend(preds.cpu().numpy())
#             y_true.extend(y_batch.cpu().numpy())

#             loss = criterion(out, y_batch)
#             val_loss += loss.item()
#     print(score_from_le(y_true, y_pred))


# In[ ]:


# stall = 0
# model = ModelVariant_GRU(num_classes=9).to(device)
# targets = [label for _, label in train_subset]
# class_labels = np.unique(targets)  # unique class labels
# class_weights = compute_class_weight(class_weight='balanced',
#                                      classes=class_labels,
#                                      y=targets)

# train_loader = DataLoader(train_subset, batch_size=128, shuffle=True)
# val_loader = DataLoader(val_subset, batch_size=128, shuffle=False)

# optimizer = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
# criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights).float().to(device))

# y_t1=[]
# y_t2 =[]
# best_score = -float("inf")
# print("training_started")
# for epoch in range(70):
#     model.train()
#     total_loss = 0

#     for X_batch, y_batch in train_loader:
#         X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#         X_batch[torch.isnan(X_batch)] = 0
#         optimizer.zero_grad()
#         out = model(X_batch)
#         loss = criterion(out, y_batch)
#         loss.backward()
#         optimizer.step()

#         total_loss += loss.item()

#     avg_train_loss = total_loss / len(train_loader)

#     if epoch % 10 == 0 and epoch != 0:
#         for param_group in optimizer.param_groups:
#             param_group['lr'] /= 2

#     # Validation
#     model.eval()
#     correct, total = 0, 0
#     val_loss = 0.0
#     y_t1=[]
#     y_t2 =[]
#     with torch.no_grad():
#         for X_batch, y_batch in val_loader:
#             X_batch, y_batch = X_batch.to(device), y_batch.to(device)

#             X_batch[torch.isnan(X_batch)] = 0

#             out = model(X_batch)
#             preds = out.argmax(dim=1)

#             y_t1.extend(preds.cpu().numpy())
#             y_t2.extend(y_batch.cpu().numpy())

#             loss = criterion(out, y_batch)
#             val_loss += loss.item()
#     if best_score < score_from_le(y_t2, y_t1):
#         best_score = score_from_le(y_t2,y_t1)
#         torch.save(model.state_dict(),f"best_hybrid{fold}.pth")
#         torch.save(optimizer.state_dict(),f"best_optim.pth")
#         stall = 0
#         print(score_from_le(y_t2, y_t1))
#     else:
#         stall+=1
#     if stall >18:
#         model.load_state_dict(torch.load(f"best_hybrid{fold}.pth"))
#         optimizer.load_state_dict(torch.load(f"best_optim.pth"))
#         for param_group in optimizer.param_groups:
#             param_group['lr'] /= 10
#         stall = 0

# model.load_state_dict(torch.load(f"best_hybrid{fold}.pth"))
# with torch.no_grad():
#     for X_batch, y_batch in val_loader:
#         X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#         X_batch[torch.isnan(X_batch)] = 0
        

#         out = model(X_batch)
#         preds = out.argmax(dim=1)

#         y_pred.extend(preds.cpu().numpy())
#         y_true.extend(y_batch.cpu().numpy())

#         loss = criterion(out, y_batch)
#         val_loss += loss.item()
# print(score_from_le(y_true, y_pred))


# In[ ]:


# model.load_state_dict(torch.load(f"best_hybrid0.pth"))
# with torch.no_grad():
#     for X_batch, y_batch in val_loader:
#         X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#         X_batch[torch.isnan(X_batch)] = 0
        

#         out = model(X_batch)
#         preds = out.argmax(dim=1)

#         y_pred.extend(preds.cpu().numpy())
#         y_true.extend(y_batch.cpu().numpy())

#         loss = criterion(out, y_batch)
#         val_loss += loss.item()
# print(score_from_le(y_true, y_pred))


# In[ ]:


# len(y_pred,y_true)


# In[ ]:


# import torch
# import torch.nn as nn

# # Dictionary to store dead neuron stats
# dead_neuron_stats = {}

# # Hook function
# def count_dead_neurons_hook(module, input, output):
#     if isinstance(output, torch.Tensor):
#         total = output.numel()
#         dead = torch.sum(output == 0).item()
#         percent_dead = 100 * dead / total
#         dead_neuron_stats[module] = percent_dead

# # Register the hook for ReLU or Conv/FC layers
# def register_hooks(model):
#     for layer in model.modules():
#         if isinstance(layer, (nn.ReLU, nn.Conv2d, nn.Linear)):
#             layer.register_forward_hook(count_dead_neurons_hook)

# # Use with your model
# model.eval()  # Set model to eval mode
# register_hooks(model)

# # Forward pass with some sample input
# with torch.no_grad():
#     sample_input = torch.randn(128,200,13).to(next(model.parameters()).device)
#     model(sample_input)

# # Print stats
# for layer, percent_dead in dead_neuron_stats.items():
#     print(f"{layer}: {percent_dead:.2f}% dead neurons")


# In[ ]:


# from torch.utils.data import DataLoader, Subset
# from sklearn.model_selection import StratifiedKFold
# from tqdm import tqdm
# import torch
# import numpy as np
# import torch.nn as nn
# from sklearn.utils.class_weight import compute_class_weight

# # --- Mixup function ---
# def mixup_data(x, y, alpha=0.4):
#     if alpha > 0:
#         lam = np.random.beta(alpha, alpha)
#     else:
#         lam = 1

#     batch_size = x.size(0)
#     index = torch.randperm(batch_size).to(x.device)

#     mixed_x = lam * x + (1 - lam) * x[index]
#     y_a, y_b = y, y[index]
#     return mixed_x, y_a, y_b, lam

# # --- Your setup ---
# dataset = datset  # assuming this is already defined
# targets = np.array([dataset[i][1] for i in range(len(dataset))])
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# y_pred = []
# y_true = []

# for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(targets)), targets)):
#     print(f"\n==== Fold {fold + 1} ====")

#     model = ModelVariant_GRU(num_classes=9).to(device)

#     train_subset = Subset(dataset, train_idx)
#     val_subset = Subset(dataset, val_idx)
    
#     # Compute class weights
#     train_targets = [label for _, label in train_subset]
#     class_labels = np.unique(train_targets)
#     class_weights = compute_class_weight(class_weight='balanced', classes=class_labels, y=train_targets)

#     train_loader = DataLoader(train_subset, batch_size=128, shuffle=True)
#     val_loader = DataLoader(val_subset, batch_size=128, shuffle=False)

#     optimizer = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
#     criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights).float().to(device))

#     best_score = -float("inf")
#     print("training_started")

#     for epoch in range(70):
#         model.train()
#         total_loss = 0

#         for X_batch, y_batch in train_loader:
#             X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#             X_batch[torch.isnan(X_batch)] = 0

#             optimizer.zero_grad()

#             # === Apply Mixup ===
#             X_mix, y_a, y_b, lam = mixup_data(X_batch, y_batch, alpha=0.4)
#             out = model(X_mix)
#             loss = lam * criterion(out, y_a) + (1 - lam) * criterion(out, y_b)

#             loss.backward()
#             optimizer.step()

#             total_loss += loss.item()

#         avg_train_loss = total_loss / len(train_loader)

#         # Learning rate decay
#         if epoch % 10 == 0 and epoch != 0:
#             for param_group in optimizer.param_groups:
#                 param_group['lr'] /= 2

#         # === Validation ===
#         model.eval()
#         val_loss = 0.0
#         y_t1, y_t2 = [], []

#         with torch.no_grad():
#             for X_batch, y_batch in val_loader:
#                 X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#                 X_batch[torch.isnan(X_batch)] = 0

#                 out = model(X_batch)
#                 preds = out.argmax(dim=1)

#                 y_t1.extend(preds.cpu().numpy())
#                 y_t2.extend(y_batch.cpu().numpy())

#                 loss = criterion(out, y_batch)
#                 val_loss += loss.item()

#         # Save best model
#         current_score = score_from_le(y_t2, y_t1)
#         if best_score < current_score:
#             best_score = current_score
#             torch.save(model.state_dict(), f"best_hybrid{fold}.pth")
#             print(f"Epoch {epoch} - Best score updated: {best_score:.4f}")

#     # === Evaluation ===
#     model.load_state_dict(torch.load(f"best_hybrid{fold}.pth"))
#     with torch.no_grad():
#         for X_batch, y_batch in val_loader:
#             X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#             X_batch[torch.isnan(X_batch)] = 0

#             out = model(X_batch)
#             preds = out.argmax(dim=1)

#             y_pred.extend(preds.cpu().numpy())
#             y_true.extend(y_batch.cpu().numpy())

#     print(f"Fold {fold+1} Final Score: {score_from_le(y_true, y_pred):.4f}")


# In[ ]:


# from torch.optim.lr_scheduler import CosineAnnealingLR

# # optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# # for epoch in range(100):
# #     scheduler.step()  # update LR


# In[ ]:


# from tqdm import tqdm
# import torch.nn as nn
# from sklearn.utils.class_weight import compute_class_weight
# classes = np.unique(le.transform(mapping.gesture))
# class_weights = compute_class_weight('balanced', classes=classes, y=le.transform(mapping.gesture))
# model = ModelVariant_GRU(num_classes=9).to(device)

# train_subset = Subset(dataset, train_idx)
# val_subset = Subset(dataset, val_idx)

# train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
# val_loader = DataLoader(val_subset, batch_size=128, shuffle=False)

# optimizer = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
# criterion = nn.CrossEntropyLoss()

# best_score = -float("inf")
# print("Training started...\n")

# for epoch in range(100):
#     model.train()
#     total_train_loss = 0
#     train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/10 [Train]", leave=False)

#     for X_batch, y_batch in train_bar:
#         X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#         X_batch = torch.nan_to_num(X_batch, nan=0.0)

#         optimizer.zero_grad()
#         out,out1= model(X_batch)
#         binary_labels = (y_batch == 8).float() 
#         loss = 0.5*criterion(out, y_batch) + 0.5*nn.BCEWithLogitsLoss()(out1.squeeze(1),binary_labels)
#         loss.backward()
#         optimizer.step()

#         total_train_loss += loss.item()
#         train_bar.set_postfix(train_loss=loss.item())

#     avg_train_loss = total_train_loss / len(train_loader)

#     # Reduce LR every 10 epochs (useless here since epochs=10)
#     if epoch % 10 == 0 and epoch != 0:
#         for param_group in optimizer.param_groups:
#             param_group['lr'] /= 10
#     # Validation
#     model.eval()
#     y_t1, y_t2 = [], []
#     val_loss = 0.0

#     val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/10 [Val]", leave=False)
#     with torch.no_grad():
#         for X_batch, y_batch in val_bar:
#             X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#             X_batch = torch.nan_to_num(X_batch, nan=0.0)

#             out,out1= model(X_batch)
#             binary_labels = (y_batch == 8).float() 
#             loss = 0.5*criterion(out, y_batch) + 0.5*nn.BCEWithLogitsLoss()(out1.squeeze(1),binary_labels)
#             preds = out.argmax(dim=1)
#             y_t1.extend(preds.cpu().numpy())
#             y_t2.extend(y_batch.cpu().numpy())

#             loss = criterion(out, y_batch)
#             val_loss += loss.item()
#             val_bar.set_postfix(val_loss=loss.item())

#     scored = score_from_le(list(y_t2), list(y_t1))
#     print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f} | Val Loss={val_loss:.4f} | Score={scored:.4f}")

#     if scored > best_score:
#         best_score = scored
#         torch.save(model.state_dict(), f"best_hybrid_fold{fold}.pth")
#         print(f"✅ Best model saved for fold {fold} at epoch {epoch+1} with score {scored:.4f}")

# # Evaluation
# print("\nEvaluating best model...")
# model.load_state_dict(torch.load(f"best_hybrid_fold{fold}.pth"))

# y_pred = []
# y_true = []
# val_loss = 0.0

# with torch.no_grad():
#     for X_batch, y_batch in tqdm(val_loader, desc="Final Eval"):
#         X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#         X_batch = torch.nan_to_num(X_batch, nan=0.0)

#         out,out1= model(X_batch)
#         binary_labels = (y_batch == 8).float() 
#         loss = 0.5*criterion(out, y_batch) + 0.5*nn.BCEWithLogitsLoss()(out1.squeeze(1),binary_labels)
#         preds = out.argmax(dim=1)

#         y_pred.extend(preds.cpu().numpy())
#         y_true.extend(y_batch.cpu().numpy())

#         loss = criterion(out, y_batch)
#         val_loss += loss.item()

# final_score = score_from_le(y_true, y_pred)
# print(f"\nFinal Validation Score: {final_score:.4f}")


# In[ ]:


# le.classes_


# In[ ]:


# for epoch in range(100):
#     model.train()
#     total_train_loss = 0
#     train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/10 [Train]", leave=False)

#     for X_batch, y_batch in train_bar:
#         X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#         X_batch = torch.nan_to_num(X_batch, nan=0.0)

#         optimizer.zero_grad()
#         out= model(X_batch)
#         loss = criterion(out, y_batch)
#         loss.backward()
#         optimizer.step()

#         total_train_loss += loss.item()
#         train_bar.set_postfix(train_loss=loss.item())

#     avg_train_loss = total_train_loss / len(train_loader)

#     # Reduce LR every 10 epochs (useless here since epochs=10)
#     if epoch % 10 == 0 and epoch != 0:
#         for param_group in optimizer.param_groups:
#             param_group['lr'] /= 2

#     # Validation
#     model.eval()
#     y_t1, y_t2 = [], []
#     val_loss = 0.0

#     val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/10 [Val]", leave=False)
#     with torch.no_grad():
#         for X_batch, y_batch in val_bar:
#             X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#             X_batch = torch.nan_to_num(X_batch, nan=0.0)

#             out = model(X_batch)
#             preds = out.argmax(dim=1)

#             y_t1.extend(preds.cpu().numpy())
#             y_t2.extend(y_batch.cpu().numpy())

#             loss = criterion(out, y_batch)
#             val_loss += loss.item()
#             val_bar.set_postfix(val_loss=loss.item())

#     scored = score_from_le(list(y_t2), list(y_t1))
#     print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f} | Val Loss={val_loss:.4f} | Score={scored:.4f}")

#     if scored > best_score:
#         best_score = scored
#         torch.save(model.state_dict(), f"best_hybrid_fold{fold}.pth")
#         print(f"✅ Best model saved for fold {fold} at epoch {epoch+1} with score {scored:.4f}")

# # Evaluation
# print("\nEvaluating best model...")
# model.load_state_dict(torch.load(f"best_hybrid_fold{fold}.pth"))

# y_pred = []
# y_true = []
# val_loss = 0.0

# with torch.no_grad():
#     for X_batch, y_batch in tqdm(val_loader, desc="Final Eval"):
#         X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#         X_batch = torch.nan_to_num(X_batch, nan=0.0)

#         out= model(X_batch)
#         preds = out.argmax(dim=1)

#         y_pred.extend(preds.cpu().numpy())
#         y_true.extend(y_batch.cpu().numpy())

#         loss = criterion(out, y_batch)
#         val_loss += loss.item()

# final_score = score_from_le(y_true, y_pred)
# print(f"\nFinal Validation Score: {final_score:.4f}")


# In[ ]:




