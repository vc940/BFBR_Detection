from models import ConvLSTMModel,MetaFeatureExtractor, MultiScaleConv1d, ResidualSEBlock, AttentionLayer
import torch.nn as nn
import torch

class FusionNet(nn.Module):
    def __init__(self, channelA, channelB, output):
        super().__init__()
        self.output_shape = output
        self.model= nn.Sequential(
            nn.Linear(channelA+channelB,512,bias = False),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512,256,bias = False),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256,self.output_shape),
        )
    def forward(self,ch1,ch2):
        # print(f"Shape of ch1 : {ch1.shape}")
        # print(f"Shape of ch2 : {ch2.shape}")
        # print(f"Shape of ch3 : {ch3.shape}")
        x = torch.concat([ch1, ch2], dim=2)  # (B, T, C)
        B, T, C = x.shape
        x_flat = x.view(B * T, C)
        x_flat = self.model(x_flat)
        x_flat = x_flat.view(B, T, self.output_shape)
        return x_flat

class ModelVariant_GRU(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        num_channels = 18 # Hardcoded for IMU data        
        self.meta_extractor = MetaFeatureExtractor()
        self.meta_dense = nn.Sequential(
            nn.Linear(90, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.tof_branch = ConvLSTMModel()   
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    MultiScaleConv1d(1, 12, kernel_sizes=[3, 5, 7]),
                    ResidualSEBlock(36, 48, 3, dropout=0.3, demo_dim=None),
                    ResidualSEBlock(48, 48, 3, dropout=0.3, demo_dim=None),
                )
                for _ in range(num_channels)
            ]
        )
        self.bigru = nn.GRU(
            input_size= 864,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.channel_fuser = nn.Sequential(
            nn.Conv1d(864, 864, kernel_size=1),
            nn.BatchNorm1d(864),
            nn.ReLU()
        )
        self.fusion_layer = FusionNet(256,128,128)
        self.attention_pooling = AttentionLayer(128)

        self.head_1 = nn.Sequential(
            nn.Linear(160, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        
            nn.Linear(64, num_classes),
        )

        self.head_2 = nn.Sequential(
            nn.Linear(256 + 32, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 1),  # For regression task
        )

    def forward(self, tof_data, x: torch.Tensor, demo):

        tof_features = self.tof_branch(tof_data)
        meta = self.meta_extractor(x)
        meta_proj = self.meta_dense(meta)
        branch_outputs = []
        for i in range(x.shape[2]):
            channel_input = x[:, :, i].unsqueeze(1)
            processed = self.branches[i][0](channel_input)  # MultiScaleConv1d
            processed = self.branches[i][1](processed, demo)  # ResidualSEBlock w/ demo
            processed = self.branches[i][2](processed, demo)
            branch_outputs.append(processed.transpose(1, 2))
        x = torch.cat(branch_outputs, dim=2)
        x = x.transpose(1, 2)       # [B, T, 624]
        x = self.channel_fuser(x)  # [B, 624, T] → conv → [B, 624, T]
        combined = x.transpose(1, 2)    
        
        gru_out, _ = self.bigru(combined)  # (B, L/k, 256)

        combined_output = self.fusion_layer(gru_out,tof_features)
        combined_output = self.attention_pooling(combined_output)  # (B, 256)
        fused = torch.cat([combined_output, meta_proj], dim=1)
        z1 = self.head_1(fused)
        # z2 = self.head_2(fused)
        return z1