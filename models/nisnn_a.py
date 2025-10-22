import torch
import torch.nn as nn
from .nilif import NiLIF
from .attention import ConvSeqAttention

class NiSNN_A(nn.Module):
    """
    A complete implementation of the NiSNN-A model architecture.
    """
    def __init__(self, num_classes, C=22, S=20, T=20, threshold=1.0, decay_constant=0.9):
        super(NiSNN_A, self).__init__()

        # Spiking Encoder
        self.conv1 = nn.Conv2d(C, 32, kernel_size=(1, 5), padding='same', bias=False)
        self.lif1 = NiLIF(time_steps=T, threshold=threshold, decay_constant=decay_constant)
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 2))  # Pool only in time dimension

        # Residual connection
        self.residual_pool = nn.MaxPool2d(kernel_size=(1, 2))

        # Spiking Classifier
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3, 3), padding='same', bias=False)
        self.lif2 = NiLIF(time_steps=T//2, threshold=threshold, decay_constant=decay_constant)

        # Attention Mechanism
        self.attention = ConvSeqAttention(in_channels=64, seq_len=S, d=8)

        self.pool2 = nn.AdaptiveAvgPool2d((S//2, T//4))

        # Fully Connected Layers
        self.flatten = nn.Flatten()
        # Calculate the flattened size after convolutions and pooling
        flat_size = 64 * (S // 2) * (T // 4)
        self.fc1 = nn.Linear(flat_size, 64)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        """
        x: Input tensor of shape (B, C, S, T)
        """
        B, C, S, T_in = x.shape
        
        # Spiking Encoder
        residual = self.residual_pool(x)
        x = self.conv1(x)
        
        # Apply NiLIF across time dimension for each spatial location
        # Reshape to (B*S, C, T) to process each spatial location independently
        x_reshaped = x.permute(0, 2, 1, 3).contiguous()  # (B, S, C, T)
        x_reshaped = x_reshaped.view(B * S, x.shape[1], T_in)  # (B*S, C, T)
        
        x_processed = self.lif1(x_reshaped)  # Apply NiLIF neuron
        
        # Reshape back to (B, S, C, T) then to (B, C, S, T)
        x_processed = x_processed.view(B, S, x.shape[1], T_in).permute(0, 2, 1, 3).contiguous()
        
        x = self.pool1(x_processed)

        # Add residual connection
        if x.shape == residual.shape:
            x = x + residual

        # Spiking Classifier
        x = self.conv2(x)
        B, C_out, S_out, T_out = x.shape
        
        # Apply NiLIF again
        x_reshaped = x.permute(0, 2, 1, 3).contiguous()  # (B, S_out, C_out, T_out)
        x_reshaped = x_reshaped.view(B * S_out, C_out, T_out)  # (B*S_out, C_out, T_out)
        
        x_processed = self.lif2(x_reshaped)  # Apply NiLIF neuron
        
        # Reshape back
        x_processed = x_processed.view(B, S_out, C_out, T_out).permute(0, 2, 1, 3).contiguous()

        # Attention
        x = self.attention(x_processed)

        x = self.pool2(x)

        # Fully Connected Layers
        x = self.flatten(x)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x