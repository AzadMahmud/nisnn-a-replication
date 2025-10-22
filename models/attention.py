import torch
import torch.nn as nn

class ConvSeqAttention(nn.Module):
    """
    A simplified implementation of the Convolutional Sequence Attention.
    """
    def __init__(self, in_channels, seq_len, d=8):
        super(ConvSeqAttention, self).__init__()
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.d = d
        
        # Using 1x1 convolutions to generate query, key, and value
        self.query_conv = nn.Conv2d(in_channels, in_channels // d, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // d, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)
        self.alpha = nn.Parameter(torch.ones(1))

    def forward(self, x):
        """
        x: Input tensor of shape (batch_size, channels, seq_len, features)
           (B, C, S, T) in the paper's notation
        """
        batch_size, C, S, T = x.shape

        # Generate Query, Key, and Value
        q = self.query_conv(x)  # (B, C//d, S, T)
        k = self.key_conv(x)    # (B, C//d, S, T)
        v = self.value_conv(x)  # (B, C, S, T)

        # For simplicity, we'll apply attention across the feature dimension (T)
        # Reshape to (B*C*S, C//d, T) for query and key
        q_reshaped = q.permute(0, 2, 1, 3).contiguous().view(batch_size * S, C // self.d, T)  # (B*S, C//d, T)
        k_reshaped = k.permute(0, 2, 1, 3).contiguous().view(batch_size * S, C // self.d, T)  # (B*S, C//d, T)
        v_reshaped = v.permute(0, 2, 1, 3).contiguous().view(batch_size * S, C, T)            # (B*S, C, T)

        # Compute attention scores: q * k^T
        # (B*S, C//d, T) @ (B*S, T, C//d) -> (B*S, C//d, C//d)
        attention_scores = torch.bmm(q_reshaped, k_reshaped.transpose(1, 2))
        
        # Scale attention scores
        attention_scores = attention_scores / (T ** 0.5)
        
        A = self.softmax(attention_scores)

        # Apply attention to values
        # For simplicity, we'll just take the first C//d channels of v to match A dimensions
        v_subset = v_reshaped[:, :C//self.d, :]  # Take first C//d channels
        # (B*S, C//d, C//d) @ (B*S, C//d, T) -> (B*S, C//d, T)
        attended_values = torch.bmm(A, v_subset)

        # Reshape back to (B, S, C//d, T) then to (B, C//d, S, T)
        attended_values = attended_values.view(batch_size, S, C // self.d, T).permute(0, 2, 1, 3).contiguous()

        # Expand to match original channel dimension
        # Simply repeat the attended values to match the original channel count
        factor = C // (C // self.d)
        attended_values_expanded = attended_values.repeat(1, factor, 1, 1)
        
        # If there's a remainder, pad with zeros
        if attended_values_expanded.size(1) < C:
            padding = torch.zeros(batch_size, C - attended_values_expanded.size(1), S, T, 
                                device=attended_values.device, dtype=attended_values.dtype)
            attended_values_expanded = torch.cat([attended_values_expanded, padding], dim=1)
        elif attended_values_expanded.size(1) > C:
            attended_values_expanded = attended_values_expanded[:, :C, :, :]

        # Apply residual connection
        output = self.alpha * attended_values_expanded + x
        
        return output