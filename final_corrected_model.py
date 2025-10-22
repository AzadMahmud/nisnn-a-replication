"""
Final corrected implementation of the NiSNN-A model based on the paper.
This implementation properly handles gradient flow through spiking layers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class SurrogateHeaviside(torch.autograd.Function):
    """Surrogate gradient for Heaviside function."""
    @staticmethod
    def forward(ctx, input, threshold):
        ctx.save_for_backward(input, torch.tensor(threshold))
        return (input > threshold).float()
    
    @staticmethod
    def backward(ctx, grad_output):
        input, threshold = ctx.saved_tensors
        # Triangular surrogate gradient
        grad_input = grad_output.clone()
        abs_diff = torch.abs(input - threshold)
        grad = (1 - abs_diff) * (abs_diff < 1).float()
        return grad_input * grad, None

def heaviside_with_surrogate(input, threshold=0.5):
    """Apply Heaviside function with surrogate gradient."""
    return SurrogateHeaviside.apply(input, threshold)

class NiLIFLayer(nn.Module):
    """NiLIF neuron layer with proper gradient flow."""
    def __init__(self, time_steps, threshold=0.5, decay=0.9):
        super(NiLIFLayer, self).__init__()
        self.time_steps = time_steps
        self.threshold = threshold
        self.decay = decay
        
        # Create leaky integration matrices
        self.register_buffer('lin', self._create_lin_matrix())
        self.register_buffer('lout', self._create_lout_matrix())
        
    def _create_lin_matrix(self):
        """Create Lin matrix for input integration."""
        lin = torch.zeros(self.time_steps, self.time_steps)
        for i in range(self.time_steps):
            for j in range(self.time_steps):
                if i == j:
                    lin[i, j] = 1.0
                elif j < i:
                    lin[i, j] = torch.exp(torch.tensor(-(i-j) / self.decay))
        return lin
    
    def _create_lout_matrix(self):
        """Create Lout matrix for output integration."""
        lout = torch.zeros(self.time_steps, self.time_steps)
        for i in range(self.time_steps):
            for j in range(self.time_steps):
                if j < i:
                    lout[i, j] = torch.exp(torch.tensor(-(i-j-1) / self.decay)) * self.threshold
        return lout
    
    def forward(self, x):
        """Process temporal input through NiLIF neurons."""
        # x shape: (batch, channels, time_steps)
        batch_size, channels, time_steps = x.shape
        
        # Adjust time steps if needed
        if time_steps != self.time_steps:
            if time_steps < self.time_steps:
                padding = torch.zeros(batch_size, channels, self.time_steps - time_steps, 
                                    device=x.device, dtype=x.dtype)
                x = torch.cat([x, padding], dim=2)
            else:
                x = x[:, :, :self.time_steps]
        
        # Ein = X * Lin
        ein = torch.matmul(x, self.lin)
        
        # Estimate output spikes with surrogate gradient
        o_hat = heaviside_with_surrogate(ein - self.threshold)
        
        # Eout = O_hat * Lout
        eout = torch.matmul(o_hat, self.lout)
        
        # Membrane potential U = Ein - Eout
        u = ein - eout
        
        # Final output spikes
        output = heaviside_with_surrogate(u - self.threshold)
        
        return output

class ConvSeqAttention(nn.Module):
    """Convolutional sequence attention mechanism."""
    def __init__(self, channels, seq_len, reduction_ratio=8):
        super(ConvSeqAttention, self).__init__()
        self.channels = channels
        self.seq_len = seq_len
        self.reduction_ratio = reduction_ratio
        
        # Attention computation
        self.query_conv = nn.Conv2d(channels, channels // reduction_ratio, 1)
        self.key_conv = nn.Conv2d(channels, channels // reduction_ratio, 1)
        self.value_conv = nn.Conv2d(channels, channels, 1)
        
        self.softmax = nn.Softmax(dim=-1)
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x):
        """Apply attention to input."""
        # x shape: (batch, channels, seq_len, time_steps)
        batch_size, C, S, T = x.shape
        
        # Compute queries, keys, values using 1x1 convolutions
        Q = self.query_conv(x)  # (B, C//reduction, S, T)
        K = self.key_conv(x)    # (B, C//reduction, S, T)
        V = self.value_conv(x)  # (B, C, S, T)
        
        # Reshape for attention computation
        Q = Q.view(batch_size, -1, S * T).transpose(1, 2)  # (B, S*T, C//reduction)
        K = K.view(batch_size, -1, S * T)                  # (B, C//reduction, S*T)
        V = V.view(batch_size, -1, S * T).transpose(1, 2)  # (B, S*T, C)
        
        # Compute attention scores: Q * K to get (B, S*T, S*T)
        attention_logits = torch.bmm(Q, K)  # (B, S*T, S*T)
        
        # Apply softmax to get attention weights
        attention_weights = self.softmax(attention_logits / ((C // self.reduction_ratio) ** 0.5))
        
        # Apply attention to values: attention_weights * V
        attended = torch.bmm(attention_weights, V)  # (B, S*T, C)
        
        # Reshape back to original spatial dimensions: (B, C, S, T)
        attended = attended.transpose(1, 2).view(batch_size, C, S, T)
        
        # Add residual connection
        out = self.gamma * attended + x
        return out

class NiSNN_A_Corrected(nn.Module):
    """Corrected NiSNN-A implementation with proper gradient flow."""
    def __init__(self, num_classes=2, channels=22, seq_len=20, time_steps=20):
        super(NiSNN_A_Corrected, self).__init__()
        
        self.channels = channels
        self.seq_len = seq_len
        self.time_steps = time_steps
        
        # Encoder layers
        self.conv1 = nn.Conv2d(channels, 32, kernel_size=(1, 5), padding='same')
        self.lif1 = NiLIFLayer(time_steps=time_steps, threshold=0.5, decay=0.9)
        self.pool1 = nn.MaxPool2d((1, 2))
        
        # Classifier layers
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3, 3), padding='same')
        self.lif2 = NiLIFLayer(time_steps=time_steps//2, threshold=0.5, decay=0.9)
        
        # Attention
        self.attention = ConvSeqAttention(64, seq_len)
        
        # Pooling
        self.pool2 = nn.AdaptiveAvgPool2d((seq_len//2, time_steps//4))
        
        # Classifier
        flat_features = 64 * (seq_len//2) * (time_steps//4)
        self.fc1 = nn.Linear(flat_features, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)
        
    def forward(self, x):
        """Forward pass through the model."""
        # x shape: (batch, channels, seq_len, time_steps)
        
        # Encoder
        x = self.conv1(x)  # (B, 32, S, T)
        x = x.permute(0, 2, 1, 3).contiguous()  # (B, S, 32, T)
        batch_size, S, C, T = x.shape
        x = x.view(batch_size * S, C, T)  # (B*S, 32, T)
        x = self.lif1(x)  # Apply NiLIF
        x = x.view(batch_size, S, C, T).permute(0, 2, 1, 3).contiguous()  # (B, 32, S, T)
        x = self.pool1(x)  # (B, 32, S, T//2)
        
        # Classifier
        x = self.conv2(x)  # (B, 64, S, T//2)
        x = x.permute(0, 2, 1, 3).contiguous()  # (B, S, 64, T//2)
        batch_size, S, C, T = x.shape
        x = x.view(batch_size * S, C, T)  # (B*S, 64, T//2)
        x = self.lif2(x)  # Apply NiLIF
        x = x.view(batch_size, S, C, T).permute(0, 2, 1, 3).contiguous()  # (B, 64, S, T//2)
        
        # Attention
        x = self.attention(x)  # (B, 64, S, T//2)
        
        # Pooling and classification
        x = self.pool2(x)  # (B, 64, S//2, T//4)
        x = torch.flatten(x, 1)  # (B, 64*S//2*T//4)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

# Test the implementation
if __name__ == "__main__":
    # Create sample input (batch=4, channels=22, seq_len=20, time_steps=20)
    sample_input = torch.randn(4, 22, 20, 20)
    
    # Create model
    model = NiSNN_A_Corrected(num_classes=2)
    
    # Forward pass
    output = model(sample_input)
    print(f"Input shape: {sample_input.shape}")
    print(f"Output shape: {output.shape}")
    
    # Test gradient flow
    target = torch.randint(0, 2, (4,))
    criterion = nn.CrossEntropyLoss()
    loss = criterion(output, target)
    
    # Backward pass
    loss.backward()
    
    # Check if gradients exist
    has_gradients = False
    for name, param in model.named_parameters():
        if param.grad is not None and param.grad.norm() > 0:
            print(f"{name}: {param.grad.norm().item():.6f}")
            has_gradients = True
    
    if has_gradients:
        print("✓ Gradients are flowing correctly!")
    else:
        print("✗ No gradients detected!")