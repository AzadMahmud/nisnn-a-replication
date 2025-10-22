import torch
import torch.nn as nn

class NiLIF(nn.Module):
    """
    A complete implementation of the Non-iterative Leaky Integrate-and-Fire neuron.
    """
    def __init__(self, time_steps, threshold=1.0, decay_constant=0.9):
        super(NiLIF, self).__init__()
        self.time_steps = time_steps
        self.threshold = threshold
        self.decay_constant = decay_constant

        # Create leaky matrices
        self.lin = self.create_leaky_matrix(is_input=True)
        self.lout = self.create_leaky_matrix(is_input=False)
        
        # Register as buffers so they're moved to GPU with the model
        self.register_buffer('lin_buffer', self.lin)
        self.register_buffer('lout_buffer', self.lout)

    def forward(self, x):
        """
        x: Input tensor of shape (batch_size, features, time_steps)
        """
        batch_size, features, time_steps = x.shape
        
        # Ensure we have the correct number of time steps
        if time_steps != self.time_steps:
            if time_steps < self.time_steps:
                # Pad with zeros if we have fewer time steps
                padding = torch.zeros(batch_size, features, self.time_steps - time_steps, 
                                     device=x.device, dtype=x.dtype)
                x = torch.cat([x, padding], dim=2)
            else:
                # Truncate if we have more time steps
                x = x[:, :, :self.time_steps]
        
        # Equation 5: Ein = X * Lin
        ein = torch.matmul(x, self.lin_buffer)

        # Equation 17: O_hat = g(Ein)
        output_spikes_estimated = self.surrogate_gradient(ein - self.threshold)

        # Equation 8: Eout = O_hat * Lout
        eout = torch.matmul(output_spikes_estimated, self.lout_buffer)

        # Equation 11: U = Ein - Eout
        membrane_potential = ein - eout

        # Equation 12: O = g(U)
        output_spikes = self.surrogate_gradient(membrane_potential - self.threshold)

        return output_spikes

    def create_leaky_matrix(self, is_input):
        """
        Creates the leaky matrices Lin (Eq. 6) and Lout (Eq. 9).
        """
        matrix = torch.zeros((self.time_steps, self.time_steps))
        for i in range(self.time_steps):
            for j in range(self.time_steps):
                if is_input:
                    # Lin matrix: diagonal is 1, sub-diagonal elements decay exponentially
                    if i == j:
                        matrix[i, j] = 1
                    elif j < i:  # Only previous time steps affect current
                        matrix[i, j] = torch.exp(torch.tensor(-float(i - j) / self.decay_constant))
                else:
                    # Lout matrix: implements leaky integration of output spikes
                    if j < i:  # Only previous output spikes affect current potential
                        matrix[i, j] = torch.exp(torch.tensor(-float(i - j - 1) / self.decay_constant)) * self.threshold
        return matrix

    @staticmethod
    class SurrogateGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, input):
            ctx.save_for_backward(input)
            # Heaviside step function
            return (input > 0).float()

        @staticmethod
        def backward(ctx, grad_output):
            input, = ctx.saved_tensors
            grad_input = grad_output.clone()
            # Triangular surrogate gradient
            # Gradient is 1 - |x| if |x| < 1, else 0
            abs_input = torch.abs(input)
            grad_input = grad_input * (1 - abs_input) * (abs_input < 1).float()
            return grad_input

    def surrogate_gradient(self, x):
        return self.SurrogateGradient.apply(x)