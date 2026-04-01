import torch
import torch.nn as nn


class SparseAutoencoder(nn.Module):
    """
    Sparse Autoencoder following Cunningham et al. (2023).
    Key fix: decoder columns normalized to unit norm after each step.
    This prevents the model from cheating the L1 penalty.
    """

    def __init__(
        self,
        input_dim: int   = 896,
        hidden_dim: int  = 3584,
        l1_penalty: float = 8e-2,  # Much stronger than before
    ):
        super().__init__()

        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.l1_penalty = l1_penalty

        # Encoder: input_dim → hidden_dim
        self.encoder = nn.Linear(input_dim, hidden_dim, bias=True)

        # Decoder bias only (weight is tied to encoder)
        self.decoder_bias = nn.Parameter(torch.zeros(input_dim))

        # Initialize encoder weights with unit norm columns
        # This is important for stable early training
        nn.init.xavier_uniform_(self.encoder.weight)
        nn.init.zeros_(self.encoder.bias)

        # Normalize decoder columns (= encoder rows) at init
        self.normalize_decoder()

    # ──────────────────────────────────────────────────────────────────
    def normalize_decoder(self):
        """
        Normalize decoder weight columns to unit norm.
        
        Since weights are tied, decoder_weight = encoder.weight.T
        So normalizing decoder columns = normalizing encoder rows.
        
        This MUST be called after every gradient step.
        Without it, the model cheats: tiny encoder activations +
        huge decoder weights = good reconstruction but fake sparsity.
        """
        with torch.no_grad():
            # encoder.weight shape: (hidden_dim, input_dim)
            # Each row = one decoder column → normalize each row
            norms = self.encoder.weight.norm(dim=1, keepdim=True).clamp(min=1e-8)
            self.encoder.weight.div_(norms)

    # ──────────────────────────────────────────────────────────────────
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Project activations → sparse feature space."""
        return torch.relu(self.encoder(x))

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        """Reconstruct activations using tied weights."""
        # features: (batch, hidden_dim)
        # encoder.weight: (hidden_dim, input_dim)
        # features @ encoder.weight → (batch, input_dim)
        return features @ self.encoder.weight + self.decoder_bias

    def forward(self, x: torch.Tensor):
        """
        Full forward pass.

        Returns
        -------
        x_reconstructed : (batch, input_dim)
        features        : (batch, hidden_dim) ← sparse
        loss            : total loss scalar
        recon_loss      : MSE scalar
        sparsity_loss   : L1 scalar
        """
        features        = self.encode(x)
        x_reconstructed = self.decode(features)

        recon_loss    = nn.functional.mse_loss(x_reconstructed, x)
        sparsity_loss = self.l1_penalty * features.abs().mean()
        loss          = recon_loss + sparsity_loss

        return x_reconstructed, features, loss, recon_loss, sparsity_loss

    # ──────────────────────────────────────────────────────────────────
    def sparsity_stats(self, features: torch.Tensor) -> dict:
        """Compute sparsity statistics for logging."""
        with torch.no_grad():
            active_mask   = (features > 0).float()
            mean_active   = active_mask.sum(dim=1).mean().item()
            pct_zero      = (1 - active_mask.mean()).item() * 100
            dead_features = (active_mask.sum(dim=0) == 0).sum().item()

        return {
            "mean_active_features": mean_active,
            "pct_zero"            : pct_zero,
            "dead_features"       : dead_features,
        }