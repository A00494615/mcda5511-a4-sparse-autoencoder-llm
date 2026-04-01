import torch
import json
import os
from torch.utils.data import DataLoader, TensorDataset, random_split
from src.autoencoder import SparseAutoencoder


class SAETrainer:
    def __init__(
        self,
        model: SparseAutoencoder,
        activations: torch.Tensor,
        save_dir: str    = "checkpoints",
        batch_size: int  = 4096,
        lr: float        = 1e-4,
        val_split: float = 0.1,
        patience: int    = 5,
        device: str      = "cuda",
    ):
        self.model    = model.to(device)
        self.device   = device
        self.save_dir = save_dir
        self.patience = patience
        os.makedirs(save_dir, exist_ok=True)

        print("Normalizing activations...")
        self.act_mean = activations.mean(dim=0)
        self.act_std  = activations.std(dim=0).clamp(min=1e-8)
        activations_norm = (activations - self.act_mean) / self.act_std
        torch.save(self.act_mean, os.path.join(save_dir, "act_mean.pt"))
        torch.save(self.act_std,  os.path.join(save_dir, "act_std.pt"))
        print(f"Normalized std: {activations_norm.std():.4f}")

        dataset  = TensorDataset(activations_norm)
        val_size = int(len(dataset) * val_split)
        trn_size = len(dataset) - val_size
        trn_set, val_set = random_split(
            dataset, [trn_size, val_size],
            generator=torch.Generator().manual_seed(42),
        )
        self.train_loader = DataLoader(trn_set, batch_size=batch_size, shuffle=True,  pin_memory=True)
        self.val_loader   = DataLoader(val_set,  batch_size=batch_size, shuffle=False, pin_memory=True)
        print(f"Train tokens : {trn_size:,}")
        print(f"Val tokens   : {val_size:,}")

        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.history   = {
            "train_loss": [], "val_loss": [],
            "recon_loss": [], "sparsity_loss": [],
            "mean_active": [], "pct_zero": [],
        }

    def train(self, num_epochs=20):
        best_val_loss     = float("inf")
        epochs_no_improve = 0
        best_state        = None

        print(f"\nStarting training for up to {num_epochs} epochs...")
        print("="*70)

        for epoch in range(1, num_epochs + 1):

            # ── Training phase ─────────────────────────────────────────
            self.model.train()
            train_losses, recon_losses, sparsity_losses = [], [], []

            for (batch,) in self.train_loader:
                batch = batch.to(self.device, dtype=torch.float32)
                self.optimizer.zero_grad()
                _, _, loss, recon, sparsity = self.model(batch)
                loss.backward()
                self.optimizer.step()

                # ✅ KEY FIX: Normalize decoder columns after EVERY step
                # Prevents model from cheating the L1 penalty
                self.model.normalize_decoder()

                train_losses.append(loss.item())
                recon_losses.append(recon.item())
                sparsity_losses.append(sparsity.item())

            # ── Validation phase ───────────────────────────────────────
            self.model.eval()
            val_losses   = []
            all_features = []
            with torch.no_grad():
                for (batch,) in self.val_loader:
                    batch = batch.to(self.device, dtype=torch.float32)
                    _, features, loss, _, _ = self.model(batch)
                    val_losses.append(loss.item())
                    all_features.append(features.cpu())

            # ── Metrics ────────────────────────────────────────────────
            avg_train = sum(train_losses)    / len(train_losses)
            avg_val   = sum(val_losses)      / len(val_losses)
            avg_recon = sum(recon_losses)    / len(recon_losses)
            avg_spar  = sum(sparsity_losses) / len(sparsity_losses)

            all_features_cat = torch.cat(all_features, dim=0)
            stats = self.model.sparsity_stats(all_features_cat)

            self.history["train_loss"].append(avg_train)
            self.history["val_loss"].append(avg_val)
            self.history["recon_loss"].append(avg_recon)
            self.history["sparsity_loss"].append(avg_spar)
            self.history["mean_active"].append(stats["mean_active_features"])
            self.history["pct_zero"].append(stats["pct_zero"])

            print(
                f"Epoch {epoch:02d}/{num_epochs} | "
                f"Train: {avg_train:.4f} | "
                f"Val: {avg_val:.4f} | "
                f"Recon: {avg_recon:.4f} | "
                f"L1: {avg_spar:.4f} | "
                f"Active: {stats['mean_active_features']:.1f}/{self.model.hidden_dim} | "
                f"Zero%: {stats['pct_zero']:.1f}%"
            )

            # ── Early stopping ─────────────────────────────────────────
            if avg_val < best_val_loss:
                best_val_loss     = avg_val
                epochs_no_improve = 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                torch.save(best_state, os.path.join(self.save_dir, "best_sae.pt"))
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    print(f"\nEarly stopping at epoch {epoch}.")
                    print(f"Best val loss: {best_val_loss:.4f}")
                    break

        if best_state:
            self.model.load_state_dict(best_state)
            print("Best model restored.")

        with open(os.path.join(self.save_dir, "history.json"), "w") as f:
            json.dump(self.history, f, indent=2)
        print("Training history saved.")
        return self.history