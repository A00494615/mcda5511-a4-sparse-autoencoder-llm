import os
import json
import torch
from datasets import load_dataset
from tqdm import tqdm
from src.model_wrapper import ModelWrapper


class DataGenerator:
    """
    Builds the activation dataset for SAE training by:
      1. Loading a text corpus (Simple English Wikipedia)
      2. Running each prompt through the ModelWrapper
      3. Collecting (token, activation) pairs
      4. Saving activations + metadata to disk
    
    We store metadata separately so we can later trace any
    activation back to the exact token and source text that caused it.
    This is essential for Step 4 (feature interpretation).
    """

    def __init__(
        self,
        wrapper: ModelWrapper,
        save_dir: str = "data",
        max_token_length: int = 128,   # Truncate long articles
    ):
        self.wrapper = wrapper
        self.save_dir = save_dir
        self.max_token_length = max_token_length
        os.makedirs(save_dir, exist_ok=True)

    # ──────────────────────────────────────────────────────────────────
    def load_corpus(self, num_articles: int = 5000):
        """
        Load Simple English Wikipedia from HuggingFace.

        Why Simple English Wikipedia?
        - Clean, noise-free text
        - Diverse topics → rich, interpretable features
        - Short sentences → cleaner activations per token
        - Widely used in SAE research (similar to Anthropic's approach)

        Parameters
        ----------
        num_articles : int
            How many articles to use. 5000 is a good starting point.
            More = better SAE training, but slower data collection.
        """
        print(f"Loading Simple English Wikipedia ({num_articles} articles)...")
        dataset = load_dataset(
            "wikimedia/wikipedia",
            "20231101.simple",   # Simple English subset
            split="train",
        )

        # Shuffle for diversity then take first N articles
        dataset = dataset.shuffle(seed=42).select(range(num_articles))
        print(f"✅ Loaded {len(dataset)} articles.")
        return dataset

    # ──────────────────────────────────────────────────────────────────
    def collect(self, num_articles: int = 5000):
        """
        Main pipeline: iterate corpus → collect activations → build dataset.

        For each article:
          - Take the first max_token_length tokens (intro paragraph)
          - Run get_activations() → shape (seq_len, hidden_dim)
          - Store each token's activation as one row

        This gives us a dataset of shape (N_total_tokens, hidden_dim)
        where N_total_tokens = num_articles × avg_tokens_per_article.

        Returns
        -------
        all_activations : torch.Tensor, shape (N_tokens, hidden_dim)
        metadata        : list[dict]  — one entry per token
        """
        dataset = self.load_corpus(num_articles)

        all_activations = []  # Will stack into (N_tokens, hidden_dim)
        metadata = []         # Parallel list: one dict per token row

        print("Collecting activations...")
        skipped = 0

        for idx, article in enumerate(tqdm(dataset)):
            text = article["text"].strip()

            # Skip very short articles (not enough signal)
            if len(text.split()) < 20:
                skipped += 1
                continue

            # Truncate to keep prompts manageable
            # Take first max_token_length words as the prompt
            words = text.split()[:self.max_token_length]
            prompt = " ".join(words)

            try:
                # Single forward pass → activations (seq_len, hidden_dim)
                activations, tokens = self.wrapper.get_activations(prompt)

                # Each token becomes one row in our dataset
                for token_idx, (token, activation) in enumerate(
                    zip(tokens, activations)
                ):
                    all_activations.append(activation)  # shape: (hidden_dim,)
                    metadata.append({
                        "article_idx"  : idx,
                        "article_title": article["title"],
                        "token_idx"    : token_idx,
                        "token"        : token,
                        "prompt"       : prompt,   # Full prompt for context
                    })

            except Exception as e:
                # Skip articles that cause errors (e.g. encoding issues)
                skipped += 1
                continue

        print(f"\n✅ Collection complete.")
        print(f"   Articles processed : {num_articles - skipped}")
        print(f"   Articles skipped   : {skipped}")
        print(f"   Total tokens       : {len(all_activations)}")

        # Stack list of (hidden_dim,) tensors → (N_tokens, hidden_dim)
        all_activations = torch.stack(all_activations)
        print(f"   Activation tensor  : {all_activations.shape}")
        print(f"   Tensor dtype       : {all_activations.dtype}")

        return all_activations, metadata

    # ──────────────────────────────────────────────────────────────────
    def save(self, activations: torch.Tensor, metadata: list):
        """
        Save activations and metadata separately.

        activations.pt  → PyTorch tensor, loaded directly for SAE training
        metadata.json   → token/text mappings, loaded for feature interpretation

        We keep them separate because:
        - SAE training only needs the tensor (fast binary load)
        - Interpretation only needs the metadata (human-readable)
        """
        act_path  = os.path.join(self.save_dir, "activations.pt")
        meta_path = os.path.join(self.save_dir, "metadata.json")

        torch.save(activations, act_path)
        print(f"✅ Activations saved → {act_path}")
        print(f"   Shape : {activations.shape}")
        print(f"   Size  : {activations.element_size() * activations.nelement() / 1e6:.1f} MB")

        with open(meta_path, "w") as f:
            json.dump(metadata, f)
        print(f"✅ Metadata saved   → {meta_path}")
        print(f"   Entries : {len(metadata):,} tokens")

    # ──────────────────────────────────────────────────────────────────
    def print_summary(self, activations: torch.Tensor, metadata: list):
        """
        Print dataset summary statistics for the README.
        """
        import collections

        titles = [m["article_title"] for m in metadata]
        unique_articles = len(set(titles))
        tokens_per_article = collections.Counter(
            m["article_title"] for m in metadata
        )
        avg_tokens = sum(tokens_per_article.values()) / len(tokens_per_article)

        print("\n" + "="*55)
        print("         DATASET SUMMARY STATISTICS")
        print("="*55)
        print(f"  Total tokens (rows)     : {len(metadata):,}")
        print(f"  Unique articles         : {unique_articles:,}")
        print(f"  Avg tokens per article  : {avg_tokens:.1f}")
        print(f"  Activation shape        : {activations.shape}")
        print(f"  Hidden dimension        : {activations.shape[1]}")
        print(f"  Activation mean         : {activations.mean():.4f}")
        print(f"  Activation std          : {activations.std():.4f}")
        print(f"  Activation min          : {activations.min():.4f}")
        print(f"  Activation max          : {activations.max():.4f}")
        print("-"*55)
        print("  Sample article titles:")
        for title in list(set(titles))[:8]:
            print(f"    • {title}")
        print("="*55)