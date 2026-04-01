import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Optional


class ModelWrapper:
    """
    Wraps a HuggingFace causal LM to:
      1. Load the model and tokenizer
      2. Register a forward hook on the middle residual stream layer
      3. Collect activations via a clean single forward pass
      4. Optionally generate text separately
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B",
        layer_index: Optional[int] = None,
        device: Optional[str] = None,
        max_new_tokens: int = 50,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        print(f"Loading model: {model_name} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
        ).to(self.device)
        self.model.eval()
        print("✅ Model loaded.")

        num_layers = len(self.model.model.layers)
        self.layer_index = layer_index if layer_index is not None else num_layers // 2
        print(f"Total layers: {num_layers} | Hooking layer: {self.layer_index}")

        self.max_new_tokens = max_new_tokens
        self._activations = None
        self._hook_handle = None
        self._register_hook()

    # ──────────────────────────────────────────────────────────────────
    def _hook_fn(self, module, input, output):
        """
        Captures the residual stream output of the hooked layer.
        output[0] shape: (batch_size, seq_len, hidden_dim)
        We store it as-is; cleanup happens in get_activations().
        """
        self._activations = output[0].detach().cpu()

    def _register_hook(self):
        target_layer = self.model.model.layers[self.layer_index]
        self._hook_handle = target_layer.register_forward_hook(self._hook_fn)
        print(f"✅ Hook registered on layer {self.layer_index}")

    def remove_hook(self):
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
            print("✅ Hook removed.")

    # ──────────────────────────────────────────────────────────────────
    def get_activations(self, prompt: str):
        """
        Run a SINGLE clean forward pass on the prompt.
        No generation loop → no KV cache → hook fires exactly ONCE.
        This is the correct way to collect activations for SAE training.

        Returns
        -------
        activations : torch.Tensor, shape (seq_len, hidden_dim)
            One activation vector per token.

        tokens : list[str]
            Readable token strings for interpretation later.
        """
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        ).to(self.device)

        input_ids = inputs["input_ids"]

        # Single forward pass — hook fires exactly ONCE here
        # This is all we need for SAE training data
        with torch.no_grad():
            self.model(**inputs)

        # Shape: (1, seq_len, hidden_dim) → squeeze batch → (seq_len, hidden_dim)
        activations = self._activations.squeeze(0)

        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0].tolist())

        return activations, tokens

    # ──────────────────────────────────────────────────────────────────
    def generate(self, prompt: str):
        """
        Generate text from a prompt (for display/demo only).
        Activations collected here are NOT used for SAE training
        because of the KV cache multi-pass issue.

        Returns
        -------
        generated_text : str
        """
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated_text = self.tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        return generated_text