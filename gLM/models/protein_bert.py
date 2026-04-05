from transformers import ModernBertConfig, ModernBertForMaskedLM


class ProteinBertModel:
    """
    Builds a ModernBERT model configured for protein sequence modeling.

    The model is always ModernBertForMaskedLM — the MLM head produces
    per-token logits over the vocabulary, which is used for both:
      - Standard MLM training (random masking)
      - Custom-mask phylo training (autoregressive seq2 prediction)

    Default config: 665M parameters.
    See model_config table for other sizes:
        34M:   num_hidden_layers=8,  num_attention_heads=8,  hidden_size=512,  intermediate_size=2048
        113M:  num_hidden_layers=12, num_attention_heads=12, hidden_size=768,  intermediate_size=3072
        665M:  num_hidden_layers=20, num_attention_heads=20, hidden_size=1440, intermediate_size=5760
        1015M: num_hidden_layers=24, num_attention_heads=20, hidden_size=1600, intermediate_size=6400
    """

    def __init__(self, vocab_size: int, tokenizer, attn_implementation: str = "flash_attention_2"):
        self.vocab_size = vocab_size
        self.tokenizer = tokenizer
        self.attn_implementation = attn_implementation

    def build(self) -> ModernBertForMaskedLM:
        config = ModernBertConfig(
            vocab_size=self.vocab_size,
            max_position_embeddings=1024,
            num_hidden_layers=20,
            num_attention_heads=20,
            hidden_size=1440,
            intermediate_size=5760,
            type_vocab_size=1,
            hidden_activation="gelu",
            global_attn_every_n_layers=3,
            local_attention=512,
            deterministic_flash_attn=False,
            global_rope_theta=160000.0,
            local_rope_theta=10000.0,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            bos_token_id=self.tokenizer.bos_token_id,
            cls_token_id=self.tokenizer.cls_token_id,
            sep_token_id=self.tokenizer.sep_token_id,
        )
        config._attn_implementation = self.attn_implementation
        print(f"Using {self.attn_implementation} attention")
        model = ModernBertForMaskedLM(config)
        return model