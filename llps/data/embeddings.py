"""Frozen ESM-2 per-residue embeddings, used by the ``esm2`` node features."""
import torch
from transformers import AutoTokenizer, EsmModel

# 8M parameters, 320-dim embeddings. esm2_t12_35M_UR50D gives 480 dims.
MODEL_NAME = "facebook/esm2_t6_8M_UR50D"

_tokenizer = None
_model = None


def _load():
    global _tokenizer, _model
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = EsmModel.from_pretrained(MODEL_NAME)
        _model.eval()
    return _tokenizer, _model


@torch.no_grad()
def embed_sequence(seq: str) -> torch.Tensor:
    """Return a (len(seq), hidden_dim) tensor of frozen per-residue embeddings."""
    tokenizer, model = _load()
    inputs = tokenizer(seq, return_tensors="pt", add_special_tokens=False)
    outputs = model(**inputs)
    return outputs.last_hidden_state[0]  # (seq_len, hidden_dim)


if __name__ == '__main__':
    emb = embed_sequence("FGGGRGGFGGDRGG")
    print(f"embedding shape {tuple(emb.shape)} (expected (14, 320))")
