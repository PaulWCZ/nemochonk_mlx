"""Unit tests for the Pixtral Vision Tower, 2D RoPE, PatchMerger, and embedding splicing."""

from pathlib import Path

import mlx.core as mx
import numpy as np

from nemochonk_mlx.model import Model
from nemochonk_mlx.vision import (
    MistralLarge5VisionTower,
    VisionArgs,
    load_vision_tower,
    splice_vision_embeddings,
)
from tests.test_model import _mini_args


def test_mini_vision_tower_and_embedding_splicing():
    mx.random.seed(11)
    text_args = _mini_args(index_topk=32)
    text_model = Model(text_args)

    v_args = VisionArgs(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        patch_size=14,
        spatial_merge_size=2,
        text_hidden_size=text_args.hidden_size,
        image_token_id=10,
    )
    tower = MistralLarge5VisionTower(v_args)
    mx.eval(text_model.parameters(), tower.parameters())

    # 56x56 RGB image -> 4x4=16 patches -> 2x2 merge -> 4 vision tokens
    img = np.random.randn(3, 56, 56).astype(np.float32)
    vis_embeds = tower.encode_images([img])
    mx.eval(vis_embeds)
    assert vis_embeds.shape == (4, text_args.hidden_size)
    assert not mx.any(mx.isnan(vis_embeds)).item()

    # Splice 4 vision tokens into a prompt with 4 image_token_id (10) placeholders
    token_ids = [1, 10, 10, 10, 10, 13, 42, 7]
    text_embeds = text_model.model.embed_tokens(mx.array([token_ids], dtype=mx.int32))
    fused = splice_vision_embeddings(token_ids, text_embeds, vis_embeds, image_token_id=10)
    mx.eval(fused)

    assert fused.shape == (1, len(token_ids), text_args.hidden_size)
    # Non-image positions unchanged, image positions replaced
    assert mx.max(mx.abs(fused[0, 0] - text_embeds[0, 0])).item() == 0.0
    assert mx.max(mx.abs(fused[0, 1:5] - vis_embeds.astype(text_embeds.dtype))).item() == 0.0

    logits, hidden = text_model.forward_with_hidden(None, inputs_embeds=fused)
    mx.eval(logits, hidden)
    assert logits.shape == (1, len(token_ids), text_args.vocab_size)
    assert not mx.any(mx.isnan(logits)).item()


def test_real_vision_safetensors_load_if_present():
    model_dir = Path("models/nemochonk_q3_mixed")
    if not (model_dir / "vision.safetensors").exists():
        return
    tower = load_vision_tower(model_dir)
    assert tower is not None
    img = np.zeros((3, 224, 224), dtype=np.float32)
    feats = tower.encode_images([img])
    mx.eval(feats)
    assert feats.shape == (64, 3072)
    assert not mx.any(mx.isnan(feats)).item()
