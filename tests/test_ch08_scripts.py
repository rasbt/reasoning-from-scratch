# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt)
# Source for "Build a Reasoning Model (From Scratch)": https://mng.bz/lZ5B
# Code repository: https://github.com/rasbt/reasoning-from-scratch

import copy
import importlib.util
from pathlib import Path

import torch

from reasoning_from_scratch.qwen3 import KVCache, Qwen3Model


DISTILL_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "ch08"
    / "04_train_with_distillation"
    / "distill.py"
)

TINY_MODEL_CFG = {
    "vocab_size": 64,
    "context_length": 32,
    "emb_dim": 16,
    "n_heads": 4,
    "n_layers": 2,
    "hidden_dim": 48,
    "head_dim": 4,
    "qk_norm": True,
    "n_kv_groups": 2,
    "rope_base": 10_000.0,
    "dtype": torch.float32,
}


def load_distill_script():
    spec = importlib.util.spec_from_file_location("ch08_distill_script", DISTILL_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_models(distill):
    torch.manual_seed(123)
    model = Qwen3Model(TINY_MODEL_CFG)
    checkpointed_model = copy.deepcopy(model)
    distill.enable_gradient_checkpointing(checkpointed_model)
    return model, checkpointed_model


def saved_bytes_and_loss(distill, model, example):
    # Adds up the tensors the forward pass stores for the backward pass
    saved_bytes = 0

    def pack(tensor):
        nonlocal saved_bytes
        saved_bytes += tensor.numel() * tensor.element_size()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        loss = distill.compute_example_loss(model, example, "cpu")
    return saved_bytes, loss


def test_gradient_checkpointing_stores_less_and_gives_same_gradients():
    distill = load_distill_script()
    model, checkpointed_model = build_models(distill)
    example = {
        "token_ids": torch.randint(0, TINY_MODEL_CFG["vocab_size"], (20,)).tolist(),
        "prompt_len": 6,
    }

    saved_bytes, loss = saved_bytes_and_loss(distill, model, example)
    checkpointed_saved_bytes, checkpointed_loss = saved_bytes_and_loss(
        distill, checkpointed_model, example
    )
    loss.backward()
    checkpointed_loss.backward()

    assert checkpointed_saved_bytes < saved_bytes / 2
    torch.testing.assert_close(checkpointed_loss, loss)
    for (name, param), checkpointed_param in zip(
        model.named_parameters(), checkpointed_model.parameters()
    ):
        torch.testing.assert_close(checkpointed_param.grad, param.grad, msg=name)


def test_gradient_checkpointing_leaves_evaluation_and_kv_cache_unchanged():
    distill = load_distill_script()
    model, checkpointed_model = build_models(distill)
    token_ids = torch.randint(0, TINY_MODEL_CFG["vocab_size"], (1, 12))
    next_token_ids = torch.randint(0, TINY_MODEL_CFG["vocab_size"], (1, 1))

    with torch.no_grad():
        assert torch.equal(checkpointed_model(token_ids), model(token_ids))

        cache = KVCache(n_layers=TINY_MODEL_CFG["n_layers"])
        checkpointed_cache = KVCache(n_layers=TINY_MODEL_CFG["n_layers"])
        assert torch.equal(
            checkpointed_model(token_ids, cache=checkpointed_cache),
            model(token_ids, cache=cache),
        )
        assert torch.equal(
            checkpointed_model(next_token_ids, cache=checkpointed_cache),
            model(next_token_ids, cache=cache),
        )


def test_padding_gives_same_loss_and_gradients(monkeypatch):
    distill = load_distill_script()
    torch.manual_seed(123)
    model = Qwen3Model(TINY_MODEL_CFG)
    padded_model = copy.deepcopy(model)

    example = {
        "token_ids": torch.randint(0, TINY_MODEL_CFG["vocab_size"], (20,)).tolist(),
        "prompt_len": 6,
    }
    loss = distill.compute_example_loss(model, example, "cpu")
    loss.backward()

    shapes = []
    padded_model.register_forward_hook(
        lambda module, args, output: shapes.append(tuple(args[0].shape))
    )
    cross_entropy = torch.nn.functional.cross_entropy

    def recording_cross_entropy(input, *args, **kwargs):
        shapes.append(tuple(input.shape))
        return cross_entropy(input, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "cross_entropy", recording_cross_entropy)
    padded_loss = distill.compute_example_loss(
        padded_model, example, "cpu", pad_to_multiple_of=8
    )
    padded_loss.backward()

    # 19 input tokens are padded to 24, and the loss is computed in 3 chunks of 8
    assert shapes == [(1, 24)] + [(8, TINY_MODEL_CFG["vocab_size"])] * 3
    torch.testing.assert_close(padded_loss, loss)
    for (name, param), padded_param in zip(
        model.named_parameters(), padded_model.parameters()
    ):
        torch.testing.assert_close(padded_param.grad, param.grad, msg=name)
