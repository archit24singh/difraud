"""Lightweight tests for the fine-tuning module."""
import numpy as np
import pytest

from difraud_pu import finetune as ft


def test_get_device_returns_torch_device():
    import torch
    dev = ft.get_device()
    assert isinstance(dev, torch.device)
    assert dev.type in {"cpu", "cuda", "mps"}


def test_get_device_prefers_explicit():
    dev = ft.get_device("cpu")
    assert dev.type == "cpu"


def test_default_model_is_bert_base():
    assert ft.DEFAULT_MODEL == "bert-base-uncased"


def test_module_reuses_pu_losses():
    from difraud_pu import pu
    assert ft.pu is pu
    assert hasattr(ft.pu, "nnpu_loss") and hasattr(ft.pu, "evaluate")
