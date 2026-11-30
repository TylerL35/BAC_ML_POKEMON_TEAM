"""A tiny, randomly initialised Hugging Face ConvNeXt for offline tests (no downloads)."""
import torch


def tiny_convnext():
    from transformers import ConvNextConfig, ConvNextModel
    torch.manual_seed(0)
    return ConvNextModel(ConvNextConfig(num_channels=3, hidden_sizes=[8, 16, 32, 64],
                                        depths=[1, 1, 1, 1], image_size=64))
