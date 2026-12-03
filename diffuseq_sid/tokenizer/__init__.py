"""Minimal RQ-VAE tokenizer training and SID export components."""

from .quantize import QuantizeForwardMode
from .rqvae import RqVae


def build_rqvae(config):
    config = dict(config)
    mode = config.get("codebook_mode")
    if isinstance(mode, str):
        config["codebook_mode"] = QuantizeForwardMode[mode]
    return RqVae(**config)


__all__ = ["QuantizeForwardMode", "RqVae", "build_rqvae"]
