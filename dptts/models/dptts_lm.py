import os

# from bark.model import GPT
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
import yaml

# from accelerate import Accelerator, InitProcessGroupKwargs
from torch import nn

from .llama3.model import ModelArgs
from .llama3.model import Transformer as GPT

# from core.dptts.utils.data_utils import HParams

device = "cpu"


class TransformerWrapper(nn.Module):
    def __init__(self, hps):
        super().__init__()
        self.transformer_temporal = GPT(ModelArgs(**hps.t2s))
        self.transformer_depth = GPT(ModelArgs(**hps.s2a))
        self.out_proj = nn.ModuleList(
            [
                nn.Linear(hps.t2s.dim, hps.vq.codebook_size + 2)
                for _ in range(hps.vq.n_codebooks)
            ]
        )
        self.codebook_num = hps.vq.n_codebooks
        self.text_embeddings = nn.Embedding(hps.data.text_vocab_size + 10, hps.t2s.dim)
        self.acoustic_embeddings = nn.ModuleList(
            [
                nn.Embedding(hps.vq.codebook_size + 10, hps.t2s.dim)
                for _ in range(hps.vq.n_codebooks)
            ]
        )
        self.hps = hps


class HParams:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if type(v) == dict:
                v = HParams(**v)
            self[k] = v

    def keys(self):
        return self.__dict__.keys()

    def items(self):
        return self.__dict__.items()

    def values(self):
        return self.__dict__.values()

    def __len__(self):
        return len(self.__dict__)

    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        return setattr(self, key, value)

    def __contains__(self, key):
        return key in self.__dict__

    def __repr__(self):
        return self.__dict__.__repr__()


def load_model(model_path) -> TransformerWrapper:
    with open(os.path.join(os.path.dirname(__file__), "config/config.yaml"), "r") as f:
        cfg = yaml.safe_load(f)
    hps = HParams(**cfg)
    lm = TransformerWrapper(hps)
    lm_data = torch.load(model_path, map_location=device, weights_only=False)
    lm.load_state_dict(lm_data["lm"], strict=False)
    return lm.eval()
