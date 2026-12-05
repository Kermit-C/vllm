import argparse
import os

import torch
from models.llama3.model import Transformer

from models.dptts_lm import TransformerWrapper, load_model


def load_llamas(model_path) -> tuple[Transformer, Transformer, TransformerWrapper]:
    lm = load_model(model_path)
    return lm.transformer_temporal, lm.transformer_depth, lm


def save_llamas(
    transformer_temporal: Transformer,
    transformer_depth: Transformer,
    dptts_lm: TransformerWrapper,
    temporal_output_path: str,
    depth_output_path: str,
    dptts_output_path: str,
):
    torch.save(transformer_temporal.state_dict(), temporal_output_path)
    torch.save(transformer_depth.state_dict(), depth_output_path)
    torch.save(dptts_lm.state_dict(), dptts_output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_path",
        type=str,
        required=True,
        help="Path to the input path.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "template"),
        help="Path to the output directory.",
    )
    lm_path = parser.parse_args().input_path
    temporal_output_path = os.path.join(
        parser.parse_args().output_dir, "temporal_llama.pth"
    )
    depth_output_path = os.path.join(parser.parse_args().output_dir, "depth_llama.pth")
    dptts_output_path = os.path.join(parser.parse_args().output_dir, "dptts_lm.pth")

    transformer_temporal, transformer_depth, dptts_lm = load_llamas(lm_path)
    save_llamas(
        transformer_temporal,
        transformer_depth,
        dptts_lm,
        temporal_output_path,
        depth_output_path,
        dptts_output_path,
    )
