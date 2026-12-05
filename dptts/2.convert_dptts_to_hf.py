import argparse
import gc
import json
import os
import tempfile
import warnings

import torch
from models.dptts_hf import DpttsConfig, DpttsForCausalLM, DpttsLlamaConfig
from transformers import (
    AutoModelForCausalLM,
    GenerationConfig,
    LlamaConfig,
    LlamaForCausalLM,
    LlamaTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerFast,
)

try:
    from transformers import LlamaTokenizerFast
except ImportError as e:
    warnings.warn(e)
    warnings.warn(
        "The converted tokenizer will be the `slow` tokenizer. To use the fast, update your `tokenizers` library and re-run the tokenizer conversion"
    )
    LlamaTokenizerFast = None

"""
Sample usage:

```
python src/transformers/models/llama/convert_llama_weights_to_hf.py \
    --input_dir /path/to/downloaded/llama/weights --model_size 1B --llama_version 3.2 --output_dir /output/path
```

Thereafter, models can be loaded via:

```py
from transformers import LlamaForCausalLM, LlamaTokenizer

model = LlamaForCausalLM.from_pretrained("/output/path")
tokenizer = LlamaTokenizer.from_pretrained("/output/path")
```

Important note: you need to be able to host the whole model in RAM to execute this script (even if the biggest versions
come in several checkpoints they each contain a part of each weight of the model, so we need to load them all in RAM).

If you want your tokenizer to add a bos automatically you should update the tokenizer._tokenizers.post_processor:

```py
from tokenizers import processors
bos = "<|begin_of_text|>"
tokenizer._tokenizers.post_processor = processors.Sequence(
    [
        processors.ByteLevel(trim_offsets=False),
        processors.TemplateProcessing(
            single=f"{bos}:0 $A:0",
            pair=f"{bos}:0 $A:0 {bos}:1 $B:1",
            special_tokens=[
                (bos, tokenizer.encode(bos)),
            ],
        ),
    ]
)
```
"""


def compute_intermediate_size(n, ffn_dim_multiplier=1, multiple_of=256):
    return multiple_of * (
        (int(ffn_dim_multiplier * int(8 * n / 3)) + multiple_of - 1) // multiple_of
    )


def read_json(path):
    with open(path, "r") as f:
        return json.load(f)


def write_json(text, path):
    with open(path, "w") as f:
        json.dump(text, f)


# permute for sliced rotary
def permute(w, n_heads, dim1, dim2):
    return (
        w.view(n_heads, dim1 // n_heads // 2, 2, dim2)
        .transpose(1, 2)
        .reshape(dim1, dim2)
    )


def get_temporal_params(input_base_path):
    params = read_json(os.path.join(input_base_path, "params.json"))

    params = params.get("temporal", params)
    n_layers = params["n_layers"]
    n_heads = params["n_heads"]
    dim = params["dim"]
    dims_per_head = dim // n_heads
    vocab_size = params["vocab_size"]
    norm_eps = params.get("norm_eps", 1e-5)
    rope_theta = params.get("rope_theta", 10000.0)
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, dims_per_head, 2).float() / dims_per_head)
    )
    max_position_embeddings = params["max_position_embeddings"]

    if params.get("n_kv_heads", None) is not None:
        num_key_value_heads = params["n_kv_heads"]  # for GQA / MQA
        key_value_dim = dims_per_head * num_key_value_heads
    else:  # compatibility with other checkpoints
        num_key_value_heads = n_heads
        key_value_dim = dim

    return {
        "n_layers": n_layers,
        "n_heads": n_heads,
        "dim": dim,
        "dims_per_head": dims_per_head,
        "vocab_size": vocab_size,
        "norm_eps": norm_eps,
        "rope_theta": rope_theta,
        "inv_freq": inv_freq,
        "max_position_embeddings": max_position_embeddings,
        "num_key_value_heads": num_key_value_heads,
        "key_value_dim": key_value_dim,
    }


def get_depth_params(input_base_path):
    params = read_json(os.path.join(input_base_path, "params.json"))

    params = params.get("depth", params)
    n_layers = params["n_layers"]
    n_heads = params["n_heads"]
    dim = params["dim"]
    dims_per_head = dim // n_heads
    vocab_size = params["vocab_size"]
    norm_eps = params.get("norm_eps", 1e-5)
    rope_theta = params.get("rope_theta", 10000.0)
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, dims_per_head, 2).float() / dims_per_head)
    )
    max_position_embeddings = params["max_position_embeddings"]

    if params.get("n_kv_heads", None) is not None:
        num_key_value_heads = params["n_kv_heads"]  # for GQA / MQA
        key_value_dim = dims_per_head * num_key_value_heads
    else:  # compatibility with other checkpoints
        num_key_value_heads = n_heads
        key_value_dim = dim

    return {
        "n_layers": n_layers,
        "n_heads": n_heads,
        "dim": dim,
        "dims_per_head": dims_per_head,
        "vocab_size": vocab_size,
        "norm_eps": norm_eps,
        "rope_theta": rope_theta,
        "inv_freq": inv_freq,
        "max_position_embeddings": max_position_embeddings,
        "num_key_value_heads": num_key_value_heads,
        "key_value_dim": key_value_dim,
    }

def write_model(
    model_path,
    input_base_path,
    safe_serialization=True,
):
    print("Converting the model.")

    dptts_params = read_json(os.path.join(input_base_path, "params.json"))["dptts"]
    temporal_params = get_temporal_params(input_base_path)
    depth_params = get_depth_params(input_base_path)

    with tempfile.TemporaryDirectory() as tmp_model_path:
        print(f"Fetching all parameters from the checkpoint at {input_base_path}.")
        # Load weights
        loaded_temporal = torch.load(
            os.path.join(input_base_path, "temporal_llama.pth"),
            map_location="cpu",
            weights_only=True,
        )
        loaded_depth = torch.load(
            os.path.join(input_base_path, "depth_llama.pth"),
            map_location="cpu",
            weights_only=True,
        )
        loaded_dptts = torch.load(
            os.path.join(input_base_path, "dptts_lm.pth"),
            map_location="cpu",
            weights_only=True,
        )
        param_count = 0
        index_dict = {"weight_map": {}}

        # Write DPTTS temporal llama ar
        for layer_i in range(temporal_params["n_layers"]):
            filename = f"pytorch_model-temporal-{layer_i + 1}-of-{temporal_params['n_layers'] + 1}.bin"
            state_dict = {
                f"model.temporal_ar.layers.{layer_i}.self_attn.q_proj.weight": permute(
                    loaded_temporal[f"layers.{layer_i}.attention.wq.weight"],
                    n_heads=temporal_params["n_heads"],
                    dim1=temporal_params["dim"],
                    dim2=temporal_params["dim"],
                ),
                f"model.temporal_ar.layers.{layer_i}.self_attn.k_proj.weight": permute(
                    loaded_temporal[f"layers.{layer_i}.attention.wk.weight"],
                    n_heads=temporal_params["num_key_value_heads"],
                    dim1=temporal_params["key_value_dim"],
                    dim2=temporal_params["dim"],
                ),
                f"model.temporal_ar.layers.{layer_i}.self_attn.v_proj.weight": loaded_temporal[
                    f"layers.{layer_i}.attention.wv.weight"
                ],
                f"model.temporal_ar.layers.{layer_i}.self_attn.o_proj.weight": loaded_temporal[
                    f"layers.{layer_i}.attention.wo.weight"
                ],
                f"model.temporal_ar.layers.{layer_i}.mlp.gate_proj.weight": loaded_temporal[
                    f"layers.{layer_i}.feed_forward.w1.weight"
                ],
                f"model.temporal_ar.layers.{layer_i}.mlp.down_proj.weight": loaded_temporal[
                    f"layers.{layer_i}.feed_forward.w2.weight"
                ],
                f"model.temporal_ar.layers.{layer_i}.mlp.up_proj.weight": loaded_temporal[
                    f"layers.{layer_i}.feed_forward.w3.weight"
                ],
                f"model.temporal_ar.layers.{layer_i}.input_layernorm.weight": loaded_temporal[
                    f"layers.{layer_i}.attention_norm.weight"
                ],
                f"model.temporal_ar.layers.{layer_i}.post_attention_layernorm.weight": loaded_temporal[
                    f"layers.{layer_i}.ffn_norm.weight"
                ],
            }
            state_dict[
                f"model.temporal_ar.layers.{layer_i}.self_attn.rotary_emb.inv_freq"
            ] = temporal_params["inv_freq"]
            for k, v in state_dict.items():
                index_dict["weight_map"][k] = filename
                param_count += v.numel()
            torch.save(state_dict, os.path.join(tmp_model_path, filename))

        filename = f"pytorch_model-temporal-{temporal_params['n_layers'] + 1}-of-{temporal_params['n_layers'] + 1}.bin"
        state_dict = {
            **(
                {
                    "model.temporal_ar.embed_tokens.weight": loaded_temporal[
                        "tok_embeddings.weight"
                    ]
                }
                if temporal_params["vocab_size"] is not 0
                else {}
            ),
            "model.temporal_ar.norm.weight": loaded_temporal["norm.weight"],
        }
        for k, v in state_dict.items():
            index_dict["weight_map"][k] = filename
            param_count += v.numel()
        torch.save(state_dict, os.path.join(tmp_model_path, filename))

        # Write DPTTS depth llama ar
        for layer_i in range(depth_params["n_layers"]):
            filename = f"pytorch_model-depth-{layer_i + 1}-of-{depth_params['n_layers'] + 1}.bin"
            state_dict = {
                f"model.depth_ar.layers.{layer_i}.self_attn.q_proj.weight": permute(
                    loaded_depth[f"layers.{layer_i}.attention.wq.weight"],
                    n_heads=depth_params["n_heads"],
                    dim1=depth_params["dim"],
                    dim2=depth_params["dim"],
                ),
                f"model.depth_ar.layers.{layer_i}.self_attn.k_proj.weight": permute(
                    loaded_depth[f"layers.{layer_i}.attention.wk.weight"],
                    n_heads=depth_params["num_key_value_heads"],
                    dim1=depth_params["key_value_dim"],
                    dim2=depth_params["dim"],
                ),
                f"model.depth_ar.layers.{layer_i}.self_attn.v_proj.weight": loaded_depth[
                    f"layers.{layer_i}.attention.wv.weight"
                ],
                f"model.depth_ar.layers.{layer_i}.self_attn.o_proj.weight": loaded_depth[
                    f"layers.{layer_i}.attention.wo.weight"
                ],
                f"model.depth_ar.layers.{layer_i}.mlp.gate_proj.weight": loaded_depth[
                    f"layers.{layer_i}.feed_forward.w1.weight"
                ],
                f"model.depth_ar.layers.{layer_i}.mlp.down_proj.weight": loaded_depth[
                    f"layers.{layer_i}.feed_forward.w2.weight"
                ],
                f"model.depth_ar.layers.{layer_i}.mlp.up_proj.weight": loaded_depth[
                    f"layers.{layer_i}.feed_forward.w3.weight"
                ],
                f"model.depth_ar.layers.{layer_i}.input_layernorm.weight": loaded_depth[
                    f"layers.{layer_i}.attention_norm.weight"
                ],
                f"model.depth_ar.layers.{layer_i}.post_attention_layernorm.weight": loaded_depth[
                    f"layers.{layer_i}.ffn_norm.weight"
                ],
            }
            state_dict[
                f"model.depth_ar.layers.{layer_i}.self_attn.rotary_emb.inv_freq"
            ] = depth_params["inv_freq"]
            for k, v in state_dict.items():
                index_dict["weight_map"][k] = filename
                param_count += v.numel()
            torch.save(state_dict, os.path.join(tmp_model_path, filename))

        filename = f"pytorch_model-depth-{depth_params['n_layers'] + 1}-of-{depth_params['n_layers'] + 1}.bin"
        state_dict = {
            **(
                {
                    "model.depth_ar.embed_tokens.weight": loaded_depth[
                        "tok_embeddings.weight"
                    ]
                }
                if depth_params["vocab_size"] is not 0
                else {}
            ),
            "model.depth_ar.norm.weight": loaded_depth["norm.weight"],
        }
        for k, v in state_dict.items():
            index_dict["weight_map"][k] = filename
            param_count += v.numel()
        torch.save(state_dict, os.path.join(tmp_model_path, filename))

        # Write embedding & lm head
        for layer_i in range(dptts_params["codebook"]):
            filename = f"pytorch_model-emb-lm-head-{layer_i + 1}-of-{dptts_params['codebook'] + 1}.bin"
            state_dict = {
                f"model.acoustic_embedding.{layer_i}.weight": loaded_dptts[
                    f"acoustic_embeddings.{layer_i}.weight"
                ],
                f"model.lm_head.{layer_i}.weight": loaded_dptts[
                    f"out_proj.{layer_i}.weight"
                ],
            }
            for k, v in state_dict.items():
                index_dict["weight_map"][k] = filename
                param_count += v.numel()
            torch.save(state_dict, os.path.join(tmp_model_path, filename))

        filename = f"pytorch_model-emb-lm-head-{dptts_params['codebook'] + 1}-of-{dptts_params['codebook'] + 1}.bin"
        state_dict = {
            "model.text_embedding.weight": loaded_dptts["text_embeddings.weight"],
        }
        for k, v in state_dict.items():
            index_dict["weight_map"][k] = filename
            param_count += v.numel()
        torch.save(state_dict, os.path.join(tmp_model_path, filename))

        # Write configs
        index_dict["metadata"] = {"total_size": param_count * 2}
        write_json(
            index_dict, os.path.join(tmp_model_path, "pytorch_model.bin.index.json")
        )
        ffn_dim_multiplier = (
            temporal_params["ffn_dim_multiplier"]
            if "ffn_dim_multiplier" in temporal_params
            else 1
        )
        multiple_of = (
            temporal_params["multiple_of"] if "multiple_of" in temporal_params else 256
        )

        temporal_config = DpttsLlamaConfig(
            hidden_size=temporal_params["dim"],
            intermediate_size=compute_intermediate_size(
                temporal_params["dim"], ffn_dim_multiplier, multiple_of
            ),
            num_attention_heads=temporal_params["n_heads"],
            num_hidden_layers=temporal_params["n_layers"],
            rms_norm_eps=temporal_params["norm_eps"],
            num_key_value_heads=temporal_params["num_key_value_heads"],
            vocab_size=temporal_params["vocab_size"],
            rope_theta=temporal_params["rope_theta"],
            max_position_embeddings=temporal_params["max_position_embeddings"],
        )
        depth_config = DpttsLlamaConfig(
            hidden_size=depth_params["dim"],
            intermediate_size=compute_intermediate_size(
                depth_params["dim"], ffn_dim_multiplier, multiple_of
            ),
            num_attention_heads=depth_params["n_heads"],
            num_hidden_layers=depth_params["n_layers"],
            rms_norm_eps=depth_params["norm_eps"],
            num_key_value_heads=depth_params["num_key_value_heads"],
            vocab_size=depth_params["vocab_size"],
            rope_theta=depth_params["rope_theta"],
            max_position_embeddings=depth_params["max_position_embeddings"],
        )
        config = DpttsConfig(
            codebook=dptts_params["codebook"],
            temporal_config=temporal_config,
            depth_config=depth_config,
            vocab_size=dptts_params["vocab_size"],
            text_vocab_size=dptts_params["text_vocab_size"],
            acoustic_vocab_size=dptts_params["acoustic_vocab_size"],
            hidden_size=temporal_params["dim"],
            num_attention_heads=temporal_params["n_heads"],
            bos_token_id=dptts_params["bos_token_id"],
            eos_token_id=dptts_params["eos_token_id"],
            text_pad_token_id=dptts_params["text_pad_token_id"],
            acoustic_infer_token_id=dptts_params["acoustic_infer_token_id"],
            acoustic_delay_pad_token_id=dptts_params["acoustic_delay_pad_token_id"],
            acoustic_delay_eos_token_id=dptts_params["acoustic_delay_eos_token_id"],
            acoustic_delay_num_tokens=dptts_params["acoustic_delay_num_tokens"],
        )

        config.save_pretrained(tmp_model_path)

        generation_config = GenerationConfig(
            do_sample=True,
            temperature=0.6,
            top_p=0.9,
            bos_token_id=dptts_params["bos_token_id"],
            eos_token_id=dptts_params["eos_token_id"],
        )
        generation_config.save_pretrained(tmp_model_path)

        # Make space so we can load the model properly now.
        del state_dict
        del loaded_temporal
        del loaded_depth
        gc.collect()

        print("Loading the checkpoint in a dptts model.")
        model = DpttsForCausalLM.from_pretrained(
            tmp_model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        )

        # Avoid saving this as part of the config.
        del model.config._name_or_path
        model.config.torch_dtype = torch.float16

        print("Saving to disk.")
        model.save_pretrained(model_path, safe_serialization=safe_serialization)


def write_tokenizer(
    tokenizer_path,
    input_tokenizer_path,
):
    print("Converting the tokenizer.")
    tokenizer_class = (
        LlamaTokenizer if LlamaTokenizerFast is None else LlamaTokenizerFast
    )
    try:
        tokenizer = tokenizer_class(input_tokenizer_path)
    except Exception:
        raise ValueError(
            "Failed to instantiate tokenizer. Please, make sure you have sentencepiece and protobuf installed."
        )

    print(f"Saving a {tokenizer_class.__name__} to {tokenizer_path}.")
    tokenizer.save_pretrained(tokenizer_path)
    return tokenizer


def convert(
    input_dir: str,
    output_dir: str,
    safe_serialization: bool = True,
):
    spm_path = os.path.join(input_dir, "tokenizer.model")
    write_tokenizer(
        output_dir,
        spm_path,
    )
    write_model(
        model_path=output_dir,
        input_base_path=input_dir,
        safe_serialization=safe_serialization,
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "template"),
        help="Path to the input directory.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Path to the output directory.",
    )
    input_dir = parser.parse_args().input_dir
    output_dir = parser.parse_args().output_dir
    convert(input_dir, output_dir)
