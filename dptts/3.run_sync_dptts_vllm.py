import argparse
import numpy as np
import torch
import models.dptts
import models.dptts_hf
from models.dptts_token_adapter import (
    get_real_tokens,
    set_fake_token,
)

from vllm import LLM, SamplingParams

def get_random_prompt() -> str:
    return torch.randint(0, 1024, (200, 8)).numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the model directory.",
    )
    model_path = parser.parse_args().model

    llm = LLM(
        model=model_path,
        max_model_len=2048,
        max_seq_len_to_capture=2048,
        # 应该小于 fake vocab size 的一半，fake vocab size 一半用于主进程输入，另一半用于工作进程输入
        max_num_seqs=512,
        max_num_batched_tokens=8192,
        block_size=16,
        gpu_memory_utilization=0.9,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        # enforce_eager=True,
        # enable_cuda_graph=True,
        # disable_sliding_window=True,
        # num_gpu_blocks_override=10,
    )
    # 必须 temperature=0.0 贪婪解码，因为 dptts 在内部 sample
    sampling_params = SamplingParams(temperature=0.0, max_tokens=100)

    prompt_token_ids = get_random_prompt()
    fake_prompt_token_ids = [
        set_fake_token(prompt_token_ids[idx].tolist(), idx, 0)
        for idx in range(prompt_token_ids.shape[0])
    ]

    output = llm.generate({"prompt_token_ids": fake_prompt_token_ids}, sampling_params)

    fake_output_token_ids = output[0].outputs[0].token_ids
    real_output_token_ids = [
        get_real_tokens(fake_id, idx + prompt_token_ids.shape[0])
        for idx, fake_id in enumerate(fake_output_token_ids)
    ]

    print(real_output_token_ids)
