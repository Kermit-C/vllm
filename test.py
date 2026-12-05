from vllm import LLM, SamplingParams

sampling_params = SamplingParams(top_k=1, max_tokens=1)

llm = LLM(
    model="facebook/opt-125m",
    block_size=16,
    max_seq_len_to_capture=8192,
    max_num_batched_tokens=8192,
    max_num_seqs=2048,
)
# llm = LLM(
#     model="~/.cache/huggingface/hub/models--facebook--opt-125m/snapshots/27dcfa74d334bc871f3234de431e71c6eeba5dd6/"
# )


# outputs = llm.generate(
#     [
#         "Hello, my name is",
#         "The president of the United States is",
#         "The capital of France is",
#         "The future of AI is",
#         "你好安师大实打实的",
#     ],
#     sampling_params,
# )

outputs_1 = llm.generate(
    [{"prompt_token_ids": list(range(16))}],
    sampling_params,
)

outputs_2 = llm.generate(
    [{"prompt_token_ids": list(range(32))}],
    sampling_params,
)

outputs_3 = llm.generate(
    [{"prompt_token_ids": list(range(17))}],
    sampling_params,
)


print(1)

# for output in outputs:
#     prompt = output.prompt
#     generated_text = output.outputs[0].text
#     print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
#     outputs = llm.generate(
#         [
#             prompt + generated_text,
#         ],
#         sampling_params,
#     )
