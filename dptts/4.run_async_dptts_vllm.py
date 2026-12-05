import asyncio
import multiprocessing as mp
import os
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from logging import getLogger
from multiprocessing import Pipe
from multiprocessing.pool import Pool
from typing import Optional

import models.dptts
import models.dptts_hf
import torch

from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.usage.usage_lib import UsageContext

mp.set_start_method("spawn", True)
logger = getLogger(__name__)


###### 工作进程 ######

engine: Optional[AsyncLLMEngine] = None
loop: Optional[asyncio.AbstractEventLoop] = None
loop_thread: Optional[threading.Thread] = None


def init_worker_process(model_path, model_name):
    logger.info(f"Init VLLM worker process {model_path} {model_name}")
    try:
        global engine, loop, loop_thread
        engine_args = AsyncEngineArgs(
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
        logger.info(f"Init VLLM engine {model_path} {model_name}")
        engine = AsyncLLMEngine.from_engine_args(engine_args)
        logger.info(f"Init VLLM engine success {model_path} {model_name}")
        loop = asyncio.new_event_loop()
        loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
        loop_thread.start()
        logger.info(f"Init VLLM worker process success {model_path} {model_name}")
    except Exception as e:
        logger.error(f"Init VLLM worker process error", exc_info=e)


async def get_engine_results(results_generator):
    final_output = None
    async for request_output in results_generator:
        final_output = request_output
    return final_output


async def infer_vllm_async(prompt_token_ids: list[int], result_pipe, is_stream):
    with result_pipe:
        try:

            sampling_params = SamplingParams(temperature=0.0, max_tokens=200)
            request_id = str(uuid.uuid4().hex)

            results_generator = engine.generate(
                {"prompt_token_ids": prompt_token_ids},
                sampling_params,
                request_id,
            )

            if is_stream:
                async for request_output in results_generator:
                    result = request_output.outputs[0].token_ids
                    if request_output.finished:
                        result.append(None)  # 结束标志最后一个元素为 None
                    result_pipe.send(result)
                result_pipe.send(None)  # 结束标志
            else:
                final_output = None
                async for request_output in results_generator:
                    final_output = request_output
                assert final_output is not None
                result = final_output.outputs[0].token_ids
                result_pipe.send(result)
        except BrokenPipeError as e:
            logger.warning("Vllm result pipe broken")
        except Exception as e:
            logger.error(f"VLLM inference error", exc_info=e)
            result_pipe.send(None)


def infer_vllm(ar_prompt, result_pipe, is_stream=False):
    asyncio.run_coroutine_threadsafe(
        infer_vllm_async(ar_prompt, result_pipe, is_stream), loop
    )


###### 主进程 ######

load_vllm_lock = asyncio.Lock()
vllm_pool: Optional[Pool] = None
loop_executor = ThreadPoolExecutor(
    max_workers=10,
    thread_name_prefix="loop_executor",
)


async def infer_ar(
    is_stream=False,
    stream_chunk_first=75,
    stream_chunk=75,
    stream_overlap=10,
    stream_head_overlap=0,
):
    text_tokens_for_llama = torch.randint(
        0,
        2048,
        (129 + 100,),
    ).tolist()
    t1 = time.time()
    result_reader_pipe, result_writer_pipe = Pipe()

    def result_reader_pipe_receiver():
        if result_reader_pipe.poll(timeout=10):
            return result_reader_pipe.recv()
        else:
            return None

    if is_stream:
        with result_reader_pipe:
            # pool.apply_async(
            #     infer_vllm, (text_tokens_for_llama, result_writer_pipe, True)
            # )
            # await asyncio.get_running_loop().run_in_executor(
            #     loop_executor,
            #     lambda: infer_vllm(text_tokens_for_llama, result_writer_pipe, True),
            # )
            infer_vllm(text_tokens_for_llama, result_writer_pipe, True)
            offset = 0
            is_first = True
            while True:
                ar_code = await asyncio.get_running_loop().run_in_executor(
                    loop_executor,
                    result_reader_pipe_receiver,
                )
                if ar_code is None:
                    return

                is_finished = ar_code[-1] is None
                if is_finished:
                    ar_code = ar_code[:-1]

                curr_stream_chunk = stream_chunk_first if is_first else stream_chunk
                if (
                    len(ar_code) - offset < curr_stream_chunk + stream_overlap
                    and not is_finished
                ):
                    continue

                target_ar_len = len(ar_code)
                if target_ar_len <= 0:
                    raise ValueError("target_ar_len <= 0")

                ar_time = time.time() - t1
                t1 = time.time()

                yield {
                    "target_ar": ar_code,
                    # -1 是减去 1024 token 的占位
                    "target_ar_len": target_ar_len,
                    "stream_chunk": curr_stream_chunk,
                    "stream_offset": max(offset - stream_head_overlap, 0),
                    "stream_overlap": stream_overlap if not is_finished else 0,
                    "ar_time": ar_time,
                }
                offset += curr_stream_chunk
                is_first = False
    else:
        with result_reader_pipe:
            # pool.apply_async(
            #     infer_vllm, (text_tokens_for_llama, result_writer_pipe, True)
            # )
            # await asyncio.get_running_loop().run_in_executor(
            #     loop_executor,
            #     lambda: infer_vllm(text_tokens_for_llama, result_writer_pipe, False),
            # )
            infer_vllm(text_tokens_for_llama, result_writer_pipe, False)
            ar_code = await asyncio.get_running_loop().run_in_executor(
                loop_executor,
                result_reader_pipe_receiver,
            )
            if ar_code is None:
                return

        ar_time = time.time() - t1

        target_ar_len = len(ar_code)
        if target_ar_len <= 0:
            raise ValueError("target_ar_len <= 0")

        yield {
            "target_ar": ar_code,
            "target_ar_len": target_ar_len,
            "stream_chunk": 0,
            "stream_offset": 0,
            "stream_overlap": 0,
            "ar_time": ar_time,
        }


async def main():
    token_num = 0

    async def task():
        nonlocal token_num
        while True:
            try:
                ar_iter = infer_ar(
                    is_stream=True,
                    stream_chunk_first=1,
                    stream_chunk=1,
                    stream_overlap=0,
                    stream_head_overlap=0,
                )
                last_target_ar_len = 0
                async for ar_dict in ar_iter:
                    token_num += ar_dict["target_ar_len"] - last_target_ar_len
                    last_target_ar_len = ar_dict["target_ar_len"]
            except Exception as e:
                print(e)
                traceback.print_exc()

    async def statistics():
        nonlocal token_num
        while True:
            await asyncio.sleep(1)
            print(f"token/s: {token_num}")
            token_num = 0

    await asyncio.gather(*([task() for _ in range(50)] + [statistics()]))


if __name__ == "__main__":
    init_worker_process(
        "/home/kermit/MyCode/vllm/dptts/ar",
        "dptts",
    )
    asyncio.run(main())
