#!/usr/bin/env python3
"""
vLLM吞吐量评估脚本 - 直接使用vLLM库
支持离线推理和流式生成测试
"""

import argparse
import asyncio
import gc
import json
import statistics
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import models.dptts
import models.dptts_hf
import torch
from transformers import AutoTokenizer

from vllm import LLM, SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine


class VLLMOfflineBenchmark:
    def __init__(
        self,
        model_name: str,
        tensor_parallel_size: int = 1,
        max_model_len: Optional[int] = None,
        dtype: str = "auto",
        gpu_memory_utilization: float = 0.9,
        **kwargs,
    ):
        """
        初始化vLLM离线推理测试器

        Args:
            model_name: 模型名称或路径
            tensor_parallel_size: 张量并行大小
            max_model_len: 最大模型序列长度
            dtype: 数据类型
            gpu_memory_utilization: GPU内存利用率
        """
        self.model_name = model_name
        self.tensor_parallel_size = tensor_parallel_size

        # 初始化tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # vLLM引擎参数
        self.engine_args = {
            "model": model_name,
            "tensor_parallel_size": tensor_parallel_size,
            "dtype": dtype,
            "gpu_memory_utilization": gpu_memory_utilization,
            "trust_remote_code": True,
            "max_num_seqs": 512,
            "max_num_batched_tokens": 8192,
            **kwargs,
        }

        if max_model_len:
            self.engine_args["max_model_len"] = max_model_len

        self.llm = None
        self.async_engine = None

    def initialize_sync_engine(self):
        """初始化同步引擎"""
        if self.llm is None:
            print("正在初始化vLLM同步引擎...")
            self.llm = LLM(**self.engine_args)
            print("同步引擎初始化完成")

    async def initialize_async_engine(self):
        """初始化异步引擎"""
        if self.async_engine is None:
            print("正在初始化vLLM异步引擎...")
            engine_args = AsyncEngineArgs(**self.engine_args)
            self.async_engine = AsyncLLMEngine.from_engine_args(engine_args)
            print("异步引擎初始化完成")

    def generate_test_prompts(
        self,
        num_prompts: int = 100,
        prompt_length: int = 128,
        varied_length: bool = False,
    ) -> List[str]:
        """生成测试用的prompts"""
        base_prompts = [
            "请详细解释人工智能在现代社会中的重要作用和影响。",
            "描述一下机器学习的主要算法类型及其应用场景。",
            "分析深度学习技术的发展历程和未来趋势。",
            "解释自然语言处理技术的核心原理和实际应用。",
            "讨论计算机视觉在各个行业中的创新应用。",
        ]

        prompts = []
        for i in range(num_prompts):
            base_prompt = base_prompts[i % len(base_prompts)]

            if varied_length:
                # 生成不同长度的prompts
                target_length = prompt_length + (i % 3 - 1) * 32  # ±32 tokens变化
                target_length = max(50, target_length)
            else:
                target_length = prompt_length

            # 扩展到目标长度
            prompt_tokens = self.tokenizer.encode(base_prompt)
            while len(prompt_tokens) < target_length:
                prompt_tokens.extend(
                    prompt_tokens[
                        : min(target_length - len(prompt_tokens), len(prompt_tokens))
                    ]
                )

            expanded_prompt = self.tokenizer.decode(
                prompt_tokens[:target_length], skip_special_tokens=True
            )
            prompts.append(expanded_prompt)

        return prompts

    def run_batch_inference(
        self,
        prompts: List[str],
        max_tokens: int = 256,
        temperature: float = 0.0,
        batch_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """运行批量推理测试"""
        self.initialize_sync_engine()

        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
        )

        print(f"开始批量推理，prompt数量: {len(prompts)}")

        start_time = time.time()

        try:
            if batch_size and batch_size < len(prompts):
                # 分批处理
                all_outputs = []
                for i in range(0, len(prompts), batch_size):
                    batch_prompts = prompts[i : i + batch_size]
                    batch_outputs = self.llm.generate(batch_prompts, sampling_params)
                    all_outputs.extend(batch_outputs)
                    print(
                        f"已完成批次: {i//batch_size + 1}/{(len(prompts)-1)//batch_size + 1}"
                    )
                outputs = all_outputs
            else:
                # 一次性处理所有prompts
                outputs = self.llm.generate(prompts, sampling_params)

            end_time = time.time()

            # 分析结果
            results = []
            for prompt, output in zip(prompts, outputs):
                input_tokens = len(self.tokenizer.encode(prompt))
                output_tokens = len(output.outputs[0].token_ids)

                results.append(
                    {
                        "success": True,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": input_tokens + output_tokens,
                    }
                )

            return self._analyze_batch_results(results, end_time - start_time)

        except Exception as e:
            return {
                "error": f"批量推理失败: {str(e)}",
                "total_time": time.time() - start_time,
            }

    async def run_async_inference(
        self,
        prompts: List[str],
        max_tokens: int = 256,
        temperature: float = 0.0,
        concurrent_requests: int = 10,
    ) -> Dict[str, Any]:
        """运行异步推理测试"""
        await self.initialize_async_engine()

        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
        )

        print(f"开始异步推理，并发数: {concurrent_requests}")

        start_time = time.time()

        # 使用信号量控制并发
        semaphore = asyncio.Semaphore(concurrent_requests)

        async def generate_single(prompt: str) -> Dict[str, Any]:
            async with semaphore:
                try:
                    request_start = time.time()
                    async for output in self.async_engine.generate(
                        prompt, sampling_params, request_id=f"req_{str(uuid.uuid4())}"
                    ):
                        pass  # 等待生成完成

                    request_end = time.time()

                    input_tokens = len(self.tokenizer.encode(prompt))
                    output_tokens = len(output.outputs[0].token_ids)

                    return {
                        "success": True,
                        "latency": request_end - request_start,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": input_tokens + output_tokens,
                    }

                except Exception as e:
                    return {
                        "success": False,
                        "error": str(e),
                        "latency": (
                            time.time() - request_start
                            if "request_start" in locals()
                            else 0
                        ),
                    }

        # 执行所有异步任务
        tasks = [generate_single(prompt) for prompt in prompts]
        results = []

        # 分批执行避免内存问题
        batch_size = min(concurrent_requests, len(tasks))
        for i in range(0, len(tasks), batch_size):
            batch_tasks = tasks[i : i + batch_size]
            batch_results = await asyncio.gather(*batch_tasks, return_exceptions=True)

            for result in batch_results:
                if isinstance(result, Exception):
                    results.append(
                        {"success": False, "error": str(result), "latency": 0}
                    )
                else:
                    results.append(result)

            print(f"已完成: {len(results)}/{len(prompts)}")

        end_time = time.time()
        return self._analyze_async_results(results, end_time - start_time)

    def run_streaming_benchmark(
        self,
        prompts: List[str],
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """运行流式生成测试"""
        self.initialize_sync_engine()

        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
        )

        print(f"开始流式生成测试，prompt数量: {len(prompts)}")

        results = []
        start_time = time.time()

        for i, prompt in enumerate(prompts):
            try:
                request_start = time.time()

                # 流式生成（vLLM的generate方法本身就是优化的批处理）
                outputs = self.llm.generate([prompt], sampling_params)

                request_end = time.time()

                input_tokens = len(self.tokenizer.encode(prompt))
                output_tokens = len(outputs[0].outputs[0].token_ids)

                results.append(
                    {
                        "success": True,
                        "latency": request_end - request_start,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": input_tokens + output_tokens,
                    }
                )

                if (i + 1) % 10 == 0:
                    print(f"已完成: {i + 1}/{len(prompts)}")

            except Exception as e:
                results.append(
                    {
                        "success": False,
                        "error": str(e),
                        "latency": (
                            time.time() - request_start
                            if "request_start" in locals()
                            else 0
                        ),
                    }
                )

        end_time = time.time()
        return self._analyze_async_results(results, end_time - start_time)

    def _analyze_batch_results(
        self, results: List[Dict], total_time: float
    ) -> Dict[str, Any]:
        """分析批量推理结果"""
        successful_results = [r for r in results if r.get("success", False)]

        if not successful_results:
            return {"error": "所有请求都失败了"}

        # Token统计
        total_input_tokens = sum(r["input_tokens"] for r in successful_results)
        total_output_tokens = sum(r["output_tokens"] for r in successful_results)
        total_tokens = sum(r["total_tokens"] for r in successful_results)

        # 吞吐量计算
        requests_per_second = len(successful_results) / total_time
        input_tokens_per_second = total_input_tokens / total_time
        output_tokens_per_second = total_output_tokens / total_time
        total_tokens_per_second = total_tokens / total_time

        return {
            "模式": "批量推理",
            "总体统计": {
                "总请求数": len(results),
                "成功请求数": len(successful_results),
                "成功率": len(successful_results) / len(results) * 100,
                "总用时(秒)": round(total_time, 2),
            },
            "Token统计": {
                "总输入tokens": total_input_tokens,
                "总输出tokens": total_output_tokens,
                "总tokens": total_tokens,
                "平均输入tokens": round(
                    total_input_tokens / len(successful_results), 1
                ),
                "平均输出tokens": round(
                    total_output_tokens / len(successful_results), 1
                ),
            },
            "吞吐量": {
                "请求/秒": round(requests_per_second, 2),
                "输入tokens/秒": round(input_tokens_per_second, 2),
                "输出tokens/秒": round(output_tokens_per_second, 2),
                "总tokens/秒": round(total_tokens_per_second, 2),
            },
        }

    def _analyze_async_results(
        self, results: List[Dict], total_time: float
    ) -> Dict[str, Any]:
        """分析异步推理结果"""
        successful_results = [r for r in results if r.get("success", False)]
        failed_results = [r for r in results if not r.get("success", False)]

        if not successful_results:
            return {"error": "所有请求都失败了", "failed_count": len(failed_results)}

        # 延迟统计
        latencies = [r["latency"] for r in successful_results]

        # Token统计
        total_input_tokens = sum(r["input_tokens"] for r in successful_results)
        total_output_tokens = sum(r["output_tokens"] for r in successful_results)
        total_tokens = sum(r["total_tokens"] for r in successful_results)

        # 吞吐量计算
        requests_per_second = len(successful_results) / total_time
        input_tokens_per_second = total_input_tokens / total_time
        output_tokens_per_second = total_output_tokens / total_time
        total_tokens_per_second = total_tokens / total_time

        analysis = {
            "模式": "异步推理",
            "总体统计": {
                "总请求数": len(results),
                "成功请求数": len(successful_results),
                "失败请求数": len(failed_results),
                "成功率": len(successful_results) / len(results) * 100,
                "总用时(秒)": round(total_time, 2),
            },
            "延迟统计(秒)": {
                "平均延迟": round(statistics.mean(latencies), 3),
                "中位数延迟": round(statistics.median(latencies), 3),
                "最小延迟": round(min(latencies), 3),
                "最大延迟": round(max(latencies), 3),
                "P95延迟": round(sorted(latencies)[int(len(latencies) * 0.95)], 3),
                "P99延迟": round(sorted(latencies)[int(len(latencies) * 0.99)], 3),
                "延迟标准差": round(statistics.stdev(latencies), 3),
            },
            "Token统计": {
                "总输入tokens": total_input_tokens,
                "总输出tokens": total_output_tokens,
                "总tokens": total_tokens,
                "平均输入tokens": round(
                    total_input_tokens / len(successful_results), 1
                ),
                "平均输出tokens": round(
                    total_output_tokens / len(successful_results), 1
                ),
            },
            "吞吐量": {
                "请求/秒": round(requests_per_second, 2),
                "输入tokens/秒": round(input_tokens_per_second, 2),
                "输出tokens/秒": round(output_tokens_per_second, 2),
                "总tokens/秒": round(total_tokens_per_second, 2),
            },
        }

        if failed_results:
            error_summary = {}
            for result in failed_results:
                error = result.get("error", "未知错误")
                error_summary[error] = error_summary.get(error, 0) + 1
            analysis["错误统计"] = error_summary

        return analysis

    def run_memory_benchmark(
        self, prompts: List[str], max_tokens: int = 256
    ) -> Dict[str, Any]:
        """运行内存使用基准测试"""
        print("开始内存使用测试...")

        # 记录初始内存
        torch.cuda.empty_cache()
        initial_memory = (
            torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        )

        self.initialize_sync_engine()

        # 记录模型加载后内存
        model_loaded_memory = (
            torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        )

        sampling_params = SamplingParams(temperature=0.0, max_tokens=max_tokens)

        start_time = time.time()

        # 分批次测试，监控内存变化
        batch_sizes = [1, 5, 10, 20, 50]
        memory_usage = {}

        for batch_size in batch_sizes:
            if batch_size > len(prompts):
                continue

            torch.cuda.empty_cache()
            gc.collect()

            batch_prompts = prompts[:batch_size]

            pre_inference_memory = (
                torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
            )

            try:
                outputs = self.llm.generate(batch_prompts, sampling_params)

                post_inference_memory = (
                    torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
                )
                peak_memory = (
                    torch.cuda.max_memory_allocated()
                    if torch.cuda.is_available()
                    else 0
                )

                memory_usage[f"batch_size_{batch_size}"] = {
                    "推理前内存(MB)": round(pre_inference_memory / 1024 / 1024, 2),
                    "推理后内存(MB)": round(post_inference_memory / 1024 / 1024, 2),
                    "峰值内存(MB)": round(peak_memory / 1024 / 1024, 2),
                    "内存增长(MB)": round(
                        (post_inference_memory - pre_inference_memory) / 1024 / 1024, 2
                    ),
                }

                print(
                    f"批次大小 {batch_size}: 内存使用 {memory_usage[f'batch_size_{batch_size}']['推理后内存(MB)']} MB"
                )

            except Exception as e:
                memory_usage[f"batch_size_{batch_size}"] = {"error": str(e)}

        end_time = time.time()

        return {
            "模式": "内存基准测试",
            "内存统计": {
                "初始内存(MB)": round(initial_memory / 1024 / 1024, 2),
                "模型加载后内存(MB)": round(model_loaded_memory / 1024 / 1024, 2),
                "模型内存占用(MB)": round(
                    (model_loaded_memory - initial_memory) / 1024 / 1024, 2
                ),
                "当前GPU内存(MB)": (
                    round(torch.cuda.memory_allocated() / 1024 / 1024, 2)
                    if torch.cuda.is_available()
                    else 0
                ),
                "GPU峰值内存(MB)": (
                    round(torch.cuda.max_memory_allocated() / 1024 / 1024, 2)
                    if torch.cuda.is_available()
                    else 0
                ),
            },
            "批次内存使用": memory_usage,
            "测试用时(秒)": round(end_time - start_time, 2),
        }

    def run_comprehensive_benchmark(
        self,
        num_prompts: int = 100,
        prompt_length: int = 128,
        max_tokens: int = 256,
        batch_sizes: List[int] = None,
        concurrent_levels: List[int] = None,
        test_memory: bool = True,
        varied_length: bool = False,
    ) -> None:
        """运行综合性能测试"""
        if batch_sizes is None:
            batch_sizes = [10, 20, 50, 100]
        if concurrent_levels is None:
            concurrent_levels = [5, 10, 20]

        print(f"=== vLLM 离线推理吞吐量评估 ===")
        print(f"模型: {self.model_name}")
        print(f"张量并行: {self.tensor_parallel_size}")
        print(f"测试参数:")
        print(f"  - 请求数量: {num_prompts}")
        print(f"  - 输入长度: {prompt_length} tokens")
        print(f"  - 输出长度: {max_tokens} tokens")
        print(f"  - 批次大小: {batch_sizes}")
        print(f"  - 并发级别: {concurrent_levels}")
        print(f"  - 可变长度: {varied_length}")
        print("=" * 50)

        # 生成测试数据
        prompts = self.generate_test_prompts(num_prompts, prompt_length, varied_length)

        all_results = {}

        # 1. 内存基准测试
        if test_memory:
            print("\n🧠 内存使用测试")
            print("-" * 30)
            try:
                memory_result = self.run_memory_benchmark(prompts[:20], max_tokens)
                self._print_results(memory_result)
                all_results["memory_benchmark"] = memory_result
            except Exception as e:
                print(f"内存测试失败: {e}")

        # 2. 批量推理测试
        print("\n📦 批量推理测试")
        print("-" * 30)

        for batch_size in batch_sizes:
            if batch_size > num_prompts:
                continue

            print(f"\n批次大小: {batch_size}")
            try:
                batch_result = self.run_batch_inference(
                    prompts, max_tokens, batch_size=batch_size
                )
                self._print_results(batch_result)
                all_results[f"batch_size_{batch_size}"] = batch_result

                # 清理内存
                torch.cuda.empty_cache()
                gc.collect()

            except Exception as e:
                print(f"批次大小 {batch_size} 测试失败: {e}")

        # 3. 异步推理测试
        print("\n⚡ 异步推理测试")
        print("-" * 30)

        # 重新初始化异步引擎
        if self.llm:
            del self.llm
            self.llm = None
        torch.cuda.empty_cache()
        gc.collect()

        for concurrency in concurrent_levels:
            print(f"\n并发级别: {concurrency}")
            try:
                async_result = asyncio.run(
                    self.run_async_inference(
                        prompts, max_tokens, concurrent_requests=concurrency
                    )
                )
                self._print_results(async_result)
                all_results[f"async_concurrency_{concurrency}"] = async_result

            except Exception as e:
                print(f"并发级别 {concurrency} 测试失败: {e}")

        # 4. 流式生成测试
        print("\n🌊 流式生成测试")
        print("-" * 30)

        # 重新初始化同步引擎
        if self.async_engine:
            del self.async_engine
            self.async_engine = None
        torch.cuda.empty_cache()
        gc.collect()

        try:
            streaming_result = self.run_streaming_benchmark(prompts[:50], max_tokens)
            self._print_results(streaming_result)
            all_results["streaming_benchmark"] = streaming_result
        except Exception as e:
            print(f"流式生成测试失败: {e}")

        # 保存详细结果
        timestamp = int(time.time())
        result_file = f"vllm_offline_benchmark_{timestamp}.json"

        with open(result_file, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

        print(f"\n💾 详细结果已保存到: {result_file}")

        # 生成性能摘要
        self._generate_performance_summary(all_results)

    def _print_results(self, results: Dict[str, Any]) -> None:
        """打印测试结果"""
        if "error" in results:
            print(f"❌ 测试失败: {results['error']}")
            return

        for category, stats in results.items():
            if isinstance(stats, dict):
                print(f"\n{category}:")
                for key, value in stats.items():
                    if isinstance(value, dict):
                        print(f"  {key}:")
                        for k, v in value.items():
                            print(f"    {k}: {v}")
                    else:
                        if isinstance(value, (int, float)):
                            if "延迟" in key or "用时" in key:
                                print(f"  {key}: {value}s")
                            elif "率" in key:
                                print(f"  {key}: {value}%")
                            else:
                                print(f"  {key}: {value}")
                        else:
                            print(f"  {key}: {value}")

    def _generate_performance_summary(self, all_results: Dict[str, Any]) -> None:
        """生成性能摘要报告"""
        print("\n" + "=" * 60)
        print("📊 性能摘要报告")
        print("=" * 60)

        # 找出最佳批量推理性能
        batch_results = {
            k: v for k, v in all_results.items() if k.startswith("batch_size_")
        }
        if batch_results:
            best_batch = max(
                batch_results.items(),
                key=lambda x: x[1].get("吞吐量", {}).get("总tokens/秒", 0),
            )
            print(f"\n🥇 最佳批量推理:")
            print(f"  批次大小: {best_batch[0].replace('batch_size_', '')}")
            print(f"  吞吐量: {best_batch[1]['吞吐量']['总tokens/秒']} tokens/秒")
            print(f"  请求吞吐: {best_batch[1]['吞吐量']['请求/秒']} 请求/秒")

        # 找出最佳异步推理性能
        async_results = {
            k: v for k, v in all_results.items() if k.startswith("async_concurrency_")
        }
        if async_results:
            best_async = max(
                async_results.items(),
                key=lambda x: x[1].get("吞吐量", {}).get("总tokens/秒", 0),
            )
            print(f"\n⚡ 最佳异步推理:")
            print(f"  并发级别: {best_async[0].replace('async_concurrency_', '')}")
            print(f"  吞吐量: {best_async[1]['吞吐量']['总tokens/秒']} tokens/秒")
            print(f"  平均延迟: {best_async[1]['延迟统计(秒)']['平均延迟']}s")
            print(f"  P95延迟: {best_async[1]['延迟统计(秒)']['P95延迟']}s")

        # 内存使用情况
        if "memory_benchmark" in all_results:
            memory_info = all_results["memory_benchmark"]["内存统计"]
            print(f"\n🧠 内存使用:")
            print(f"  模型内存: {memory_info['模型内存占用(MB)']} MB")
            print(f"  峰值内存: {memory_info['GPU峰值内存(MB)']} MB")

        print("\n" + "=" * 60)

    def cleanup(self):
        """清理资源"""
        if self.llm:
            del self.llm
            self.llm = None
        if self.async_engine:
            del self.async_engine
            self.async_engine = None

        torch.cuda.empty_cache()
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description="vLLM离线推理吞吐量评估工具")
    parser.add_argument("--model", required=True, help="模型名称或路径")
    parser.add_argument(
        "--tensor-parallel-size", type=int, default=1, help="张量并行大小"
    )
    parser.add_argument("--max-model-len", type=int, help="最大模型序列长度")
    parser.add_argument(
        "--dtype", default="auto", help="数据类型 (auto, float16, bfloat16)"
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="GPU内存利用率 (0.0-1.0)",
    )
    parser.add_argument("--num-prompts", type=int, default=100, help="测试请求数量")
    parser.add_argument(
        "--prompt-length", type=int, default=128, help="输入prompt长度(tokens)"
    )
    parser.add_argument("--max-tokens", type=int, default=256, help="最大生成token数")
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[10, 20, 50, 100],
        help="批次大小列表",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        nargs="+",
        default=[5, 10, 20],  # TODO: 这里用多个的时候，第二次迭代 engine 就 dead 了
        help="异步并发级别列表",
    )
    parser.add_argument("--no-memory-test", action="store_true", help="跳过内存测试")
    parser.add_argument(
        "--varied-length", action="store_true", help="使用可变长度的prompts"
    )
    parser.add_argument(
        "--test-mode",
        choices=["all", "batch", "async", "streaming", "memory"],
        default="all",
        help="测试模式",
    )
    parser.add_argument("--output-dir", default=".", help="结果输出目录")

    args = parser.parse_args()

    # 检查CUDA可用性
    if not torch.cuda.is_available():
        print("⚠️  警告: CUDA不可用，将使用CPU进行推理")
        if args.tensor_parallel_size > 1:
            print("CPU模式下设置tensor_parallel_size为1")
            args.tensor_parallel_size = 1

    try:
        # 初始化基准测试器
        benchmark = VLLMOfflineBenchmark(
            model_name=args.model,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_model_len,
            dtype=args.dtype,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )

        print(f"🚀 开始vLLM离线推理性能测试")
        print(f"模型: {args.model}")
        print(f"设备: {'GPU' if torch.cuda.is_available() else 'CPU'}")
        if torch.cuda.is_available():
            print(f"GPU数量: {torch.cuda.device_count()}")
            print(f"张量并行: {args.tensor_parallel_size}")

        # 根据测试模式执行不同的测试
        if args.test_mode == "all":
            benchmark.run_comprehensive_benchmark(
                num_prompts=args.num_prompts,
                prompt_length=args.prompt_length,
                max_tokens=args.max_tokens,
                batch_sizes=args.batch_sizes,
                concurrent_levels=args.concurrency,
                test_memory=not args.no_memory_test,
                varied_length=args.varied_length,
            )

        elif args.test_mode == "batch":
            print("\n📦 仅运行批量推理测试")
            prompts = benchmark.generate_test_prompts(
                args.num_prompts, args.prompt_length, args.varied_length
            )

            for batch_size in args.batch_sizes:
                if batch_size > args.num_prompts:
                    continue
                print(f"\n批次大小: {batch_size}")
                result = benchmark.run_batch_inference(
                    prompts, args.max_tokens, batch_size=batch_size
                )
                benchmark._print_results(result)

        elif args.test_mode == "async":
            print("\n⚡ 仅运行异步推理测试")
            prompts = benchmark.generate_test_prompts(
                args.num_prompts, args.prompt_length, args.varied_length
            )

            for concurrency in args.concurrency:
                print(f"\n并发级别: {concurrency}")
                result = asyncio.run(
                    benchmark.run_async_inference(
                        prompts, args.max_tokens, concurrent_requests=concurrency
                    )
                )
                benchmark._print_results(result)

        elif args.test_mode == "streaming":
            print("\n🌊 仅运行流式生成测试")
            prompts = benchmark.generate_test_prompts(
                min(50, args.num_prompts), args.prompt_length, args.varied_length
            )
            result = benchmark.run_streaming_benchmark(prompts, args.max_tokens)
            benchmark._print_results(result)

        elif args.test_mode == "memory":
            print("\n🧠 仅运行内存测试")
            prompts = benchmark.generate_test_prompts(20, args.prompt_length)
            result = benchmark.run_memory_benchmark(prompts, args.max_tokens)
            benchmark._print_results(result)

        print("\n✅ 测试完成!")

    except KeyboardInterrupt:
        print("\n⚠️  测试被用户中断")
    except Exception as e:
        print(f"\n❌ 测试过程中发生错误: {e}")
        import traceback

        traceback.print_exc()
    finally:
        # 清理资源
        if "benchmark" in locals():
            benchmark.cleanup()
        print("🧹 资源清理完成")


if __name__ == "__main__":
    main()

# # 基本测试
# python 5.run_dptts_vllm_throughout.py --model "/home/kermit/MyCode/vllm/dptts/ar" --num-prompts 100

# # 高性能配置测试
# python 5.run_dptts_vllm_throughout.py \
#     --model "/home/kermit/MyCode/vllm/dptts/ar" \
#     --tensor-parallel-size 2 \
#     --gpu-memory-utilization 0.95 \
#     --num-prompts 200 \
#     --batch-sizes 20 50 100 \
#     --concurrency 10 20 50

# # 仅测试批量推理
# python 5.run_dptts_vllm_throughout.py \
#     --model "/home/kermit/MyCode/vllm/dptts/ar" \
#     --test-mode batch \
#     --batch-sizes 10 20 50

# # 内存基准测试
# python 5.run_dptts_vllm_throughout.py \
#     --model "/home/kermit/MyCode/vllm/dptts/ar" \
#     --test-mode memory
