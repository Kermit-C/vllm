from typing import Any, Dict, Iterable, Optional, Set, Tuple, Union

import torch
from torch import nn
from transformers import PreTrainedModel
from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_rope_utils import rope_config_validation
from vllm import ModelRegistry
from vllm.attention import Attention
from vllm.attention.backends.flash_attn import FlashAttentionMetadata
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE,
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.interfaces import SupportsLoRA, SupportsPP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    extract_layer_index,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.model_executor.sampling_metadata import SamplingMetadata
from vllm.sequence import IntermediateTensors
from vllm.utils import is_pin_memory_available
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionMetadata as V1FlashAttentionMetadata,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

from .dptts_hf import DpttsConfig, DpttsLlamaConfig
from .dptts_token_adapter import get_real_tokens, set_fake_token


class DpttsLlamaMLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        bias: bool = False,
        prefix: str = "",
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[intermediate_size] * 2,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=hidden_size,
            bias=bias,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. "
                "Only silu is supported for now."
            )
        self.act_fn = SiluAndMul()

    def forward(self, x):
        x, _ = self.gate_up_proj(x)
        x = self.act_fn(x)
        x, _ = self.down_proj(x)
        return x


class DpttsLlamaAttention(nn.Module):

    def __init__(
        self,
        config: DpttsLlamaConfig,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rope_theta: float = 10000,
        max_position_embeddings: int = 8192,
        quant_config: Optional[QuantizationConfig] = None,
        bias: bool = False,
        bias_o_proj: bool = False,
        cache_config: Optional[CacheConfig] = None,
        prefix: str = "",
        use_attn: bool = True,
    ) -> None:
        super().__init__()
        layer_idx = extract_layer_index(prefix)
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        # MistralConfig has an optional head_dim introduced by Mistral-Nemo
        self.head_dim = getattr(
            config, "head_dim", self.hidden_size // self.total_num_heads
        )
        # Phi models introduced a partial_rotary_factor parameter in the config
        self.partial_rotary_factor = getattr(config, "partial_rotary_factor", 1)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings

        self.qkv_proj = QKVParallelLinear(
            hidden_size=hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )

        self.o_proj = RowParallelLinear(
            input_size=self.total_num_heads * self.head_dim,
            output_size=hidden_size,
            bias=bias_o_proj,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        is_neox_style = True
        is_gguf = quant_config and quant_config.get_name() == "gguf"
        if is_gguf and config.model_type == "Dptts":
            is_neox_style = False

        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            is_neox_style=is_neox_style,
            partial_rotary_factor=self.partial_rotary_factor,
        )

        if hasattr(config, "interleaved_sliding_window"):
            interleaved_sliding_window = config.interleaved_sliding_window
            if isinstance(interleaved_sliding_window, int):
                sliding_window = interleaved_sliding_window
            elif isinstance(interleaved_sliding_window, list):
                sw_idx = layer_idx % len(interleaved_sliding_window)
                sliding_window = interleaved_sliding_window[sw_idx]
            else:
                raise ValueError(
                    f"{type(interleaved_sliding_window)} is not supported."
                )
        else:
            sliding_window = None

        if use_attn:
            self.attn = Attention(
                self.num_heads,
                self.head_dim,
                self.scaling,
                num_kv_heads=self.num_kv_heads,
                cache_config=cache_config,
                quant_config=quant_config,
                per_layer_sliding_window=sliding_window,
                prefix=f"{prefix}.attn",
            )
        else:
            self.attn = PPMissingLayer()

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class DepthDpttsLlamaAttention(DpttsLlamaAttention):

    def __init__(
        self,
        config: DpttsLlamaConfig,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rope_theta: float = 10000,
        max_position_embeddings: int = 8192,
        quant_config: Optional[QuantizationConfig] = None,
        bias: bool = False,
        bias_o_proj: bool = False,
        cache_config: Optional[CacheConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            config,
            hidden_size,
            num_heads,
            num_kv_heads,
            rope_theta,
            max_position_embeddings,
            quant_config,
            bias,
            bias_o_proj,
            cache_config,
            prefix,
            use_attn=False,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        kv_cache: torch.Tensor,
        kv_len: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self._atention_forward(q, k, v, kv_cache, kv_len)
        output, _ = self.o_proj(attn_output)
        return output

    def _atention_forward(
        self,
        q: torch.Tensor,  # [bsz, q_size]
        k: torch.Tensor,  # [bsz, kv_size]
        v: torch.Tensor,  # [bsz, kv_size]
        kv_cache: torch.Tensor,  # [bsz, 2, max_q_len, kv_size]
        kv_len: torch.Tensor,  # [bsz] kv cache 的实际长度
    ) -> torch.Tensor:  # [bsz, q_size]
        bsz = q.size(0)
        max_q_len = kv_cache.size(2)
        q_len = 1  # 每次恒输入一个 q

        q = q.view(
            bsz, self.num_heads, q_len, self.head_dim
        )  # [bsz, num_heads, q_len, head_dim]
        k = k.view(
            bsz, self.num_kv_heads, q_len, self.head_dim
        )  # [bsz, num_kv_heads, q_len, head_dim]
        v = v.view(
            bsz, self.num_kv_heads, q_len, self.head_dim
        )  # [bsz, num_kv_heads, q_len, head_dim]

        # 暂时不支持 GQA
        assert self.num_heads == self.num_kv_heads

        batch_indices = torch.arange(bsz, device=q.device)
        k_flat = k.view(bsz, -1)  # [bsz, num_heads * head_dim]
        v_flat = v.view(bsz, -1)  # [bsz, num_heads * head_dim]
        kv_cache[batch_indices, 0, kv_len] = k_flat
        kv_cache[batch_indices, 1, kv_len] = v_flat

        cache_k = kv_cache[:, 0]  # [bsz, max_q_len, kv_size]
        cache_v = kv_cache[:, 1]  # [bsz, max_q_len, kv_size]
        cache_k = cache_k.view(bsz, max_q_len, self.num_heads, self.head_dim).transpose(
            1, 2
        )  # [bsz, num_heads, max_q_len, head_dim]
        cache_v = cache_v.view(bsz, max_q_len, self.num_heads, self.head_dim).transpose(
            1, 2
        )  # [bsz, num_heads, max_q_len, head_dim]

        # kv len padding mask
        current_seq_lens = kv_len + 1  # [bsz]
        pos_indices = torch.arange(max_q_len, device=q.device).unsqueeze(
            0
        )  # [1, max_q_len]
        current_seq_lens_expanded = current_seq_lens.unsqueeze(1)  # [bsz, 1]
        padding_mask = pos_indices >= current_seq_lens_expanded  # [bsz, max_q_len]
        # causal mask
        query_positions = kv_len.unsqueeze(1)  # [bsz, 1]
        causal_mask = pos_indices > query_positions  # [bsz, max_q_len]
        # 合并 padding mask 和 causal mask
        combined_mask = padding_mask | causal_mask  # [bsz, max_q_len]

        attention_mask = combined_mask.unsqueeze(1).unsqueeze(
            1
        )  # [bsz, 1, 1, max_q_len]
        attention_mask = attention_mask.expand(
            -1, self.num_heads, -1, -1
        )  # [bsz, num_heads, 1, max_q_len]

        q *= self.scaling
        qk = torch.matmul(
            q, cache_k.transpose(-2, -1)
        )  # [bsz, num_heads, 1, max_q_len]

        qk = torch.where(attention_mask, float("-inf"), qk)
        qk = torch.softmax(qk, dim=-1)
        o = torch.matmul(qk, cache_v)  # [bsz, num_heads, 1, head_dim]
        o = o.reshape(bsz, self.num_heads * self.head_dim)

        kv_len += 1

        return o


class DpttsLlamaDecoderLayer(nn.Module):

    def __init__(
        self,
        config: DpttsLlamaConfig,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
        attention_type: type[nn.Module] = DpttsLlamaAttention,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        rope_theta = getattr(config, "rope_theta", 10000)
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
        attention_bias = getattr(config, "attention_bias", False) or getattr(
            config, "bias", False
        )
        bias_o_proj = attention_bias
        if hasattr(config, "qkv_bias"):
            attention_bias = config.qkv_bias

        self.self_attn = attention_type(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=getattr(
                config, "num_key_value_heads", config.num_attention_heads
            ),
            rope_theta=rope_theta,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            bias=attention_bias,
            bias_o_proj=bias_o_proj,
            cache_config=cache_config,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = DpttsLlamaMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            bias=getattr(config, "mlp_bias", False),
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        kv_cache: Optional[torch.Tensor] = None,
        kv_len: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Self Attention
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            kv_cache=kv_cache,
            kv_len=kv_len,
        )

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class DpttsLlamaModel(nn.Module):

    def __init__(
        self,
        *,
        config: DpttsLlamaConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[nn.Module] = DpttsLlamaDecoderLayer,
        attention_type: type[nn.Module] = DpttsLlamaAttention,
    ):
        super().__init__()

        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        lora_config = vllm_config.lora_config

        self.config = config
        self.quant_config = quant_config
        lora_vocab = (
            (lora_config.lora_extra_vocab_size * (lora_config.max_loras or 1))
            if lora_config
            else 0
        )
        self.vocab_size = config.vocab_size + lora_vocab
        self.org_vocab_size = config.vocab_size
        if config.vocab_size is not 0:
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size,
                config.hidden_size,
                org_num_embeddings=config.vocab_size,
                quant_config=quant_config,
            )
        else:
            self.embed_tokens = PPMissingLayer()
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: layer_type(
                config=config,
                cache_config=cache_config,
                quant_config=quant_config,
                attention_type=attention_type,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.aux_hidden_state_layers: tuple[int] = tuple()

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        kv_cache: Optional[torch.Tensor] = None,
        kv_len: Optional[torch.Tensor] = None,
    ) -> Union[
        torch.Tensor, IntermediateTensors, tuple[torch.Tensor, list[torch.Tensor]]
    ]:
        residual = None

        aux_hidden_states = []
        for idx, layer in enumerate(self.layers[self.start_layer : self.end_layer]):
            if idx in self.aux_hidden_state_layers:
                aux_hidden_states.append(hidden_states + residual)
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
                kv_cache[idx] if kv_cache is not None else None,
                kv_len[idx] if kv_len is not None else None,
            )

        hidden_states, _ = self.norm(hidden_states, residual)

        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states


@support_torch_compile  # TEST
class DpttsModel(nn.Module):

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[nn.Module] = DpttsLlamaDecoderLayer,
    ):
        super().__init__()

        self.config: DpttsConfig = vllm_config.model_config.hf_config
        self.depth_config: DpttsLlamaConfig = PretrainedConfig.from_dict(
            vllm_config.model_config.hf_config.depth_config
        )
        self.quant_config = vllm_config.quant_config

        self.codebook_size = self.config.codebook

        self.temporal_ar = self._init_temporal_llama_model(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "temporal_ar"),
            layer_type=layer_type,
        )
        self.depth_ar = self._init_depth_llama_model(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "depth_ar"),
            layer_type=layer_type,
        )
        self.text_embedding = VocabParallelEmbedding(
            self.config.text_vocab_size + 10,
            self.config.hidden_size,
            org_num_embeddings=self.config.text_vocab_size + 10,
            quant_config=self.quant_config,
        )
        self.acoustic_embedding = nn.ModuleList(
            [
                VocabParallelEmbedding(
                    self.config.acoustic_vocab_size + 10,
                    self.config.hidden_size,
                    org_num_embeddings=self.config.acoustic_vocab_size + 10,
                    quant_config=self.quant_config,
                )
                for _ in range(self.codebook_size)
            ]
        )
        self.vocab_size = self.config.acoustic_vocab_size + 2
        self.lm_head = nn.ModuleList(
            [
                ParallelLMHead(
                    self.vocab_size,
                    self.config.hidden_size,
                )
                for _ in range(self.codebook_size)
            ]
        )
        self.first_codebook_vocab_size = self.config.acoustic_vocab_size + 1
        self.follow_codebook_vocab_size = self.config.acoustic_vocab_size
        self.logits_processor = LogitsProcessor(self.vocab_size)

        self.first_codebook_top_p = 0.2
        self.first_codebook_top_k = 6
        self.first_codebook_win_size = 10
        self.first_codebook_tau_r = 0.1
        self.follow_codebook_top_p = 0.8
        self.follow_codebook_top_k = 25
        self.temperature = 1.0
        self.topk_topp_sampler = TopKTopPSampler()

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        weights = list(weights)
        loaded_params: Set[str] = set()
        loaded_temporal_params = self._load_llama_weights(weights, "temporal_ar")
        loaded_depth_params = self._load_llama_weights(weights, "depth_ar")
        loaded_emb_lm_head_params = self._load_emb_lm_head_weights(
            weights, ["text_embedding", "acoustic_embedding", "lm_head"]
        )
        loaded_params.update(loaded_temporal_params)
        loaded_params.update(loaded_depth_params)
        loaded_params.update(loaded_emb_lm_head_params)
        return loaded_params

    def _get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert input_ids.shape[-1] == self.codebook_size

        # 分别取 text 和 acoustic 的 emb
        text_mask = input_ids[:, -1] == -1
        acoustic_mask = input_ids[:, -1] != -1

        embeds = self.text_embedding(
            input_ids[:, 0].clamp(0, self.config.text_vocab_size + 10 - 1)
        )
        embeds *= text_mask.to(embeds.dtype).unsqueeze(-1)
        for idx in range(self.codebook_size):
            embeds += self.acoustic_embedding[idx](
                input_ids[:, idx].clamp(0, self.config.acoustic_vocab_size + 10 - 1)
            ) * (acoustic_mask.to(embeds.dtype).unsqueeze(-1))
        # if torch.max(input_ids[:, -1] == -1) > 0:  # TEST
        #     print("embeds", embeds[:129])

        return embeds

    def forward(
        self,
        input_ids: torch.Tensor,  # [bzs, 8]
        positions: torch.Tensor,  # [bzs,]
        history_ids: torch.Tensor,  # [bzs, first_codebook_win_size, 8]
    ) -> torch.Tensor:  # [bzs, 8]
        hidden_states = self._get_input_embeddings(input_ids)

        # if torch.max(input_ids[:, -1] == -1) > 0:  # TEST
        #     print("hidden_states", hidden_states[:129])
        temporal_hidden_states = self.temporal_ar(positions, hidden_states)
        # if torch.max(input_ids[:, -1] == -1) > 0:  # TEST
        #     print("temporal_hidden_states", temporal_hidden_states[:129])

        depth_hidden_states = temporal_hidden_states
        output_ids = torch.zeros_like(input_ids)

        depth_batch_size = input_ids.shape[0]
        depth_kv_cache = torch.zeros(
            (
                self.depth_config.num_hidden_layers,
                depth_batch_size,
                2,
                self.codebook_size,
                self.depth_config.hidden_size,
            ),
            dtype=depth_hidden_states.dtype,
            device=depth_hidden_states.device,
        )
        depth_kv_len = torch.zeros(
            (
                self.depth_config.num_hidden_layers,
                depth_batch_size,
            ),
            dtype=torch.int32,
            device=depth_hidden_states.device,
        )
        depth_positions = torch.zeros_like(positions)

        depth_logits_mask = torch.zeros(
            (depth_batch_size, self.codebook_size, self.vocab_size),
            dtype=torch.bool,
            device=depth_hidden_states.device,
        )
        depth_logits_mask[:, 0, self.first_codebook_vocab_size :] = True
        depth_logits_mask[:, 1:, self.follow_codebook_vocab_size :] = True

        first_depth_top_k = torch.empty(
            (depth_batch_size,), dtype=torch.int64, device=depth_hidden_states.device
        )
        first_depth_top_p = torch.empty(
            (depth_batch_size,), dtype=torch.float32, device=depth_hidden_states.device
        )
        first_depth_top_k.fill_(self.follow_codebook_top_k)
        first_depth_top_p.fill_(self.follow_codebook_top_p)
        follow_depth_top_k = torch.empty(
            (depth_batch_size,), dtype=torch.int64, device=depth_hidden_states.device
        )
        follow_depth_top_p = torch.empty(
            (depth_batch_size,), dtype=torch.float32, device=depth_hidden_states.device
        )
        follow_depth_top_k.fill_(self.follow_codebook_top_k)
        follow_depth_top_p.fill_(self.follow_codebook_top_p)

        for idx in range(0, self.codebook_size):
            # if torch.max(input_ids[:, -1] == -1) > 0:  # TEST
            #     print("depth_hidden_states a", idx, depth_hidden_states[128])
            depth_hidden_states = self.depth_ar(
                depth_positions,
                depth_hidden_states,
                depth_kv_cache,
                depth_kv_len,
            )
            # if torch.max(input_ids[:, -1] == -1) > 0:  # TEST
            #     print("depth_hidden_states b", idx, depth_hidden_states[128])

            depth_logits = self.logits_processor(
                self.lm_head[idx], depth_hidden_states, None
            )
            depth_logits = torch.where(
                depth_logits_mask[:, idx, :], -float("inf"), depth_logits
            )

            if self.temperature > 0:
                if idx == 0:
                    # 第一层走 RAS
                    depth_logits.div_(self.temperature)
                    depth_ids = self.topk_topp_sampler(
                        depth_logits,
                        {},
                        follow_depth_top_k,
                        follow_depth_top_p,
                    )
                    depth_logits = torch.where(
                        torch.isnan(depth_logits),
                        torch.zeros_like(depth_logits),
                        depth_logits,
                    )  # 预热时会出现 nan，nan 不能到 multinomial
                    random_depth_ids = depth_logits.softmax(dim=1).multinomial(
                        1, replacement=True
                    )[:, 0]

                    rep_num = (history_ids[:, :, 0] == depth_ids.view(-1, 1)).sum(-1)

                    # max_seq_indices = torch.arange(
                    #     history_ids.shape[1], device=history_ids.device
                    # )
                    # win_mask = (
                    #     max_seq_indices.unsqueeze(0) <= positions.unsqueeze(-1)
                    # ) & (
                    #     max_seq_indices.unsqueeze(0)
                    #     > positions.unsqueeze(-1) - self.first_codebook_win_size
                    # )
                    # rep_num = (
                    #     (history_ids[:, :, 0] == depth_ids.view(-1, 1)) * win_mask
                    # ).sum(-1)

                    should_random = (
                        rep_num
                        >= self.first_codebook_win_size * self.first_codebook_tau_r
                    )
                    depth_ids = torch.where(
                        should_random,
                        random_depth_ids,
                        depth_ids,
                    )
                else:
                    # 剩下层走普通 topk topp
                    depth_logits.div_(self.temperature)
                    depth_ids = self.topk_topp_sampler(
                        depth_logits,
                        {},
                        follow_depth_top_k,
                        follow_depth_top_p,
                    )
            else:
                depth_ids = torch.argmax(depth_logits, dim=-1)
            output_ids[:, idx] = depth_ids
            # if torch.max(input_ids[:, -1] == -1) > 0:  # TEST
            #     print("output_ids", idx, depth_ids[128])

            # 获取 acoustic emb
            depth_acoustic_embed = self.acoustic_embedding[idx](depth_ids)
            depth_hidden_states = depth_acoustic_embed + temporal_hidden_states
            depth_positions += 1

        # if torch.max(input_ids[:, -1] == -1) > 0:  # TEST
        #     print("output_ids", output_ids[positions.max().item()])
        # if input_ids.shape[0] == 1:  # TEST
        #     print("output_ids", output_ids[0])
        return output_ids

    def _init_temporal_llama_model(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[nn.Module] = DpttsLlamaDecoderLayer,
    ):
        return DpttsLlamaModel(
            config=PretrainedConfig.from_dict(
                vllm_config.model_config.hf_config.temporal_config
            ),
            vllm_config=vllm_config,
            prefix=prefix,
            layer_type=layer_type,
            attention_type=DpttsLlamaAttention,
        )

    def _init_depth_llama_model(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[nn.Module] = DpttsLlamaDecoderLayer,
    ):
        return DpttsLlamaModel(
            config=PretrainedConfig.from_dict(
                vllm_config.model_config.hf_config.depth_config
            ),
            vllm_config=vllm_config,
            prefix=prefix,
            layer_type=layer_type,
            attention_type=DepthDpttsLlamaAttention,
        )

    def _load_llama_weights(
        self, weights: Iterable[Tuple[str, torch.Tensor]], prefix: str
    ) -> Set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        params_dict = dict(self.named_parameters())
        loaded_params: Set[str] = set()
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if self.quant_config is not None and (
                scale_name := self.quant_config.get_cache_scale(name)
            ):
                # Loading kv cache quantization scales
                param = params_dict[scale_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                loaded_weight = (
                    loaded_weight if loaded_weight.dim() == 0 else loaded_weight[0]
                )
                weight_loader(param, loaded_weight)
                loaded_params.add(scale_name)
                continue
            if "scale" in name:
                # Remapping the name of FP8 kv-scale.
                name = maybe_remap_kv_scale_name(name, params_dict)
                if name is None:
                    continue

            if prefix not in name:
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue

                if is_pp_missing_parameter(name, self):
                    continue

                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue

                if is_pp_missing_parameter(name, self):
                    continue

                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params

    def _load_emb_lm_head_weights(
        self, weights: Iterable[Tuple[str, torch.Tensor]], prefix_list: list[str]
    ) -> Set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: Set[str] = set()
        for name, loaded_weight in weights:
            if not any(prefix in name for prefix in prefix_list):
                continue
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class DpttsForCausalLM(nn.Module, SupportsLoRA):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    # LoRA specific attributes
    embedding_modules = {
        "embed_tokens": "input_embeddings",
    }
    embedding_padding_modules = []

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[nn.Module] = DpttsLlamaDecoderLayer,
    ):
        super().__init__()
        self.config: DpttsConfig = vllm_config.model_config.hf_config
        self.lora_config = vllm_config.lora_config

        self.codebook_size = self.config.codebook
        self.vocab_size = self.config.vocab_size
        self.eos_token_id = self.config.eos_token_id
        self.acoustic_delay_eos_token_id = self.config.acoustic_delay_eos_token_id
        self.acoustic_delay_num_tokens = self.config.acoustic_delay_num_tokens

        self.model = self._init_model(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
            layer_type=layer_type,
        )

        self.make_empty_intermediate_tensors = (
            self.model.temporal_ar.make_empty_intermediate_tensors
        )

        # 预先创建 tensor
        self.scheduler_config = vllm_config.scheduler_config
        self.device_config = vllm_config.device_config
        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.pin_memory = is_pin_memory_available()

        self.input_ids_cpu = torch.empty(
            self.max_num_tokens,
            dtype=torch.int32,
            device="cpu",
            pin_memory=self.pin_memory,
        )
        self.positions_cpu = torch.empty(
            self.max_num_tokens,
            dtype=torch.int32,
            device="cpu",
            pin_memory=self.pin_memory,
        )
        self.full_input_ids_cpu = torch.empty(
            (self.max_num_tokens, self.codebook_size),
            dtype=torch.int32,
            device="cpu",
            pin_memory=self.pin_memory,
        )
        self.full_input_ids = torch.empty(
            (self.max_num_tokens, self.codebook_size),
            dtype=torch.int32,
            device=self.device_config.device,
        )
        self.full_history_ids_cpu = torch.empty(
            (
                self.max_num_tokens,
                self.model.first_codebook_win_size,
                self.codebook_size,
            ),
            dtype=torch.int32,
            device="cpu",
            pin_memory=self.pin_memory,
        )
        self.full_history_ids = torch.empty(
            (
                self.max_num_tokens,
                self.model.first_codebook_win_size,
                self.codebook_size,
            ),
            dtype=torch.int32,
            device=self.device_config.device,
        )
        self.full_output_ids_cpu = torch.empty(
            (self.max_num_tokens, self.codebook_size),
            dtype=torch.int32,
            device="cpu",
            pin_memory=self.pin_memory,
        )
        self.output_ids_cpu = torch.empty(
            self.max_num_tokens,
            dtype=torch.int32,
            device="cpu",
            pin_memory=self.pin_memory,
        )
        self.output_ids = torch.empty(
            self.max_num_tokens,
            dtype=torch.int32,
            device=self.device_config.device,
        )
        self.model_output = torch.empty(
            (self.max_num_tokens, self.vocab_size),
            dtype=self.model.lm_head[0].weight.dtype,
            device=self.device_config.device,
        )

        # 全局上下文
        from vllm.v1.worker.gpu_model_runner import global_gpu_model_runner

        self.requests: dict[str, CachedRequestState] = global_gpu_model_runner.requests
        self.input_batch: InputBatch = global_gpu_model_runner.input_batch
        self.query_start_loc_cpu: torch.Tensor = (
            global_gpu_model_runner.query_start_loc_cpu
        )

    def _init_model(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[nn.Module] = DpttsLlamaDecoderLayer,
    ):
        return DpttsModel(vllm_config=vllm_config, prefix=prefix, layer_type=layer_type)

    def _prepare_inputs(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        input_ids_len = input_ids.shape[0]
        self.input_ids_cpu[:input_ids_len].copy_(input_ids, non_blocking=False)
        self.positions_cpu[:input_ids_len].copy_(positions, non_blocking=False)
        # 全 CPU 操作，恢复 real token
        for idx in range(input_ids_len):
            self.full_input_ids_cpu[idx, :] = torch.tensor(
                get_real_tokens(
                    self.input_ids_cpu[idx].item(), self.positions_cpu[idx].item()
                ),
                dtype=self.full_input_ids_cpu.dtype,
            )

        num_reqs = self.input_batch.num_reqs
        req_ids = self.input_batch.req_ids
        query_start_loc_cpu = self.query_start_loc_cpu[: num_reqs + 1]
        history_win_size = self.full_history_ids_cpu.shape[1]
        for req_idx in range(num_reqs):
            req_id = req_ids[req_idx]
            for input_idx in range(
                query_start_loc_cpu[req_idx].item(),
                query_start_loc_cpu[req_idx + 1].item(),
            ):
                for pos_offset_idx in range(0, history_win_size):
                    pos_idx = (
                        self.positions_cpu[input_idx].item()
                        + 1
                        - history_win_size
                        + pos_offset_idx
                    )
                    assert req_id in self.requests
                    history_fake_token_id = self.requests[req_id].get_token_id(pos_idx)
                    history_real_token_id_list = get_real_tokens(
                        history_fake_token_id, pos_idx
                    )
                    self.full_history_ids_cpu[input_idx, pos_offset_idx] = torch.tensor(
                        history_real_token_id_list
                    )

        self.full_input_ids[:input_ids_len].copy_(
            self.full_input_ids_cpu[:input_ids_len], non_blocking=True
        )
        self.full_history_ids[:input_ids_len].copy_(
            self.full_history_ids_cpu[:input_ids_len], non_blocking=True
        )
        return (
            self.full_input_ids[:input_ids_len],
            self.full_history_ids[:input_ids_len],
        )

    def _prepare_outputs(self, full_output_ids: torch.Tensor) -> torch.Tensor:
        output_ids_len = full_output_ids.shape[0]
        self.full_output_ids_cpu[:output_ids_len].copy_(
            full_output_ids, non_blocking=False
        )
        # 全 CPU 操作，存储 real token
        for idx in range(output_ids_len):
            self.output_ids_cpu[idx] = set_fake_token(
                self.full_output_ids_cpu[idx].tolist(),
                self.positions_cpu[idx].item() + 1,
                1,
            )
        self.output_ids[:output_ids_len].copy_(
            self.output_ids_cpu[:output_ids_len], non_blocking=True
        )
        return self.output_ids[:output_ids_len]

    def _check_output_finished(
        self,
        output_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        output_ids_len = output_ids.shape[0]
        num_reqs = self.input_batch.num_reqs
        req_ids = self.input_batch.req_ids
        query_start_loc_cpu = self.query_start_loc_cpu[: num_reqs + 1]

        for idx in range(num_reqs):
            req_id = req_ids[idx]
            position = self.positions_cpu[
                query_start_loc_cpu[idx + 1].item() - 1
            ].item()
            assert req_id in self.requests
            # 获取 delay 位置上的 token id
            delay_fake_token_id = self.requests[req_id].get_token_id(
                position + 1 - self.acoustic_delay_num_tokens
            )
            delay_real_token_list = get_real_tokens(
                delay_fake_token_id, position + 1 - self.acoustic_delay_num_tokens
            )
            # 判断第一码本是否是 delay_eos_token_id，然后置为 eos
            if delay_real_token_list[0] == self.acoustic_delay_eos_token_id:
                self.output_ids_cpu[
                    query_start_loc_cpu[idx] : query_start_loc_cpu[idx + 1]
                ] = self.eos_token_id

        self.output_ids[:output_ids_len].copy_(
            self.output_ids_cpu[:output_ids_len], non_blocking=True
        )
        return self.output_ids[:output_ids_len]

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError()  # 不是多模态模型，不需要在 GPU Model Runner 获取 embedding

    def forward(
        self,
        input_ids: torch.Tensor,  # [bsz,]
        positions: torch.Tensor,  # [bsz,]
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert (
            intermediate_tensors is None
        ), "DPTTS not requires intermediate_tensors of pp"
        assert inputs_embeds is None, "Dptts does not support inputs_embeds"

        full_input_ids, full_history_ids = self._prepare_inputs(input_ids, positions)
        full_output_ids = self.model(
            full_input_ids,
            positions,
            full_history_ids,
        )
        output_ids = self._prepare_outputs(full_output_ids)
        output_ids = self._check_output_finished(output_ids)

        # 直接构造好 logits
        self.model_output[: output_ids.shape[0], :].fill_(0)
        self.model_output[: output_ids.shape[0], :].scatter_(
            dim=1, index=output_ids.unsqueeze(-1).to(torch.int64), value=1
        )
        return self.model_output[: output_ids.shape[0], :]

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> Optional[torch.Tensor]:
        if (
            sampling_metadata is not None
            and sampling_metadata.selected_token_indices is not None
        ):
            return hidden_states.index_select(
                0, sampling_metadata.selected_token_indices
            )
        else:
            return hidden_states

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)


ModelRegistry.register_model("DpttsForCausalLM", DpttsForCausalLM)
