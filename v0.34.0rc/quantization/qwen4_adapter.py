# -*- coding: utf-8 -*-
"""msmodelslim model adapter plugin for Qwen4-35B-A3B (arch: Qwen4ExpForConditionalGeneration).

Basis: msmodelslim 26.1.0 shipped Qwen3_5ModelAdapter (qwen3_5_moe), which already implements
 - layer-wise loading of `model.language_model.layers.N`
 - fused-expert (experts.gate_up_proj / experts.down_proj) -> per-expert nn.Linear conversion
 - MoE fused-weight checkpoint names identical to the Qwen4 family (verified against
   /data/models/Qwen3.8-Flash-Next-w8a8-mtp/quant_model_description.json on 108)

Overrides needed for Qwen4 (all verified against transformers 5.19 modeling_qwen4_exp.py):
 1. init_model: Qwen4ExpForConditionalGeneration instead of Qwen3_5* classes
 2. handle_dataset: text-only calibration (Qwen4 text decoder does not need images for PTQ)
 3. generate_model_forward: Qwen4 text-decoder forward (PLE / hc_count / conv_mask) instead of
    the Qwen3.5 VLM fusion forward
 4. generate_decoder_layer: 40 text layers only; MTP (mtp.*, kept BF16) is copied verbatim
    in post-processing instead of being loaded through the Qwen3.5 MTP predictor class
 5. MoE fusion: Qwen4 router honours config.norm_topk_prob, so we use our own converter
"""

from typing import Any, Generator, List, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen4ExpForConditionalGeneration
from transformers.activations import ACT2FN
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

from unittest.mock import patch

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.model.qwen3_5_moe.model_adapter import Qwen3_5ModelAdapter, default_dtype
from msmodelslim.model.qwen3_5_moe.moe_utils import Qwen3_5MoeExpertMLP
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.security import get_valid_read_path


class _ZeroPLE(nn.Module):
    """Placeholder for the PLE (Engram) sub-layer during PTQ calibration."""

    def forward(self, hidden_states, input_ids=None, past_key_values=None, conv_mask=None, **kwargs):
        return torch.zeros_like(hidden_states)


class Qwen4MoeRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.norm_topk_prob = getattr(config, "norm_topk_prob", False)
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)
        router_probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        router_top_value = router_top_value.to(router_logits.dtype)
        return router_logits, router_top_value, router_indices


class Qwen4MoeBlockWithMLP(nn.Module):
    """Sparse MoE block with per-expert nn.Linear layers (calibration-equivalent to Qwen4)."""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.act_fn = ACT2FN[config.hidden_act]
        self.gate = Qwen4MoeRouter(config)
        self.experts = nn.ModuleList(
            [Qwen3_5MoeExpertMLP(self.hidden_dim, self.intermediate_dim, self.act_fn)
             for _ in range(self.num_experts)]
        )
        self.shared_expert = Qwen3_5MoeExpertMLP(
            config.hidden_size, config.shared_expert_intermediate_size, self.act_fn
        )
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        flat = hidden_states.view(-1, hidden_dim)
        shared_out = self.shared_expert(flat)
        _, routing_weights, selected_experts = self.gate(flat)

        expert_output = torch.zeros_like(flat)
        with torch.no_grad():
            expert_mask = F.one_hot(selected_experts, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            cur = self.experts[expert_idx](flat[token_idx])
            cur = cur * routing_weights[token_idx, top_k_pos, None]
            expert_output.index_add_(0, token_idx, cur.to(expert_output.dtype))

        shared_out = F.sigmoid(self.shared_expert_gate(flat)) * shared_out
        out = expert_output + shared_out
        return out.reshape(batch_size, sequence_length, hidden_dim)


def convert_experts_to_mlp(original_moe_block, config) -> Qwen4MoeBlockWithMLP:
    new_block = Qwen4MoeBlockWithMLP(config)
    with torch.no_grad():
        new_block.gate.weight.copy_(original_moe_block.gate.weight)
        for i in range(config.num_experts):
            gate_up = original_moe_block.experts.gate_up_proj[i]
            gate_w, up_w = gate_up.chunk(2, dim=0)
            new_block.experts[i].gate_proj.weight.copy_(gate_w)
            new_block.experts[i].up_proj.weight.copy_(up_w)
            new_block.experts[i].down_proj.weight.copy_(original_moe_block.experts.down_proj[i])
        new_block.shared_expert.gate_proj.weight.copy_(original_moe_block.shared_expert.gate_proj.weight)
        new_block.shared_expert.up_proj.weight.copy_(original_moe_block.shared_expert.up_proj.weight)
        new_block.shared_expert.down_proj.weight.copy_(original_moe_block.shared_expert.down_proj.weight)
        new_block.shared_expert_gate.weight.copy_(original_moe_block.shared_expert_gate.weight)
    return new_block.to(
        device=original_moe_block.gate.weight.device,
        dtype=original_moe_block.gate.weight.dtype,
    )


@logger_setter()
class Qwen4ModelAdapter(Qwen3_5ModelAdapter):

    def get_model_pedigree(self) -> str:
        return "qwen4_exp"

    # ------------------------------------------------------------------ init
    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        origin_layers = self.config.text_config.num_hidden_layers
        get_logger().info(
            "Qwen4 init: %d text layers, %d vision layers, %d experts",
            origin_layers, self.config.vision_config.depth, self.config.text_config.num_experts,
        )
        self.config.text_config.num_hidden_layers = 1
        self.config.use_cache = False
        self.model_path = get_valid_read_path(str(self.model_path), is_dir=True, check_user_stat=True)

        model = self._create_model_instance(Qwen4ExpForConditionalGeneration)

        self.config.text_config.num_hidden_layers = origin_layers
        self.config.text_config._attn_implementation = "eager"
        if hasattr(model.config.text_config, "num_attention_heads"):
            model.config.num_attention_heads = model.config.text_config.num_attention_heads
        if hasattr(model.config.text_config, "num_key_value_heads"):
            model.config.num_key_value_heads = model.config.text_config.num_key_value_heads
        get_logger().info("Qwen4 model initialised (1 layer loaded, rest on demand)")
        return model

    # --------------------------------------------------------------- dataset
    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, trust_remote_code=self.trust_remote_code, local_files_only=True
            )
        tok = self._tokenizer
        max_len = 512
        out = []
        for item in dataset:
            if hasattr(item, "text"):
                text = item.text
            elif isinstance(item, str):
                text = item
            elif isinstance(item, dict):
                text = item.get("text") or item.get("inputs_pretokenized") or ""
            else:
                text = str(item)
            enc = tok(text, return_tensors="pt", truncation=True, max_length=max_len,
                      add_special_tokens=False)
            out.append({
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
            })
        get_logger().info("Qwen4 calibration: tokenised %d text samples (max_len=%d)", len(out), max_len)
        return out

    def handle_dataset_by_batch(self, dataset, batch_size, device: DeviceType = DeviceType.NPU):
        # batch calibration not used for this model (experts are calibrated per-layer)
        return self.handle_dataset(dataset, device)

    # --------------------------------------------------------------- layer load
    def _load_decoder_if_not_exist(self, model: nn.Module, name: str, idx: int) -> nn.Module:
        """Layer-wise load with two Qwen4-specific adaptations:

        1. nn.Embedding.reset_parameters is patched out. The PLE (Engram) ngram table is a
           single 40 GB embedding whose checkpoint is stored as 128 `shard_N` tensors; without
           the patch, random init of 2e10 elements takes ~10 minutes per layer load.
        2. load_state_dict(strict=False) — the sharded ngram weight has no matching single
           parameter, so it is legitimately absent.
        3. The PLE sub-module is then replaced by a zero stub: PLE stays BF16 in the exported
           checkpoint (copied verbatim from the source), and W8A8 here is per-channel weight +
           per-token *dynamic* activation quant, so PLE participation is not needed to derive
           any scale.
        """
        with patch.object(nn.Linear, "reset_parameters", lambda _self: None), \
                patch.object(nn.Embedding, "reset_parameters", lambda _self: None), \
                default_dtype(torch.bfloat16):
            try:
                decoder = model.get_submodule(name)
                try:
                    _ = decoder.attn_hyper_connection.hc_norm.weight.device
                    if (hasattr(decoder, "mlp") and hasattr(decoder.mlp, "experts")
                            and not isinstance(decoder.mlp, Qwen4MoeBlockWithMLP)):
                        decoder.mlp = convert_experts_to_mlp(decoder.mlp, self.config.text_config)
                    self._stub_ple(decoder)
                    return decoder
                except (RuntimeError, AttributeError):
                    pass
            except AttributeError:
                pass

            get_logger().info("Loading Qwen4 decoder layer %d ...", idx)
            module_list = model.model.language_model.layers
            template_module = module_list[0]
            decoder = template_module.__class__(config=self.config.text_config, layer_idx=idx)
            state_dict = self._get_state_dict(decoder, prefix=name)
            missing, unexpected = decoder.load_state_dict(state_dict, strict=False)
            keep = [m for m in missing if "ngram_embedding" not in m]
            if keep or unexpected:
                get_logger().warning("layer %d load: missing=%s unexpected=%s", idx, keep[:4], list(unexpected)[:4])
            decoder.eval()
            if (hasattr(decoder, "mlp") and hasattr(decoder.mlp, "experts")
                    and not isinstance(decoder.mlp, Qwen4MoeBlockWithMLP)):
                decoder.mlp = convert_experts_to_mlp(decoder.mlp, self.config.text_config)
            self._stub_ple(decoder)
            if len(module_list) <= idx:
                module_list.append(decoder)
            else:
                module_list[idx] = decoder
            get_logger().info("Qwen4 decoder layer %d loaded", idx)
        return decoder

    @staticmethod
    def _stub_ple(decoder: nn.Module) -> None:
        if getattr(decoder, "ple", None) is not None:
            decoder.ple = _ZeroPLE()

    # --------------------------------------------------------------- pipeline
    def generate_decoder_layer(self, model: nn.Module) -> Generator[Tuple[str, nn.Module], None, None]:
        """Yield the 40 text decoder layers only (mtp.* stays BF16, copied in post-processing)."""
        num_layers = self.config.text_config.num_hidden_layers
        for layer_idx in range(num_layers):
            name = f"model.language_model.layers.{layer_idx}"
            layer = self._load_decoder_if_not_exist(model, name, layer_idx)
            yield name, layer

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        for name, layer in self.generate_decoder_layer(model):
            yield ProcessRequest(name=name, module=layer, args=(), kwargs={})

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        from msmodelslim.model.common.layer_wise_forward import generated_decoder_layer_visit_func  # noqa: F401
        sample = inputs[0] if isinstance(inputs, list) else inputs
        input_ids = sample["input_ids"]
        attention_mask = sample.get("attention_mask")
        cfg = model.config.text_config
        lm = model.model.language_model

        emb = lm.embed_tokens(input_ids)
        cache_position = torch.arange(0, emb.shape[1], device=emb.device)
        position_ids = cache_position.view(1, 1, -1).expand(4, emb.shape[0], -1)
        text_position_ids = position_ids[0]
        position_ids = position_ids[1:]

        mask_kwargs = dict(
            config=cfg,
            inputs_embeds=emb,
            attention_mask=attention_mask,
            past_key_values=None,
            position_ids=text_position_ids,
            allow_is_causal_skip=False,
        )
        masks = {
            "indexed_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        conv_mask = masks.get("linear_attention")

        ple_input_ids = input_ids
        if getattr(cfg, "ple_layer_ids", None) and conv_mask is not None:
            eos = cfg.eos_token_id
            eos = eos[0] if isinstance(eos, list) else eos
            ple_input_ids = torch.where(conv_mask.bool(), input_ids, eos)

        position_embeddings = lm.rotary_emb(emb, position_ids)
        hidden_states = emb.repeat(1, 1, cfg.hc_count)

        for name, layer in self.generate_decoder_layer(model):
            hidden_states = yield ProcessRequest(
                name=name,
                module=layer,
                args=(hidden_states,),
                kwargs=dict(
                    position_embeddings=position_embeddings,
                    attention_mask=masks["indexed_attention"],
                    conv_mask=conv_mask,
                    past_key_values=None,
                    ple_input_ids=ple_input_ids,
                ),
            )
        hidden_states = lm.hyper_connection_mixer(hidden_states)
        get_logger().info("Qwen4 calibration forward done, last hidden %s", tuple(hidden_states.shape))

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        model.config.use_cache = need_kv_cache

    def get_adapter_config_for_subgraph(self) -> List[Any]:
        # no norm-linear fusion subgraph replacement needed: norm would be folded into
        # self_attn q/k/v, but this model's norms are HC-gated residuals (not plain norm-linear)
        return []
