"""CUDA graph for single-token Qwen3 decoding with unpadded KV lengths.

For the curve diagnostic only. The prompt prefill and all training forwards
use normal SDPA. Incremental inference uses PyTorch's variable-length flash
attention, so small rounding differences from dynamic SDPA are possible.
"""

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .train import LIMIT, TEMP


def one_token(layer, query, key, value, attention_mask, **kw):
    cache = attention_mask
    k, v = cache.kv[layer.layer_idx]
    k.index_copy_(0, cache.indices, key[:, :, 0])
    v.index_copy_(0, cache.indices, value[:, :, 0])
    out = torch.ops.aten._flash_attention_forward(
        query[:, :, 0].contiguous(),
        k,
        v,
        cache.rows,
        cache.starts,
        1,
        cache.capacity,
        0.0,
        False,
        False,
        scale=kw["scaling"],
        seqused_k=cache.lengths,
    )[0]
    return out.unsqueeze(1), None


ALL_ATTENTION_FUNCTIONS.register("curve_flash", one_token)


class Decoder:
    """Keep a reusable decode graph for one model, batch size and maximum length."""

    def __init__(self, model):
        self.net = model
        self.model = (
            model.get_base_model()
            if hasattr(model, "peft_config") and hasattr(model, "get_base_model")
            else model
        )
        self.graph = None

    def prepare(self, b, cap):
        cfg = self.model.config
        assert cfg.model_type == "qwen3" and not cfg.use_sliding_window
        self.graph = None
        self.kv = None
        self.capacity = cap
        self.b = b
        self.rows = torch.arange(b + 1, device="cuda", dtype=torch.int32)
        self.starts = self.rows * cap
        self.kv = [
            tuple(
                torch.zeros(
                    (b * cap, cfg.num_key_value_heads, cfg.head_dim),
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                for _ in range(2)
            )
            for _ in range(cfg.num_hidden_layers)
        ]
        self.positions = torch.zeros((b, 1), device="cuda", dtype=torch.long)
        self.ids = torch.zeros_like(self.positions)
        self.cp = torch.zeros(1, device="cuda", dtype=torch.long)

    def forward(self):
        self.indices = self.starts[:-1].long() + self.positions[:, 0]
        self.lengths = self.positions[:, 0].int() + 1
        return (
            self.model(
                input_ids=self.ids,
                position_ids=self.positions,
                attention_mask={"full_attention": self},
                cache_position=self.cp,
                use_cache=False,
                logits_to_keep=1,
            )
            .logits[:, 0]
            .float()
        )

    def capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.scores = self.forward()

    @torch.inference_mode()
    def generate(self, t, prompts, greedy=True, limit=LIMIT):
        self.net.eval()
        b = len(prompts)
        width = max(map(len, prompts))
        cap = max(1536 if not greedy else 0, ((width + limit + 127) // 128) * 128)
        if getattr(self, "b", 0) != b or self.capacity < cap:
            self.prepare(b, cap)
        lengths = torch.tensor(list(map(len, prompts)), device="cuda")
        ids = torch.tensor(
            [[t.pad_token_id] * (width - len(p)) + p for p in prompts], device="cuda"
        )
        mask = torch.arange(width, device="cuda")[None, :] >= (width - lengths[:, None])
        pos = (mask.long().cumsum(-1) - 1).masked_fill(~mask, 1)
        prefill = self.model(
            input_ids=ids,
            attention_mask=mask.long(),
            position_ids=pos,
            use_cache=True,
            logits_to_keep=1,
        )
        indices = (self.starts[:-1, None].long() + pos)[mask]
        for src, dest in zip(prefill.past_key_values.layers, self.kv, strict=True):
            for val, target in zip((src.keys, src.values), dest, strict=True):
                target.index_copy_(0, indices, val.transpose(1, 2)[mask])
        scores = prefill.logits[:, 0].float()
        del prefill
        cfg = self.model.config
        previous = cfg._attn_implementation
        stops = self.model.generation_config.eos_token_id
        stops = stops if isinstance(stops, list) else [stops]
        stopped = torch.zeros((b,), device="cuda", dtype=torch.bool)
        draws = []
        try:
            cfg._attn_implementation = "curve_flash"
            self.positions.copy_(lengths[:, None])
            for j in range(limit):
                if greedy:
                    token = scores.argmax(-1)
                else:
                    token = torch.multinomial(
                        torch.softmax(scores / TEMP, dim=-1), 1
                    ).squeeze(-1)
                draws.append(token)
                for s in stops:
                    stopped.logical_or_(token == s)
                if (not greedy or j % 16 == 15) and stopped.all().item():
                    break
                if j + 1 == limit:
                    break
                self.ids.copy_(token[:, None])
                if self.graph is None:
                    self.capture()
                self.graph.replay()
                scores = self.scores
                self.positions.add_(1)
        finally:
            cfg._attn_implementation = previous
        return [
            seq[: next((i + 1 for i, v in enumerate(seq) if v in stops), len(seq))]
            for seq in torch.stack(draws, 1).tolist()
        ]
