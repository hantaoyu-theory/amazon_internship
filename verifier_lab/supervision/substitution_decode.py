"""Qwen3 single-token CUDA graph. The same unmerged LoRA tensors are used for training and decoding."""

import time

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from . import train


class Decoder:
    def __init__(self, net, tok, batch=96, capacity=1536):
        self.net, self.tok = net, tok
        self.base = net.get_base_model()
        self.b, self.c = batch, capacity
        config = self.base.config
        assert (
            config.num_key_value_heads,
            config.head_dim,
            config.num_attention_heads,
        ) == (8, 128, 16)
        assert config._attn_implementation == "sdpa" and config.attention_dropout == 0
        self.kv = torch.empty(
            config.num_hidden_layers,
            2,
            batch,
            capacity,
            8,
            128,
            device="cuda",
            dtype=torch.bfloat16,
        )
        self.starts = torch.arange(batch + 1, device="cuda", dtype=torch.int32)
        self.key_starts = self.starts * capacity
        self.ix = self.starts[:-1].long()
        self.position = torch.zeros(batch, 1, device="cuda", dtype=torch.long)
        self.token = torch.zeros_like(self.position)
        self.done = torch.zeros(batch, device="cuda", dtype=torch.bool)
        self.graph = None
        self.stops = net.generation_config.eos_token_id
        assert set(self.stops) == {tok.eos_token_id, tok.pad_token_id}

    def update(self, key, value, layer, kwargs):
        k, v = self.kv[layer].unbind()
        k[self.ix, self.position[:, 0]] = key[:, :, 0]
        v[self.ix, self.position[:, 0]] = value[:, :, 0]
        return k, v

    def attention(self, module, q, k, v, mask, *, scaling, **kw):
        # Each row occupies a fixed-length slot. Only the live prefix is visible.
        att = torch.ops.aten._flash_attention_forward(
            q[:, :, 0],
            k.view(-1, 8, 128),
            v.view(-1, 8, 128),
            self.starts,
            self.key_starts,
            1,
            self.c,
            0.0,
            False,
            False,
            scale=scaling,
            seqused_k=self.lengths,
        )[0]
        return att.unsqueeze(1), None

    def step(self):
        self.lengths = torch.where(self.done, 1, self.position[:, 0] + 1).int()
        return self.base(
            input_ids=self.token,
            attention_mask={"full_attention": None},
            past_key_values=self,
            position_ids=self.position,
            cache_position=self.position[0],
            use_cache=True,
            logits_to_keep=1,
        ).logits[:, 0]

    def capture(self):
        self.net.eval()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        old = self.base.config._attn_implementation
        ALL_ATTENTION_FUNCTIONS["verifier_decode"] = self.attention
        self.base.config._attn_implementation_internal = "verifier_decode"
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.step()
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = self.step()
        finally:
            self.base.config._attn_implementation_internal = old
            del ALL_ATTENTION_FUNCTIONS["verifier_decode"]
        assert self.base.config._attn_implementation == "sdpa"

    def prefill(self, prompts, repeats):
        assert len(prompts) * repeats <= self.b
        assert max(map(len, prompts)) + train.LIMIT <= self.c
        self.net.eval()
        if self.graph is None:
            self.capture()
        # Right padding after the prompt cannot influence real tokens in a causal prefill.
        n = max(map(len, prompts))
        x = torch.tensor(
            [p + [self.tok.pad_token_id] * (n - len(p)) for p in prompts], device="cuda"
        )
        lengths = torch.tensor(list(map(len, prompts)), device="cuda")
        out = self.base.model(input_ids=x, use_cache=True)
        logits = self.base.lm_head(
            out.last_hidden_state[self.ix[: len(prompts)], lengths - 1]
        )
        index = (self.ix // repeats).clamp_max(len(prompts) - 1)
        for l, layer in enumerate(out.past_key_values.layers):
            for j, kv in enumerate([layer.keys, layer.values]):
                self.kv[l, j, :, :n].copy_(kv.transpose(1, 2).index_select(0, index))
        self.position[:, 0].copy_(lengths[index])
        self.done.copy_(self.ix >= len(prompts) * repeats)
        return logits[index]

    @torch.no_grad()
    def generate(self, prompts, repeats=1, greedy=False, limit=train.LIMIT):
        count = len(prompts) * repeats
        z = self.prefill(prompts, repeats)
        result = torch.empty(limit, self.b, device="cuda", dtype=torch.long)
        for step in range(limit):
            if step:
                self.graph.replay()
                z = self.output
                self.position.add_(1)
            if greedy:
                token = z.argmax(-1)
            else:
                # Gumbel-max samples the entire vocabulary, without a top-k or top-p filter.
                noise = torch.empty_like(z, dtype=torch.float32).exponential_().log_()
                token = (z.float().div_(train.TEMP).sub_(noise)).argmax(-1)
            result[step].copy_(token)
            self.token[:, 0].copy_(token)
            self.done.logical_or_((token == self.stops[0]) | (token == self.stops[1]))
            if step % 8 == 7 and self.done.all().item():
                break
        rows = result[: step + 1, :count].T.tolist()
        return [
            y[: next((i + 1 for i, k in enumerate(y) if k in self.stops), len(y))]
            for y in rows
        ]


@torch.no_grad()
def test(path, inputs):
    from . import verdict_curve as pilot

    m, t = pilot.checked_model(path)
    d = Decoder(m, t)
    p = [train.tokens(t, x) for x in inputs]
    z = d.prefill(p, 4)
    for i in range(5):
        j = i % len(p)
        tok = z.argmax(-1)
        d.token[:, 0].copy_(tok)
        d.graph.replay()
        d.position.add_(1)
        z = d.output
        p = [x + [y] for x, y in zip(p, tok[::4].tolist())]
        ref = train.logits(m, p[j], [0])[-1]
        cos = torch.nn.functional.cosine_similarity(z[j * 4].float(), ref, dim=0)
        print(
            i,
            len(p[j]),
            cos.item(),
            float((ref - z[j * 4]).abs().max()),
            ref.argmax().item(),
            z[j * 4].argmax().item(),
        )
        assert cos > 0.999 and ref.argmax() == z[j * 4].argmax()
    for greedy in (True, False):
        tic = time.time()
        ys = d.generate(p, 4, greedy=greedy, limit=256)
        print(
            len(ys),
            time.time() - tic,
            max(map(len, ys)),
            sum(map(len, ys)),
            t.decode(ys[0])[:140],
            flush=True,
        )
