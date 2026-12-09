# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""FP32 Falcon-Perception decode with a single CINN program per step.

Prefill remains eager. The full allocated KV length is used during decoding;
future entries are zero initialized and excluded by the exact attention mask.
This module does not alter precision, generation length, image size or weights.
"""
import paddle


class CompiledFFN(paddle.nn.Layer):
    def __init__(self, f):
        super().__init__()
        self.w13 = f.w13
        self.w2 = f.w2

    def forward(self, x):
        x = paddle.nn.functional.rms_norm(x, [x.shape[-1]], eps=1.1920928955078125e-7)
        z = self.w13(x)
        return self.w2(paddle.nn.functional.relu(z[..., 0::2]).square() * z[..., 1::2])


class FixedMask:
    def __init__(self, allowed):
        self.allowed = allowed

    def materialize(self, *args):
        return self.allowed


def norm(x):
    return paddle.nn.functional.rms_norm(x, [x.shape[-1]], eps=1.1920928955078125e-7)


def rotate(x, cos, sin):
    a = x[..., 0::2]
    b = x[..., 1::2]
    return paddle.stack([a * cos - b * sin, a * sin + b * cos], axis=-1).flatten(-2)


class PureBlock(paddle.nn.Layer):
    def __init__(self, block):
        super().__init__()
        self.attention = block.attention
        self.ffn = CompiledFFN(block.feed_forward)

    def forward(self, x, cos, sin, cache, position, allowed):
        a = self.attention
        b = x.shape[0]
        s = x.shape[1]
        qkv = a.wqkv(norm(x))
        q, k, v = paddle.split(qkv, [a.q_dim, a.kv_dim, a.kv_dim], axis=-1)
        q = norm(q.reshape([b, s, a.n_rep * a.n_kv_heads, a.head_dim]))
        k = norm(k.reshape([b, s, a.n_kv_heads, a.head_dim]))
        v = v.reshape([b, s, a.n_kv_heads, a.head_dim])
        k = (
            k.unsqueeze(3)
            .expand([b, s, a.n_kv_heads, a.n_rep, a.head_dim])
            .reshape([b, s, a.n_kv_heads * a.n_rep, a.head_dim])
        )
        v = (
            v.unsqueeze(3)
            .expand([b, s, a.n_kv_heads, a.n_rep, a.head_dim])
            .reshape([b, s, a.n_kv_heads * a.n_rep, a.head_dim])
        )
        qt, qs = paddle.chunk(q, 2, axis=-1)
        kt, ks = paddle.chunk(k, 2, axis=-1)
        q = paddle.concat([rotate(qt, cos, sin), qs], axis=-1).transpose([0, 2, 1, 3])
        k = paddle.concat([rotate(kt, cos, sin), ks], axis=-1).transpose([0, 2, 1, 3])
        v = v.transpose([0, 2, 1, 3])
        key = paddle.scatter(
            cache[0].transpose([2, 0, 1, 3]), position, k.transpose([2, 0, 1, 3]), overwrite=True
        ).transpose([1, 2, 0, 3])
        value = paddle.scatter(
            cache[1].transpose([2, 0, 1, 3]), position, v.transpose([2, 0, 1, 3]), overwrite=True
        ).transpose([1, 2, 0, 3])
        scores = paddle.matmul(q, key.transpose([0, 1, 3, 2])) * (a.head_dim**-0.5)
        scores = paddle.where(allowed, scores, paddle.full_like(scores, float("-inf")))
        lse = paddle.logsumexp(scores, axis=-1)
        finite = paddle.isfinite(lse).unsqueeze(-1)
        probs = paddle.where(
            finite,
            paddle.exp(scores - paddle.where(finite, lse.unsqueeze(-1), paddle.zeros_like(lse.unsqueeze(-1)))),
            paddle.zeros_like(scores),
        )
        attn = paddle.matmul(probs, value)
        attn = attn * paddle.nn.functional.sigmoid(lse - a.sinks.reshape([1, -1, 1])).unsqueeze(-1)
        attn = attn.transpose([0, 2, 1, 3]).reshape([b, s, a.q_dim])
        h = x + a.wo(attn)
        return h + self.ffn(h), paddle.stack([key, value], axis=0)


class PureDecode(paddle.nn.Layer):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = paddle.nn.LayerList([PureBlock(b) for b in blocks])

    def forward(self, x, cos, sin, cache, position, allowed):
        updated = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, cos, sin, cache[i], position, allowed)
            updated.append(kv)
        return x, paddle.stack(updated, axis=0)


class CinnBackbone(paddle.nn.Layer):
    def __init__(self, blocks, backend):
        super().__init__()
        self.blocks = paddle.nn.LayerList(blocks)
        self.decode = PureDecode(blocks).eval()
        if backend == "CINN":
            self.decode = paddle.jit.to_static(self.decode, backend="CINN", full_graph=True)

    def forward(self, x, freqs_cis, freqs_cis_2d=None, pos_hw=None, attention_masks=None, kv_cache=None):
        start = kv_cache.pos
        length = kv_cache.kv_shape[-2]
        allowed = attention_masks.materialize(x.shape[1], start + x.shape[1])
        if x.shape[1] != 1:
            kv_cache.kv_cache = paddle.zeros(kv_cache.kv_shape, dtype=x.dtype)
            for block in self.blocks:
                x = block(
                    x,
                    freqs_cis=freqs_cis,
                    freqs_cis_2d=freqs_cis_2d,
                    pos_hw=pos_hw,
                    attention_masks=FixedMask(allowed),
                    kv_cache=kv_cache,
                )
            return x
        allowed = paddle.concat([allowed, paddle.zeros([x.shape[0], 1, 1, length - start - 1], dtype="bool")], axis=-1)
        position = paddle.to_tensor([start], dtype="int64")
        x, newcache = self.decode(
            x, freqs_cis.real().unsqueeze(2), freqs_cis.imag().unsqueeze(2), kv_cache.kv_cache, position, allowed
        )
        kv_cache.kv_cache = newcache
        kv_cache.pos = start + 1
        return x


class WindowChunk(paddle.nn.Layer):
    def forward(self, q, key, value, indices, valid):
        b, heads, n, _, dim = q.shape
        neighbors = indices.shape[-1]
        k = (
            paddle.index_select(key, indices.flatten(), axis=1)
            .reshape([b, n, neighbors, heads, dim])
            .transpose([0, 3, 1, 2, 4])
        )
        v = (
            paddle.index_select(value, indices.flatten(), axis=1)
            .reshape([b, n, neighbors, heads, value.shape[-1]])
            .transpose([0, 3, 1, 2, 4])
        )
        scores = (q * k).sum(axis=-1) * (dim**-0.5)
        scores = paddle.where(valid[None, None], scores, paddle.full_like(scores, float("-inf")))
        probs = paddle.nn.functional.softmax(scores, axis=-1)
        return paddle.matmul(probs.unsqueeze(-2), v).squeeze(-2)


class CinnWindow:
    def __init__(self, backend):
        self.chunk = WindowChunk().eval()
        if backend == "CINN":
            self.chunk = paddle.jit.to_static(self.chunk, backend="CINN", full_graph=True)
        self.indices = {}
        self.grid = None

    def __call__(self, query, key, value, mask):
        b, heads, length, dim = query.shape
        grid = (
            mask.height,
            mask.width,
            mask.low_height,
            mask.low_width,
            mask.ratio,
            mask.chunk_size,
            str(query.place),
        )
        if grid != self.grid:
            self.indices.clear()
            self.grid = grid
        key = key.transpose([0, 2, 1, 3])
        value = value.transpose([0, 2, 1, 3])
        parts = []
        for begin in range(0, length, mask.chunk_size):
            end = min(length, begin + mask.chunk_size)
            indexkey = (mask.height, mask.width, mask.low_height, mask.low_width, mask.ratio, begin, end)
            if indexkey not in self.indices:
                self.indices[indexkey] = mask.indices(begin, end)
            indices, valid = self.indices[indexkey]
            q = query[:, :, begin:end].unsqueeze(-2)
            parts.append(self.chunk(q, key, value, indices, valid))
        return paddle.concat(parts, axis=2)


class FastCrossAttention(paddle.nn.Layer):
    def __init__(self, original, backend):
        super().__init__()
        self.norm_q = original.norm_q
        self.norm_k = original.norm_k
        self.attention = original.attention
        self.num_head = original.num_head
        self.window = CinnWindow(backend)

    def forward(self, query, key, value, mask=None):
        q = self.norm_q(query)
        k = self.norm_k(key)
        q, k, _ = self.attention(q, k, value)
        b, n, _ = q.shape
        m = k.shape[1]
        q = q.reshape([b, n, self.num_head, -1]).transpose([0, 2, 1, 3])
        k = k.reshape([b, m, self.num_head, -1]).transpose([0, 2, 1, 3])
        v = value.reshape([b, m, self.num_head, -1]).transpose([0, 2, 1, 3])
        y = self.window(q, k, v, mask)
        return y.transpose([0, 2, 1, 3]).reshape([b, n, -1])


class OptimizationHandle:
    def __init__(self, model, original_layers, runner):
        self.model = model
        self.original_layers = original_layers
        self.runner = runner
        self.original_cross_attention = None

    def restore(self):
        self.model.layers = self.original_layers
        if self.original_cross_attention is not None:
            self.model.itok_upsampler.cross_decode.cross_attn = self.original_cross_attention


def enable_cinn_inference(model, *, backend="CINN", optimize_window=False):
    """Install the validated FP32 path in an already loaded native Paddle model.

    backend=None selects the same tensor implementation in eager mode, enabling
    a fair compiler comparison. Call the returned handle.restore() to revert.
    Reinstalling without restoring is an error. Run under paddle.no_grad().
    """
    if backend not in ("CINN", None):
        raise ValueError("backend must be CINN or None")
    if model.dtype != paddle.float32:
        raise ValueError("This path is validated for float32 only")
    if list(model.layers.keys()) == ["cinn_backbone"]:
        raise ValueError("Optimization already installed")
    original = model.layers
    runner = CinnBackbone(list(original.values()), backend).eval()
    handle = OptimizationHandle(model, original, runner)
    model.layers = paddle.nn.LayerDict({"cinn_backbone": runner})
    if optimize_window:
        original_cross = model.itok_upsampler.cross_decode.cross_attn
        handle.original_cross_attention = original_cross
        model.itok_upsampler.cross_decode.cross_attn = FastCrossAttention(original_cross, backend).eval()
    return handle
