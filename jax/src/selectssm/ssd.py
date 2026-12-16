"""Mamba-2: the state-space duality (SSD) scan and the Mamba-2 layer.

Mamba-2 (Dao & Gu 2024, arXiv:2405.21060) restricts Mamba's transition to one scalar decay
per head, shared by all of the head's channels and state dimensions.  The scan then
splits into chunks: inside a chunk it is a decay-masked attention-like product
(C B^T * decay) X, computed with matrix multiplications; between chunks only a short
recurrence over chunk-end states remains.  On GPU this is several times faster than
Mamba-1's selective scan, whose transition differs per channel and state dimension.

`ssd_chunked_scan` is the scan; `Mamba2` is the layer, with the parameter layout of the
reference PyTorch implementation (mamba_ssm.modules.mamba2.Mamba2, ngroups=1), plus
the options selectssm's other layers have: exact end padding (`mask`), the anti-causal
direction (`reverse`), streaming state and the complex-SSM "RoPE trick".
"""
import math
from typing import Optional, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp

from .selectssm import inverse_softplus, _apply_rotary


def ssd_chunked_scan(x, dt, A, B, C, chunk_size: int = 128, initial_state=None,
                     return_state: bool = False):
    """The SSD scan: per head, with state h_t of shape (N, P),

        h_t = exp(A dt_t) h_{t-1} + dt_t B_t x_t^T,    y_t = C_t^T h_t.

    x: (Bt, L, H, P) inputs, in the compute dtype (float32 or bfloat16).
    dt: (Bt, L, H) step sizes, >= 0.  A: (H,) decay rates, < 0.  dt and A are used in float32.
    B, C: (Bt, L, N), shared by all heads (Mamba-2's ngroups=1), in the compute dtype.
    chunk_size: the block length of the matrix form.  A speed setting: the result is the
        same for every value up to rounding.  L is padded to a multiple of it with dt=0
        steps, which leave the state unchanged.
    initial_state: optional (Bt, H, N, P) state to start from (streaming); zero by default.
    return_state: also return the (Bt, H, N, P) float32 state after the last position.

    Decays are accumulated in float32; the products with x, B and C run in x's dtype.
    """
    b, l, h, p = x.shape
    n = B.shape[-1]
    dtype = x.dtype
    c = chunk_size
    pad = (-l) % c
    k = (l + pad) // c

    def P(v):
        return jnp.pad(v, ((0, 0), (0, pad)) + ((0, 0),) * (v.ndim - 2))

    dt = P(dt.astype(jnp.float32))
    X = (P(x) * dt[..., None].astype(dtype)).reshape(b, k, c, h, p).transpose(0, 1, 3, 2, 4)  # b k h c p
    B, C = (P(v).reshape(b, k, c, n) for v in (B, C))
    s = jnp.cumsum((dt * A.astype(jnp.float32)).reshape(b, k, c, h).transpose(0, 1, 3, 2), -1)  # b k h c

    # Within a chunk: y_i = sum_{j<=i} (C_i . B_j) exp(s_i - s_j) X_j.
    causal = jnp.tril(jnp.ones((c, c), bool))
    decay = jnp.where(causal, jnp.exp(jnp.minimum(s[..., :, None] - s[..., None, :], 0.0)), 0.0)
    M = jnp.einsum('bkin,bkjn->bkij', C, B)[:, :, None] * decay.astype(dtype)    # b k h c c
    y = M @ X

    # Each chunk's own contribution to the state at its end.
    tail = jnp.exp(s[..., -1:] - s).astype(dtype)                                 # b k h c
    S = jnp.einsum('bkcn,bkhcp->bkhnp', B, X * tail[..., None]).astype(jnp.float32)

    # States at the start of chunks 0..k (row k: the final state), as a k+1 x k matrix of
    # decays between chunk ends: a few small matmuls instead of a sequential loop.
    t = jnp.cumsum(s[..., -1], 1).swapaxes(1, 2)                                  # b h k: decay to each chunk end
    t0 = jnp.pad(t, ((0, 0), (0, 0), (1, 0)))                                     # b h k+1: to each chunk start
    between = jnp.tril(jnp.ones((k + 1, k), bool), -1)
    Dm = jnp.where(between, jnp.exp(jnp.minimum(t0[..., :, None] - t[..., None, :], 0.0)), 0.0)
    H = jnp.einsum('bhij,bjhnp->bihnp', Dm, S)                                    # b k+1 h n p
    if initial_state is not None:
        H = H + jnp.exp(t0).swapaxes(1, 2)[..., None, None] * initial_state.astype(jnp.float32)[:, None]

    y = y + jnp.einsum('bkcn,bkhnp->bkhcp', C, H[:, :k].astype(dtype)) * jnp.exp(s).astype(dtype)[..., None]
    y = y.transpose(0, 1, 3, 2, 4).reshape(b, k * c, h, p)[:, :l]
    if return_state:
        return y, H[:, k]
    return y


def mamba2_initial_state(batch_size: int, d_inner: int, d_state: int = 128, headdim: int = 64,
                         d_conv: int = 4, use_complex_ssm: bool = False, dtype=jnp.float32):
    """Zero streaming state for a causal `Mamba2` layer, as a dict pytree:
      'conv':  (B, d_conv-1, d_inner + 2*d_state)  the last inputs to the causal conv
      'ssm':   (B, H, d_state, headdim)            the SSM state, H = d_inner / headdim (float32)
      'angle': (B, d_state/2) or None              the cumulative rotation (complex SSM only)
    """
    return {
        'conv': jnp.zeros((batch_size, d_conv - 1, d_inner + 2 * d_state), dtype),
        'ssm': jnp.zeros((batch_size, d_inner // headdim, d_state, headdim), jnp.float32),
        'angle': jnp.zeros((batch_size, d_state // 2), jnp.float32) if use_complex_ssm else None,
    }


class Mamba2(nn.Module):
    """The Mamba-2 mixer: in_proj -> (z, x, B, C, dt); causal depthwise conv + silu on (x, B, C);
    SSD scan with a D skip; gated RMSNorm, rmsnorm(y * silu(z)); out_proj.

    Like the reference layer it has no norm or residual of its own: wrap it as
    x + Mamba2(...)(RMSNorm(x)).  Parameters mirror the reference's names and shapes
    (in_proj and out_proj kernels are transposed, as flax stores them), so its weights
    load directly; see tests/test_mamba2.py.

    reverse: run anti-causally (the scan from the end of the sequence).  A bidirectional
        stack alternates directions between layers.
    mask: optional (B, L), true at real positions.  Padding after the real positions is
        exact (dt and the conv input are zeroed there), in either direction.  Outputs at
        padded positions are zero.
    state: streaming state (`mamba2_initial_state`), causal direction only.  The call then
        continues where an earlier one stopped and returns (y, new_state).  With a mask,
        it must be a prefix mask; the state is taken after each sequence's last real position.
    use_complex_ssm: the RoPE trick (Mamba-3, arXiv:2603.15569, Prop. 3): in_proj also
        produces d_state/2 rotation angles per step, and B and C are rotated by their
        cumulative sum.  The decay is a scalar per head, so it commutes with the rotation
        and the result is exact.  Requires an even d_state.
    dtype: compute dtype (e.g. jnp.bfloat16); parameters stay float32, as do dt, the
        decays, the scan state and the norm statistics.
    chunk_size: the SSD block length, a speed setting (128 is fastest on an A6000).
    """
    d_model: int
    d_state: int = 128
    d_conv: int = 4
    expand: float = 2
    headdim: int = 64
    d_inner: Optional[int] = None     # default: expand * d_model
    chunk_size: int = 128
    A_init_range: Tuple[float, float] = (1.0, 16.0)
    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init_floor: float = 1e-4
    norm_eps: float = 1e-5
    reverse: bool = False
    use_complex_ssm: bool = False
    dtype: Optional[jnp.dtype] = None
    out_proj_init_scale: float = 1.0  # multiplies out_proj's init (e.g. DeepNorm's beta); 1 = reference

    @nn.compact
    def __call__(self, u, mask=None, state=None):
        b, l, _ = u.shape
        di = self.d_inner or int(self.expand * self.d_model)
        n, p = self.d_state, self.headdim
        if di % p:
            raise ValueError(f"d_inner={di} must be a multiple of headdim={p}")
        h = di // p
        if self.use_complex_ssm and n % 2:
            raise ValueError(f"use_complex_ssm requires an even d_state; got {n}")
        if mask is not None and mask.shape != (b, l):
            raise ValueError(f"mask must have shape (B, L)={(b, l)}; got {mask.shape}")
        if state is not None and self.reverse:
            raise ValueError("streaming state is only supported for the causal direction (reverse=False)")
        dtype = self.dtype or u.dtype
        cast = lambda v: v.astype(dtype)
        conv_dim = di + 2 * n
        n_angle = n // 2 if self.use_complex_ssm else 0

        mask_out = mask
        if self.reverse:
            u = jnp.flip(u, 1)
            if mask is not None:
                mask = jnp.flip(mask, 1)

        # Reference init: in/out projections as torch.nn.Linear; dt log-uniform in
        # [dt_min, dt_max] through dt_bias; A uniform in A_init_range; D = 1.
        def torch_linear(fan_in):
            bound = 1 / math.sqrt(fan_in)
            return lambda rng, shape, dt=jnp.float32: jax.random.uniform(rng, shape, dt, -bound, bound)

        def dt_bias_init(rng, shape, dt=jnp.float32):
            v = jnp.exp(jax.random.uniform(rng, shape, dt) * (math.log(self.dt_max) - math.log(self.dt_min))
                        + math.log(self.dt_min))
            return inverse_softplus(jnp.maximum(v, self.dt_init_floor))

        d_model = u.shape[-1]
        W_in = self.param('in_proj', torch_linear(d_model), (d_model, 2 * di + 2 * n + h + n_angle))
        zxbcdt = cast(u) @ cast(W_in)
        z, xBC, dt, theta = jnp.split(zxbcdt, [di, di + conv_dim, di + conv_dim + h], -1)

        if mask is not None:
            m = mask[..., None]
            xBC = jnp.where(m, xBC, 0)   # padded steps feed zeros to the conv, as at a sequence edge

        # Causal depthwise conv, as d_conv shifted products (faster than a grouped conv on GPU).
        k1 = self.d_conv - 1
        w = self.param('conv1d_kernel', torch_linear(self.d_conv), (self.d_conv, conv_dim))
        conv_bias = self.param('conv1d_bias', torch_linear(self.d_conv), (conv_dim,))
        left = jnp.zeros((b, k1, conv_dim), dtype) if state is None else cast(state['conv'])
        xc = jnp.concatenate([left, xBC], 1)                                       # b k1+l conv_dim
        o = sum(cast(w[i]) * xc[:, i:i + l] for i in range(self.d_conv))
        xBC = jax.nn.silu(o + cast(conv_bias))
        x, Bm, Cm = jnp.split(xBC, [di, di + n], -1)

        dt_bias = self.param('dt_bias', dt_bias_init, (h,))
        A_log = self.param('A_log', lambda rng, shape: jnp.log(jax.random.uniform(
            rng, shape, jnp.float32, *self.A_init_range)), (h,))
        Dskip = self.param('D', nn.initializers.ones, (h,))
        dt = jax.nn.softplus(dt.astype(jnp.float32) + dt_bias)
        if mask is not None:
            dt = jnp.where(m, dt, 0.0)   # padded steps: no decay and no input
        A = -jnp.exp(A_log)

        angle_new = None
        if self.use_complex_ssm:
            theta = theta.astype(jnp.float32)
            if mask is not None:
                theta = jnp.where(m, theta, 0.0)
            Phi = jnp.cumsum(theta, 1)
            if state is not None:
                Phi = Phi + state['angle'][:, None]
            angle_new = Phi[:, -1]
            Bm = cast(_apply_rotary(Bm.astype(jnp.float32), Phi))
            Cm = cast(_apply_rotary(Cm.astype(jnp.float32), Phi))

        xh = x.reshape(b, l, h, p)
        res = ssd_chunked_scan(xh, dt, A, Bm, Cm, self.chunk_size,
                               initial_state=None if state is None else state['ssm'],
                               return_state=state is not None)
        y, ssm_new = res if state is not None else (res, None)
        y = (y + xh * cast(Dskip)[:, None]).reshape(b, l, di)

        # Gated RMSNorm over the whole inner width (reference: norm_before_gate=False, ngroups=1).
        g = (y * jax.nn.silu(z)).astype(jnp.float32)
        norm_w = self.param('norm', nn.initializers.ones, (di,))
        g = cast(g * jax.lax.rsqrt(jnp.mean(g * g, -1, keepdims=True) + self.norm_eps) * norm_w)
        W_out = self.param('out_proj', lambda rng, shape, dt=jnp.float32:
                           self.out_proj_init_scale * torch_linear(di)(rng, shape, dt), (di, d_model))
        out = g @ cast(W_out)

        if self.reverse:
            out = jnp.flip(out, 1)
        if mask_out is not None:
            out = jnp.where(mask_out[..., None], out, 0)

        if state is None:
            return out
        if mask is None:
            conv_new = xc[:, l:]
        else:
            n_real = jnp.sum(mask.astype(jnp.int32), -1)
            conv_new = jax.vmap(lambda row, nr: jax.lax.dynamic_slice_in_dim(row, nr, k1, 0))(xc, n_real)
        return out, {'conv': conv_new, 'ssm': ssm_new, 'angle': angle_new}
