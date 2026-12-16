"""Mamba-2 (selectssm.ssd): the SSD scan against a sequential recurrence, the layer against
the reference PyTorch implementation, and exact padding, reverse, streaming, the RoPE
trick and bfloat16."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from selectssm import Mamba2, mamba2_initial_state, ssd_chunked_scan

jax.config.update("jax_default_matmul_precision", "highest")

REF = Path(__file__).parent / "data" / "mamba2_ref.npz"


def sequential_ssd(x, dt, A, B, C, h0=None):
    b, l, h, p = x.shape
    n = B.shape[-1]
    state = jnp.zeros((b, h, n, p)) if h0 is None else h0

    def step(S, i):
        xt, dtt, Bt, Ct = i
        S = jnp.exp(A * dtt)[..., None, None] * S + jnp.einsum('bh,bn,bhp->bhnp', dtt, Bt, xt)
        return S, jnp.einsum('bn,bhnp->bhp', Ct, S)

    S, y = jax.lax.scan(step, state, tuple(v.swapaxes(0, 1) for v in (x, dt, B, C)))
    return y.swapaxes(0, 1), S


def random_scan_inputs(key, b=2, l=100, h=3, p=4, n=5):
    k = jax.random.split(key, 6)
    x = jax.random.normal(k[0], (b, l, h, p))
    dt = jax.nn.softplus(jax.random.normal(k[1], (b, l, h)) - 1)
    A = -jnp.exp(jax.random.normal(k[2], (h,)))
    B = jax.random.normal(k[3], (b, l, n))
    C = jax.random.normal(k[4], (b, l, n))
    h0 = jax.random.normal(k[5], (b, h, n, p))
    return x, dt, A, B, C, h0


@pytest.mark.parametrize("chunk", [1, 7, 16, 100, 128])
def test_scan_matches_recurrence(chunk):
    x, dt, A, B, C, h0 = random_scan_inputs(jax.random.PRNGKey(0))
    y_ref, S_ref = sequential_ssd(x, dt, A, B, C, h0)
    y, S = ssd_chunked_scan(x, dt, A, B, C, chunk, initial_state=h0, return_state=True)
    np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(S, S_ref, rtol=1e-4, atol=1e-4)
    y0 = ssd_chunked_scan(x, dt, A, B, C, chunk)
    np.testing.assert_allclose(y0, sequential_ssd(x, dt, A, B, C)[0], rtol=1e-4, atol=1e-4)


def reference_params():
    """The reference layer's parameters in Mamba2's flax layout."""
    z = np.load(REF)
    q = lambda k: jnp.asarray(z["p." + k])
    params = {"in_proj": q("in_proj.weight").T, "conv1d_kernel": q("conv1d.weight")[:, 0].T,
              "conv1d_bias": q("conv1d.bias"), "dt_bias": q("dt_bias"), "A_log": q("A_log"),
              "D": q("D"), "norm": q("norm.weight"), "out_proj": q("out_proj.weight").T}
    grads = {"in_proj": z["g.in_proj.weight"].T, "conv1d_kernel": z["g.conv1d.weight"][:, 0].T,
             "conv1d_bias": z["g.conv1d.bias"], "dt_bias": z["g.dt_bias"], "A_log": z["g.A_log"],
             "D": z["g.D"], "norm": z["g.norm.weight"], "out_proj": z["g.out_proj.weight"].T}
    return z, {"params": params}, grads


def rel(a, b):
    return float(np.abs(np.asarray(a) - b).max() / np.abs(b).max())


@pytest.mark.parametrize("chunk", [16, 64, 128])
def test_matches_reference_layer(chunk):
    z, params, ref_grads = reference_params()
    layer = Mamba2(64, d_state=16, headdim=16, chunk_size=chunk)
    f = lambda p, x: (lambda y: (jnp.sum(y * z["w"]), y))(layer.apply(p, x))
    (_, y), (gp, gx) = jax.value_and_grad(f, (0, 1), has_aux=True)(params, jnp.asarray(z["x"]))
    assert rel(y, z["y"]) < 1e-3   # the reference ran on GPU, with TF32 in its Triton kernels
    assert rel(gx, z["gx"]) < 1e-3
    for k, g in ref_grads.items():
        assert rel(gp["params"][k], g) < 5e-3, k


def init(layer, x, **kw):
    return layer.init(jax.random.PRNGKey(1), x, **kw)


def test_init_shapes_match_reference():
    _, ref, _ = reference_params()
    layer = Mamba2(64, d_state=16, headdim=16)
    p = init(layer, jnp.zeros((1, 10, 64)))
    assert jax.tree_util.tree_map(jnp.shape, p) == jax.tree_util.tree_map(jnp.shape, ref)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("complex_ssm", [False, True])
def test_end_padding_is_exact(reverse, complex_ssm):
    layer = Mamba2(32, d_state=8, headdim=8, chunk_size=16, reverse=reverse, use_complex_ssm=complex_ssm)
    x = jax.random.normal(jax.random.PRNGKey(2), (2, 50, 32))
    p = init(layer, x)
    lens = [50, 37]
    mask = jnp.arange(50)[None] < jnp.array(lens)[:, None]
    xp = jnp.where(mask[..., None], x, 7.0)   # garbage in the padding
    y = layer.apply(p, xp, mask=mask)
    for i, n in enumerate(lens):
        np.testing.assert_allclose(y[i, :n], layer.apply(p, x[i:i + 1, :n])[0], rtol=1e-5, atol=1e-5)
        assert jnp.all(y[i, n:] == 0)


def test_reverse_is_flipped_forward():
    x = jax.random.normal(jax.random.PRNGKey(3), (2, 40, 32))
    fwd = Mamba2(32, d_state=8, headdim=8, chunk_size=16)
    p = init(fwd, x)
    y = Mamba2(32, d_state=8, headdim=8, chunk_size=16, reverse=True).apply(p, x)
    np.testing.assert_allclose(y, jnp.flip(fwd.apply(p, jnp.flip(x, 1)), 1), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("complex_ssm", [False, True])
def test_streaming_matches_whole_sequence(complex_ssm):
    layer = Mamba2(32, d_state=8, headdim=8, chunk_size=16, use_complex_ssm=complex_ssm)
    x = jax.random.normal(jax.random.PRNGKey(4), (2, 70, 32))
    p = init(layer, x)
    whole = layer.apply(p, x)
    state = mamba2_initial_state(2, 64, 8, 8, use_complex_ssm=complex_ssm)
    pieces = []
    for a, b in [(0, 1), (1, 30), (30, 31), (31, 70)]:
        y, state = layer.apply(p, x[:, a:b], state=state)
        pieces.append(y)
    np.testing.assert_allclose(jnp.concatenate(pieces, 1), whole, rtol=1e-4, atol=1e-4)


def test_streaming_with_prefix_mask():
    layer = Mamba2(32, d_state=8, headdim=8, chunk_size=16, use_complex_ssm=True)
    x = jax.random.normal(jax.random.PRNGKey(5), (2, 60, 32))
    p = init(layer, x)
    # sequence 1 has 25 real positions in the first piece, then continues in the second
    mask1 = jnp.arange(30)[None] < jnp.array([30, 25])[:, None]
    state = mamba2_initial_state(2, 64, 8, 8, use_complex_ssm=True)
    _, state = layer.apply(p, jnp.where(mask1[..., None], x[:, :30], 3.0), mask=mask1, state=state)
    y2, _ = layer.apply(p, x[1:2, 25:55], state=jax.tree_util.tree_map(lambda v: v[1:2], state))
    np.testing.assert_allclose(y2, layer.apply(p, x[1:2, :55])[:, 25:], rtol=1e-4, atol=1e-4)


def test_complex_with_zero_angles_is_real():
    x = jax.random.normal(jax.random.PRNGKey(6), (2, 40, 32))
    real = Mamba2(32, d_state=8, headdim=8, chunk_size=16)
    cplx = Mamba2(32, d_state=8, headdim=8, chunk_size=16, use_complex_ssm=True)
    pc = init(cplx, x)
    W = pc["params"]["in_proj"]
    pc["params"]["in_proj"] = W.at[:, -4:].set(0)   # the d_state/2 angle columns
    pr = {"params": dict(pc["params"], in_proj=W[:, :-4])}
    np.testing.assert_allclose(cplx.apply(pc, x), real.apply(pr, x), rtol=1e-5, atol=1e-5)
    pc["params"]["in_proj"] = W   # nonzero angles change the output
    assert not np.allclose(cplx.apply(pc, x), real.apply(pr, x), atol=1e-3)


def test_bfloat16_close_to_float32():
    z, params, _ = reference_params()
    y = Mamba2(64, d_state=16, headdim=16, dtype=jnp.bfloat16).apply(params, jnp.asarray(z["x"]))
    assert y.dtype == jnp.bfloat16
    assert rel(y.astype(jnp.float32), z["y"]) < 3e-2


def test_out_proj_init_scale():
    """out_proj_init_scale multiplies out_proj's init only; every other parameter is the reference's."""
    u = jnp.ones((1, 8, 32))
    ref = Mamba2(32, headdim=16).init(jax.random.PRNGKey(0), u)["params"]
    scaled = Mamba2(32, headdim=16, out_proj_init_scale=0.25).init(jax.random.PRNGKey(0), u)["params"]
    for k in ref:
        want = ref[k] * 0.25 if k == "out_proj" else ref[k]
        assert jnp.allclose(scaled[k], want), k
