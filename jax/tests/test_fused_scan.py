"""ssm_fused_scan is the same function as ssm_chunked_scan: values, gradients, state, modules."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from selectssm import BidirectionalMamba, SelectiveSSM, ssm_chunked_scan, ssm_fused_scan

B, L, D, N = 3, 37, 6, 4


def inputs(complex_ssm):
    k = jax.random.split(jax.random.PRNGKey(0), 6)
    a = jax.random.normal(k[1], (D, N // 2)) if complex_ssm else jax.random.normal(k[1], (D, N))
    A = -jnp.exp(jnp.concatenate([a, a], -1) if complex_ssm else a)
    return dict(x=jax.random.normal(k[0], (B, L, D)), Acoeff=A,
                Bcoeff=jax.random.normal(k[2], (B, L, N)), Ccoeff=jax.random.normal(k[3], (B, L, N)),
                dt=jax.nn.softplus(jax.random.normal(k[4], (B, L, D))),
                theta=jax.random.normal(k[5], (B, L, N // 2)) if complex_ssm else None)


def close(a, b, tol=1e-4):
    jax.tree_util.tree_map(lambda p, q: np.testing.assert_allclose(p, q, rtol=tol, atol=tol), a, b)


@pytest.mark.parametrize("complex_ssm", [False, True])
@pytest.mark.parametrize("unroll", [1, 4, 8, 64])
def test_matches_chunked(complex_ssm, unroll):
    a = inputs(complex_ssm)
    h0 = jax.random.normal(jax.random.PRNGKey(9), (B, D, N))
    ang = jax.random.normal(jax.random.PRNGKey(8), (B, N // 2)) if complex_ssm else None

    def loss(fn, **kw):
        def f(a, h0):
            y, (h, angle) = fn(**a, initial_state=(h0, ang), return_state=True, **kw)
            return jnp.sum(jnp.sin(y)) + jnp.sum(jnp.cos(h)), (y, h, angle)
        return jax.value_and_grad(f, argnums=(0, 1), has_aux=True)(a, h0)

    close(loss(ssm_fused_scan, unroll=unroll), loss(ssm_chunked_scan, chunk_size=8))


@pytest.mark.parametrize("complex_ssm", [False, True])
def test_modules_mask_and_gradients(complex_ssm):
    x = jax.random.normal(jax.random.PRNGKey(0), (B, L, D))
    mask = jnp.arange(L)[None] < jnp.array([37, 20, 5])[:, None]

    def run(fused, params=None):
        m = BidirectionalMamba(hidden_features=N, expansion_factor=2, norm_type="rms", complement=False,
                               concatenate_fwd_rev=True, ssm_args=dict(fused_scan=fused, use_complex_ssm=complex_ssm))
        params = params or m.init(jax.random.PRNGKey(1), x)
        return params, jax.value_and_grad(lambda p: jnp.sum(jnp.sin(m.apply(p, x, mask=mask))))(params)

    params, ref = run(False)
    close(run(True, params)[1], ref)


def test_streaming_matches_whole():
    from selectssm import selective_ssm_initial_state
    m = SelectiveSSM(hidden_features=N, fused_scan=True)
    x = jax.random.normal(jax.random.PRNGKey(0), (B, L, D))
    params = m.init(jax.random.PRNGKey(1), x)
    whole = m.apply(params, x)
    state, pieces = selective_ssm_initial_state(B, D, N), []
    for a, b in ((0, 5), (5, 18), (18, L)):
        y, state = m.apply(params, x[:, a:b], state=state)
        pieces.append(y)
    close(jnp.concatenate(pieces, 1), whole)


def test_rejects_conflicting_scans():
    m = SelectiveSSM(fused_scan=True, custom_vjp_scan=True)
    with pytest.raises(ValueError):
        m.init(jax.random.PRNGKey(0), jnp.zeros((1, 8, 4)))


def test_forward_mode_and_second_order():
    """Plain JAX code with no custom VJP, so it composes with jvp and higher-order grad."""
    a = inputs(False)
    f = lambda x: jnp.sum(jnp.sin(ssm_fused_scan(**{**a, "x": x}, unroll=8)))
    v = jax.random.normal(jax.random.PRNGKey(7), a["x"].shape)
    _, jvp = jax.jvp(f, (a["x"],), (v,))
    np.testing.assert_allclose(jvp, jnp.vdot(jax.grad(f)(a["x"]), v), rtol=1e-4)
    g = lambda fn: jax.grad(lambda x: jnp.vdot(jax.grad(fn)(x), v))(a["x"])
    close(g(f), g(lambda x: jnp.sum(jnp.sin(ssm_chunked_scan(**{**a, "x": x}, chunk_size=8)))))


def test_default_chunk_size():
    from selectssm.selectssm import default_chunk_size
    # a good factor is used as before, so nothing is padded
    assert [default_chunk_size(n) for n in (1, 2, 12, 64, 1024, 1664, 2048)] == [1, 1, 3, 8, 32, 32, 32]
    assert default_chunk_size(1667) == 40 and default_chunk_size(37) == 6    # primes: sqrt, padded
    assert default_chunk_size(64, 4) == 16
    assert all(default_chunk_size(n) > 1 for n in range(9, 500))
    a = inputs(True)     # L = 37
    close(ssm_chunked_scan(**a), ssm_chunked_scan(**a, chunk_size=37))
