"""Padding mask (exact variable-length batching) and streaming state carry."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from selectssm import BidirectionalMamba, SelectiveSSM, selective_ssm_initial_state

jax.config.update("jax_numpy_rank_promotion", "allow")

TOL = dict(rtol=2e-5, atol=2e-5)
D = 8
N = 4


def _x(key, B, L, d=D):
    return jax.random.normal(jax.random.PRNGKey(key), (B, L, d))


def _pad_batch(seqs, L):
    """Stack (1, L_i, D) sequences into (B, L, D), end-padded with junk, plus a prefix mask."""
    junk = 3.0  # padding is not zero, as it would not be in the residual stream of a deep model
    x = jnp.stack([jnp.concatenate([s[0], junk * jnp.ones((L - s.shape[1], s.shape[2]))]) for s in seqs])
    mask = jnp.stack([jnp.arange(L) < s.shape[1] for s in seqs])
    return x, mask


# --------------------------------------------------------------------------------------------
# Padding mask
# --------------------------------------------------------------------------------------------

FIXED = {"legacy_reverse_skip": False}


@pytest.mark.parametrize("cplx", [False, True])
@pytest.mark.parametrize("module", [
    lambda c: SelectiveSSM(hidden_features=N, reverse=True, use_complex_ssm=c, **FIXED),
    lambda c: SelectiveSSM(hidden_features=N, reverse=False, use_complex_ssm=c),
    lambda c: BidirectionalMamba(hidden_features=N, expansion_factor=2.0, ssm_args={"use_complex_ssm": c, **FIXED}),
    lambda c: BidirectionalMamba(hidden_features=N, expansion_factor=2.0, mlp_layer=True, norm_type="layer",
                                 ssm_args={"use_complex_ssm": c, **FIXED}),
], ids=["ssm_rev", "ssm_fwd", "bimamba", "bimamba_mlp_layernorm"])
def test_masked_batch_matches_unpadded(module, cplx):
    model = module(cplx)
    lengths = [37, 64, 50]
    L = max(lengths)
    seqs = [_x(10 + i, 1, n) for i, n in enumerate(lengths)]
    params = model.init(jax.random.PRNGKey(0), seqs[1])
    x, mask = _pad_batch(seqs, L)
    y = model.apply(params, x, mask=mask)
    for i, s in enumerate(seqs):
        n = lengths[i]
        np.testing.assert_allclose(y[i, :n], model.apply(params, s)[0], **TOL)
        np.testing.assert_array_equal(np.asarray(y[i, n:]) if isinstance(model, SelectiveSSM) else 0, 0)


def test_legacy_reverse_skip_mirrors_positions():
    """legacy_reverse_skip=True reproduces the old behaviour: skip term from position L-1-t."""
    x = _x(7, 1, 20)
    new = SelectiveSSM(hidden_features=N, reverse=True, legacy_reverse_skip=False)
    old = SelectiveSSM(hidden_features=N, reverse=True, legacy_reverse_skip=True)
    params = new.init(jax.random.PRNGKey(0), x)
    fwd_in = jnp.flip(x, axis=1)
    # Recover u*D in scan orientation from a causal twin with the same parameters.
    twin = SelectiveSSM(hidden_features=N)
    y_twin = twin.apply(params, fwd_in)          # = scan(u) + u*D, scan orientation
    y_new, y_old = new.apply(params, x), old.apply(params, x)
    np.testing.assert_allclose(y_new, jnp.flip(y_twin, axis=1), **TOL)
    assert not np.allclose(y_old, y_new, **TOL)


def test_unmasked_padding_corrupts_reverse_direction():
    """Sanity check that the test above is sensitive: without the mask, padding leaks in."""
    model = SelectiveSSM(hidden_features=N, reverse=True, **FIXED)
    s = _x(1, 1, 37)
    params = model.init(jax.random.PRNGKey(0), s)
    x, _ = _pad_batch([s], 64)
    assert not np.allclose(model.apply(params, x)[0, :37], model.apply(params, s)[0], **TOL)


def test_masked_gradients_match_unpadded():
    model = BidirectionalMamba(hidden_features=N, expansion_factor=2.0, ssm_args={"use_complex_ssm": True, **FIXED})
    lengths = [29, 48]
    seqs = [_x(20 + i, 1, n) for i, n in enumerate(lengths)]
    params = model.init(jax.random.PRNGKey(0), seqs[1])
    x, mask = _pad_batch(seqs, max(lengths))

    def loss_padded(p):
        y = model.apply(p, x, mask=mask)
        return jnp.sum((y ** 2) * mask[..., None])

    def loss_separate(p):
        return sum(jnp.sum(model.apply(p, s) ** 2) for s in seqs)

    g1, g2 = jax.grad(loss_padded)(params), jax.grad(loss_separate)(params)
    for a, b in zip(jax.tree_util.tree_leaves(g1), jax.tree_util.tree_leaves(g2)):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)


def test_mask_rejected_with_legacy_reverse_skip():
    for model in (SelectiveSSM(hidden_features=N, reverse=True, legacy_reverse_skip=True),
                  BidirectionalMamba(hidden_features=N, expansion_factor=2.0,
                                     ssm_args={"legacy_reverse_skip": True})):
        x = _x(0, 2, 16)
        params = model.init(jax.random.PRNGKey(0), x)
        with pytest.raises(ValueError, match="legacy_reverse_skip=False"):
            model.apply(params, x, mask=jnp.ones((2, 16), bool))


def test_mask_rejected_with_batch_or_group_norm():
    for norm in ("batch", "group"):
        model = BidirectionalMamba(hidden_features=N, expansion_factor=2.0, norm_type=norm)
        x = _x(0, 2, 16, d=32)  # flax GroupNorm defaults to 32 groups
        params = model.init(jax.random.PRNGKey(0), x)
        with pytest.raises(ValueError, match="mask is not supported"):
            model.apply(params, x, mask=jnp.ones((2, 16), bool), mutable=["batch_stats"])


# --------------------------------------------------------------------------------------------
# Streaming state
# --------------------------------------------------------------------------------------------

def _stream(model, params, x, cuts, mask=None):
    B, L, d = x.shape
    m = model
    state = selective_ssm_initial_state(B, d, m.hidden_features, m.shift_conv_size, m.use_complex_ssm)
    ys, bounds = [], [0] + list(cuts) + [L]
    for a, b in zip(bounds[:-1], bounds[1:]):
        y, state = model.apply(params, x[:, a:b], state=state,
                               mask=None if mask is None else mask[:, a:b])
        ys.append(y)
    return jnp.concatenate(ys, axis=1), state


@pytest.mark.parametrize("cplx", [False, True])
@pytest.mark.parametrize("cuts", [[25], [1, 2, 3, 40], [10, 20, 30, 40, 49], list(range(1, 50))],
                         ids=["two_pieces", "tiny_pieces", "even", "one_sample_at_a_time"])
def test_streaming_matches_one_shot(cplx, cuts):
    model = SelectiveSSM(hidden_features=N, use_complex_ssm=cplx)
    x = _x(3, 2, 50)
    params = model.init(jax.random.PRNGKey(0), x)
    y_once = model.apply(params, x)
    y_stream, state = _stream(model, params, x, cuts)
    np.testing.assert_allclose(y_stream, y_once, **TOL)

    # The final state carries everything: continuing from it equals one call over the concatenation.
    x2 = _x(4, 2, 13)
    y_cont, _ = model.apply(params, x2, state=state)
    np.testing.assert_allclose(y_cont, model.apply(params, jnp.concatenate([x, x2], axis=1))[:, 50:], **TOL)


def test_streaming_with_wider_conv_and_channel_groups():
    model = SelectiveSSM(hidden_features=N, shift_conv_size=5, n_channel_groups=2, use_complex_ssm=True)
    x = _x(5, 2, 40)
    params = model.init(jax.random.PRNGKey(0), x)
    y_stream, _ = _stream(model, params, x, [2, 3, 17, 30])  # pieces shorter than the conv context
    np.testing.assert_allclose(y_stream, model.apply(params, x), **TOL)


def test_streaming_with_prefix_mask_matches_per_channel():
    """Read-until batching: channels deliver pieces of different lengths, end-padded with a mask."""
    model = SelectiveSSM(hidden_features=N, use_complex_ssm=True)
    reads = [_x(30, 1, 41), _x(31, 1, 26)]
    params = model.init(jax.random.PRNGKey(0), reads[0])
    pieces = [[(0, 10), (10, 11), (11, 30), (30, 41)],  # channel 0's piece boundaries
              [(0, 4), (4, 20), (20, 21), (21, 26)]]    # channel 1's
    state = selective_ssm_initial_state(2, D, N, 3, True)
    outs = [[], []]
    for step in range(4):
        segs = [r[0, a:b] for r, (a, b) in zip(reads, (p[step] for p in pieces))]
        Lp = max(s.shape[0] for s in segs)
        x, mask = _pad_batch([s[None] for s in segs], Lp)
        y, state = model.apply(params, x, mask=mask, state=state)
        for c, s in enumerate(segs):
            outs[c].append(y[c, :s.shape[0]])
    for c, r in enumerate(reads):
        np.testing.assert_allclose(jnp.concatenate(outs[c]), model.apply(params, r)[0], **TOL)


def test_streaming_rejected_where_unsupported():
    x = _x(0, 1, 16)
    for kwargs in (dict(reverse=True), dict(recursive_scan=True), dict(custom_vjp_scan=True)):
        model = SelectiveSSM(hidden_features=N, **kwargs)
        params = model.init(jax.random.PRNGKey(0), x)
        with pytest.raises(ValueError, match="streaming state"):
            model.apply(params, x, state=selective_ssm_initial_state(1, D, N))
