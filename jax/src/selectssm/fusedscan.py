"""A sequential selective scan, unrolled and rematerialized: fast on GPU.

The recurrence h_t = exp(A dt_t) h_{t-1} + B_t dt_t x_t, y_t = C_t h_t is run step by step,
`unroll` steps per `lax.scan` iteration.  XLA fuses the unrolled steps into a few kernels, so the
(B, D, N) state stays in registers instead of being written out at every step, and neither
exp(A dt) nor the associative scan's O(chunk * B * D * N) intermediates are materialized.

`jax.checkpoint` on the iteration makes the backward pass keep the state only every `unroll`
steps and recompute the rest: residual memory is (L / unroll) * B * D * N plus the inputs.
Without it, autodiff stores every state and the backward pass is ~2.5x slower.
Same function as `ssm_chunked_scan`, to float32 rounding.
"""
import jax
import jax.numpy as jnp

DEFAULT_UNROLL = 16


# Everything that crosses the lax.scan boundary is flattened per segment.  That pins XLA's
# memory layouts to row-major inside the loop: left free, layout assignment propagates the
# surrounding dense layers' choices into it and can make the scan ~1.5x slower.

def _segments (v, c):  # (B, L, X) -> (L/c, c*B*X)
    B, L, X = v.shape
    return v.reshape (B, L // c, c, X).transpose (1, 2, 0, 3).reshape (L // c, c * B * X)


def _unsegment (v, c, B):  # (n, c*B*X) -> (B, n*c, X)
    n = v.shape[0]
    return v.reshape (n, c, B, -1).transpose (2, 0, 1, 3).reshape (B, n * c, -1)


def _fused_scan (x, A, Bcoeff, Ccoeff, dt, h0, unroll):
    batch = x.shape[0]

    def segment (h, inputs):
        x, B, C, dt = (v.reshape (unroll, batch, -1) for v in inputs)
        h, ys = h.reshape (batch, *A.shape), []
        for t in range (unroll):
            h = jnp.exp (A * dt[t][..., None]) * h + B[t][:, None, :] * (x[t] * dt[t])[..., None]
            ys.append (jnp.sum (C[t][:, None, :] * h, axis=-1))
        return h.ravel(), jnp.stack (ys).ravel()

    # prevent_cse is only needed outside lax.scan
    h_final, ys = jax.lax.scan (jax.checkpoint (segment, prevent_cse=False), h0.ravel(),
                                tuple (_segments (v, unroll) for v in (x, Bcoeff, Ccoeff, dt)))
    return _unsegment (ys, unroll, batch), h_final.reshape (h0.shape)


def ssm_fused_scan (x, Acoeff, Bcoeff, Ccoeff, dt, theta=None, unroll: int = None,
                    initial_state=None, return_state: bool = False):
    """Drop-in for `ssm_chunked_scan` (same arguments and results; `unroll` replaces `chunk_size`
    and is a speed and memory setting only).

    x, dt: (B, L, D); Acoeff: (D, N); Bcoeff, Ccoeff: (B, L, N); theta: (B, L, N/2) or None.
    """
    from .selectssm import _apply_rotary
    B, L, D = x.shape
    N = Acoeff.shape[-1]
    unroll = unroll or DEFAULT_UNROLL
    h0, angle0 = initial_state if initial_state is not None else (None, None)
    if h0 is None:
        h0 = jnp.zeros ((B, D, N), jnp.float32)
    elif h0.shape != (B, D, N):
        raise ValueError (f"initial_state h must have shape (B, D, N)={(B, D, N)}; got {h0.shape}")
    angle_final = None
    if theta is not None:
        # rotating B and C by the cumulative angle reduces the complex SSM to the real recurrence
        Phi = jnp.cumsum (theta, axis=1)
        if angle0 is not None:
            Phi = Phi + angle0[:, None, :]
        elif initial_state is not None:
            raise ValueError ("initial_state needs an angle when theta is given")
        angle_final = Phi[:, -1]
        Bcoeff = _apply_rotary (Bcoeff, Phi)
        Ccoeff = _apply_rotary (Ccoeff, Phi)

    # the recurrence runs in float32 whatever the inputs' precision; end padding has dt=0, a no-op
    dtype = x.dtype
    pad = (-L) % unroll
    prep = lambda v: jnp.pad (v.astype (jnp.float32), ((0, 0), (0, pad), (0, 0)))
    y, h_final = _fused_scan (prep (x), Acoeff.astype (jnp.float32), prep (Bcoeff), prep (Ccoeff),
                              prep (jnp.broadcast_to (dt, x.shape)), h0.astype (jnp.float32), unroll)
    y = y[:, :L].astype (dtype)
    return (y, (h_final, angle_final)) if return_state else y
