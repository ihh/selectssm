# selectssm (JAX/Flax)

Selective SSM (Mamba) implementation in JAX/Flax, with multiple scanning strategies
for memory/compute tradeoffs and an optional complex-SSM "RoPE trick" for state tracking.

Based on [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)
and [Mamba-3: Improved Sequence Modeling using State Space Principles](https://arxiv.org/abs/2603.15569).

## Modules

- **`SelectiveSSM`** — Unidirectional selective state space model with causal convolution
  and configurable scanning strategy. With `reverse=True` it runs anti-causally (flips the
  sequence, scans, flips back).
- **`BidirectionalMamba`** — Non-causal wrapper combining a forward and a reverse
  `SelectiveSSM` with gated output projection. Every output position depends on the full
  input, so do not plug this into an autoregressive head.
- **`Mamba2`** — The Mamba-2 mixer (one scalar decay per head, computed by the chunked
  "state-space duality" scan `ssd_chunked_scan`), with the reference PyTorch layer's
  parameters. Supports `reverse`, `mask`, streaming `state` and `use_complex_ssm`, and a
  bfloat16 compute `dtype`. See [Mamba-2](#mamba-2-mamba2).
- **`RCPSWrapper`, `RCPSNorm`, `RCPSEmbedding`, `RCPSLMHead`** — Reverse-complement
  parameter-sharing layers (after Schiff et al., Caduceus, ICML 2024). `RCPSWrapper` makes
  any `(B,L,D) → (B,L,D)` module exactly RC-equivariant.

## Complex SSM ("RoPE trick") — `use_complex_ssm`

`SelectiveSSM(use_complex_ssm=True)` enables a complex-valued diagonal SSM, implemented as a
real recurrence via the Mamba-3 data-dependent RoPE trick (arXiv:2603.15569, Prop. 2/3). This
is **not** standard fixed-frequency positional RoPE — the rotation angle is produced
data-dependently from the input and is what enables state-tracking tasks (e.g. parity) that a
purely real SSM cannot represent.

How it works:

1. A signed rotation angle `theta` (one per `(real, imag)` state pair) is projected from the
   input, analogous to how `dt` is produced.
2. The cumulative angle `Phi_t = sum_{s<=t} theta_s` is formed as a prefix sum, **carried
   across chunks** inside `ssm_chunked_scan`.
3. Both the `B` and `C` projections are rotated by `R(-Phi)` before the (unchanged) real
   recurrence. The `y = Cᵀh` contraction then realises the relative rotation `R(Phi_s - Phi_t)`
   between input and output positions — exactly as RoPE does for query/key, but with
   data-dependent angles.
4. The decay magnitude is tied across each state pair so that each 2×2 block is a scaled
   rotation, making the factorization exact.

Properties:

- **Off by default**, and feature-off is bitwise-identical to the plain real SSM.
- Requires `hidden_features` (N) to be even.
- Supported with the chunked scan only; combining it with `recursive_scan` or
  `custom_vjp_scan` raises an error.
- Composes with the reverse / bidirectional paths and **exactly** with `RCPSWrapper`.

## Scanning strategies

| Strategy | Flag | Description |
|---|---|---|
| Chunked associative scan | default | `jax.lax.associative_scan` within chunks, `jax.lax.scan` across chunks, with `@jax.remat` |
| Recursive scan | `recursive_scan=True` | Recursively splits sequence for lower peak memory |
| Custom VJP scan | `custom_vjp_scan=True` | Recursive scan with hand-written backward pass for minimal memory |
| Fused scan | `fused_scan=True` | Sequential scan, unrolled so XLA fuses the steps, with `jax.checkpoint` on each unrolled segment. Fastest on GPU at larger shapes |

**Use `fused_scan=True` for training on a GPU at realistic shapes.** On an RTX A6000, forward+backward
of the bare scan at B=32, L=1667, D=472, N=16 takes ~40 ms, against ~240 ms for the chunked scan.
It computes the same function, so checkpoints are interchangeable.

Forward + backward of every strategy at that shape but L=1664 = 2^7 x 13, a length the recursive
scans can split (working memory from XLA):

| Scan | ms | GiB |
|---|---|---|
| Fused (16 steps per iteration) | 40 | 0.4 |
| The same without `jax.checkpoint` | 95 | 3.6 |
| One step per iteration, plain autodiff | 116 | 5.0 |
| Chunked (chunk size 8 to 64) | 202-244 | 0.3-0.5 |
| Custom VJP | 278 | 0.6 |
| Recursive | 474 | 0.7 |

A hand-written VJP for the fused scan was no faster than `jax.checkpoint` here. Inside whole
models it was faster by 1-3% (bidirectional) to 8% (causal), too little to justify the extra code.

The chunked scan's default `chunk_size` is the largest factor of L up to sqrt(L), or sqrt(L) with
padding if L has no factor near that.

**Among the other three, the default chunked scan is the most efficient** — on an RTX A6000 it is ~10× faster on the forward and ~25–30× faster on
forward+backward than `recursive_scan` / `custom_vjp_scan`, at equal (low, `@jax.remat`-bounded)
memory, and unlike them it supports the complex-SSM RoPE trick. The other two remain
available for experimentation. Reproduce with `python3 ../scripts/benchmark_scaling.py` (writes
`../fixtures/benchmark_scaling.csv`); see the top-level
[Performance & scaling](../README.md#performance--scaling) section for the full table.

## Mamba-2 (`Mamba2`)

[Mamba-2](https://arxiv.org/abs/2405.21060) shares one decay rate per head across the head's
channels and state dimensions, and shares B and C across heads. The scan then becomes a
decay-masked product inside fixed-size chunks (matrix multiplications), plus a short
recurrence between chunk-end states (`ssd_chunked_scan`, here also done as one small matrix
product). On GPU it trains several times faster than `SelectiveSSM`, at a larger state
(`d_state=128` by default rather than 16).

```python
from selectssm import Mamba2, mamba2_initial_state
y = x + Mamba2(d_model=384, headdim=64, reverse=False)(nn.RMSNorm()(x), mask=mask)
```

`Mamba2` is the mixer only, like the reference's `mamba_ssm.modules.mamba2.Mamba2` (with
`ngroups=1`): add the pre-norm and residual around it. Its parameters are the reference's,
under the names `in_proj`, `conv1d_kernel`, `conv1d_bias`, `dt_bias`, `A_log`, `D`, `norm`
and `out_proj` (projection matrices transposed). `tests/test_mamba2.py` loads a reference
layer's weights (`tests/data/mamba2_ref.npz`, written by `tests/make_mamba2_reference.py`)
and matches its outputs to 1e-4 and its gradients to 2e-3 (float32 on CPU against the
reference's Triton kernels on GPU). Options as in `SelectiveSSM`:

- `reverse=True` runs anti-causally. A bidirectional stack alternates directions between
  layers (as Dorado's LSTM basecallers do), which costs no more than a causal one.
- `mask` makes end padding exact in either direction.
- `state` (from `mamba2_initial_state`) streams a causal layer piece by piece.
- `use_complex_ssm=True` adds the RoPE trick: `in_proj` also produces `d_state/2` angles per
  step and B and C are rotated by their running sum. With one decay per head the decay
  commutes with the rotation, so this is exact.
- `dtype=jnp.bfloat16` computes in bfloat16, with float32 parameters, decays, scan state
  and norm statistics.

Forward + backward of 9 layers in alternating directions (d_model 384, d_inner 704,
headdim 64, d_state 128) at B=32, L=1664 on an RTX A6000, per sequence: 9.9 ms in float32,
6.0 ms in bfloat16. At d_inner 768, headdim 48 the reference CUDA/Triton layer takes 8.6 ms
(float32) and 5.8 ms (bfloat16 autocast), against 11.8 and 7.0 ms here. XLA needs more working
memory than the reference (about 2.7 GiB a layer in float32); wrapping each block in
`nn.remat` cut it fivefold at 9 layers (24.5 to 4.6 GiB) for ~20% more time. `chunk_size` (default 128) is a
speed setting. Not ported to Rust.

## Installation

This package lives in the `jax/` subdirectory of the repository:

```bash
pip install "git+ssh://git@github.com/ihh/selectssm.git#subdirectory=jax"
```

or, from a checkout:

```bash
pip install ./jax              # or: cd jax && pip install -e .
```

## Usage

```python
from selectssm import SelectiveSSM, BidirectionalMamba, RCPSWrapper

# Unidirectional (causal)
ssm = SelectiveSSM(hidden_features=16)

# Complex SSM via the RoPE trick (enables state tracking)
ssm_cplx = SelectiveSSM(hidden_features=16, use_complex_ssm=True)

# Bidirectional (non-causal) — no equivariance guarantee
bimamba = BidirectionalMamba(hidden_features=16, expansion_factor=2.0)

# Exactly RC-equivariant: wrap any (B,L,D)->(B,L,D) module in RCPSWrapper.
rc_bimamba = RCPSWrapper(
    module_cls=BidirectionalMamba,
    module_kwargs={'hidden_features': 16, 'expansion_factor': 2.0},
)
```

## Variable-length batches (`mask`)

To batch sequences of different lengths, end-pad them and pass a `(B, L)` mask that is
true at real positions:

```python
y = model.apply(params, x, mask=mask)   # SelectiveSSM or BidirectionalMamba
```

Padded positions become exact no-ops. The SSM input is zeroed there, and so are `dt` and
`theta`, so the state neither decays, takes input nor rotates. Outputs at real positions
then equal those of each unpadded sequence, in both scan directions. This is the same
mechanism `ssm_chunked_scan` already uses for chunk-size padding. Not supported with
`norm_type="batch"` or `"group"`, whose statistics would include the padding. In reverse
mode, masking is not supported with `legacy_reverse_skip=True` (see below).

## Streaming (`state`)

A causal `SelectiveSSM` can process a sequence in pieces, carrying its state between calls:

```python
from selectssm import selective_ssm_initial_state

state = selective_ssm_initial_state(B, D, hidden_features=16, shift_conv_size=3, use_complex_ssm=False)
for piece in pieces:                      # (B, L_i, D) each
    y, state = ssm.apply(params, piece, state=state)
```

The state holds the shift conv's last inputs, the SSM state `h`, and, for the complex SSM,
the cumulative rotation angle. Concatenated outputs equal one call on the whole sequence.
A prefix mask can be combined with `state` when sequences in a batch deliver pieces of
different lengths. `ssm_chunked_scan` exposes the same thing through `initial_state=` and
`return_state=True`. Streaming is causal-only (`reverse=False`) and chunked-scan-only.

## Reverse-mode skip term (`legacy_reverse_skip`)

Before 0.2.0, reverse mode added the `D` skip term after flipping the output back, while `u`
was still in flipped order. So the output at position `t` got the skip term of the mirrored
position `L-1-t`, and outputs depended on the total sequence length. Since 0.2.0 the skip
term is added in the scan orientation, which gives the intended anti-causal model.

This changes the outputs of every model with a reverse direction: `SelectiveSSM(reverse=True)`,
`BidirectionalMamba` and `RCPSWrapper`. Parameter shapes are unchanged, so old checkpoints
still load, but they compute something different. To reproduce a model trained with an
earlier version, set `legacy_reverse_skip=True` (for `BidirectionalMamba`, via
`ssm_args={"legacy_reverse_skip": True}`). Causal models are unaffected.

## Testing

```bash
pip install -e './jax[test]'
cd jax && pytest                      # all tests
pytest -m "not slow"                  # skip the parity training test
```

The parity test (`tests/test_parity.py`) trains a tiny one-layer model on short sequences and
evaluates on longer, held-out ones: `use_complex_ssm=True` learns parity and length-generalizes,
while `use_complex_ssm=False` stays near chance.

## Cross-language fixtures

`scripts/generate_fixtures.py` writes golden vectors (inputs, parameters, forward outputs, and
gradients) to the repo-level `fixtures/` directory. These are the shared source of truth that
the Rust port asserts parity against. Regenerate with:

```bash
pip install -e './jax[fixtures]'
python jax/scripts/generate_fixtures.py
```
