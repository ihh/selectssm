# Changelog

The JAX package and the Rust crate share version numbers.

## Unreleased

- **JAX: Mamba-2.** `Mamba2`, the Mamba-2 mixer with the reference PyTorch layer's
  parameters, computed by a chunked SSD scan (`ssd_chunked_scan`), with `reverse`, `mask`,
  streaming `state` (`mamba2_initial_state`), the RoPE trick (`use_complex_ssm`) and a bfloat16
  compute `dtype`. Matches mamba_ssm 2.2.4's layer to float32 rounding (test fixture
  included). About 2.5x faster to train than `BidirectionalMamba` with the fused scan at
  equal parameters. Not ported to Rust.
- **JAX: fused scan.** `SelectiveSSM(fused_scan=True)` (or `ssm_args={"fused_scan": True}` on
  `BidirectionalMamba`) runs the recurrence sequentially, unrolled so that XLA fuses the steps
  and rematerialized with `jax.checkpoint`. Same function and parameters as the default chunked scan, to
  float32 rounding, and several times faster to train with on GPU. Supports `mask`, streaming
  state and `use_complex_ssm`. Off by default; also exported as `ssm_fused_scan`. Not ported
  to Rust.
- **Default `chunk_size` no longer collapses when L has no good factor** (JAX and Rust). It was
  the largest factor of L up to sqrt(L), which is 1 for a prime L: a sequential scan that stores
  every state. It is now sqrt(L), with padding, unless L has a factor within a factor of two of
  that. Speed and memory only; outputs agree to float32 rounding.

## 0.2.0

**Breaking: reverse-direction outputs change.** Every model with a reverse direction computes
something different: `SelectiveSSM(reverse=True)` / `SelectiveSsm` with `reverse: true`,
`BidirectionalMamba`, and the RCPS wrappers. Causal models are unaffected.

- **Reverse-mode skip term fixed.** Up to 0.1.x, reverse mode added the `D` skip term after
  flipping the scan output back, while `u` was still in flipped order. So the output at
  position `t` got the skip term of the mirrored position `L-1-t`, and outputs depended on the
  total sequence length. The skip term is now added in scan orientation, before the
  flip-back. Parameter shapes are unchanged, so old checkpoints still load. To reproduce a
  model trained with 0.1.x, set `legacy_reverse_skip=True`: in JAX on `SelectiveSSM`, or on
  `BidirectionalMamba` via `ssm_args={"legacy_reverse_skip": True}`; in Rust on
  `SelectiveSsmConfig` or `BidirectionalMambaConfig` (serde default `false`).
- **Fixtures regenerated.** The 13 fixtures with a reverse direction now use the fixed skip
  term, and the manifest records `legacy_reverse_skip` for every case. Three new cases
  (`selective_rev_real_legacy`, `selective_rev_cplx_legacy`, `bidirectional_tied_legacy`) keep
  the legacy path under cross-language parity. The forward-only fixtures are unchanged.
- **JAX: padding mask.** `SelectiveSSM` and `BidirectionalMamba` take `mask=(B, L)`. With
  end padding, outputs at real positions equal those of the unpadded sequences, in both
  directions. Not supported with `norm_type="batch"`/`"group"`, or with
  `legacy_reverse_skip=True` in reverse mode.
- **JAX: streaming state.** A causal `SelectiveSSM` takes `state=` and returns
  `(y, new_state)`, so a sequence can be processed in pieces
  (`selective_ssm_initial_state`). `ssm_chunked_scan` exposes the same thing through
  `initial_state=` / `return_state=True`. Not yet ported to Rust.
- **Rust:** the generic forward and the fused NdArray inference path both implement the fixed
  skip term, with `legacy_reverse_skip` as an opt-out.
