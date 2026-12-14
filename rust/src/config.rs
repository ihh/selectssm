//! Configuration structs.  Field names and semantics match the JAX implementation
//! (`jax/src/selectssm/selectssm.py`) and the fixture manifest exactly, so the two
//! ports read in parallel.  These are deserialized straight from `fixtures/manifest.json`.

use serde::Deserialize;

fn one() -> usize { 1 }
fn three() -> usize { 3 }
fn yes() -> bool { true }
fn silu() -> String { "silu".to_string() }
fn rms() -> String { "rms".to_string() }
fn two() -> usize { 2 }
fn tenth() -> f64 { 0.1 }
fn point_nine() -> f64 { 0.9 }

/// The largest factor of `n` that is at most `b` (see `selectssm.py:largest_factor_up_to`).
pub fn largest_factor_up_to(b: usize, n: usize) -> usize {
    if n < 2 {
        return n;
    }
    let mut k = b;
    while n % k != 0 {
        k -= 1;
    }
    k
}

/// The JAX default for `chunk_size` when it is `None` (`selectssm.py:default_chunk_size`): the
/// largest factor of `l` up to `sqrt(k*l)`, or `sqrt(k*l)` itself, with padding, if `l` has no
/// factor within a factor of two of that (e.g. `l` is prime).
pub fn default_chunk_size(l: usize, k: usize) -> usize {
    let root = (((k * l) as f64).sqrt() as usize).min(l).max(1);
    let factor = largest_factor_up_to(root, l);
    if 2 * factor >= root { factor } else { root }
}

/// Resolve the chunk size for a sequence of length `l` with `k` channel groups: the config
/// value when present, else [`default_chunk_size`].
pub fn resolve_chunk_size(chunk_size: Option<usize>, l: usize, k: usize) -> usize {
    match chunk_size {
        Some(cs) => cs,
        None => default_chunk_size(l, k),
    }
}
// Hillis–Steele is the default within-chunk scan: ~3–4× faster than the matrix form at equal
// memory/parity, pure burn ops (all backends), and free of the matrix form's `cs²` GPU-buffer
// blow-up.  `ScanAlgo::Cubecl` is faster still where the `cubecl` feature + wgpu are available.
fn hillis() -> ScanAlgo { ScanAlgo::Hillis }

/// Within-chunk scan algorithm.  All variants compute the same linear SSM (parity within the
/// usual floating-point tolerance), trading work, memory, and parallelism:
///
/// * `Matrix` — materialise the `cs×cs` decay matrix and contract it; `O(cs²)` work/transient
///   memory per chunk, GPU-friendly (one big matmul-like op) but the most memory-hungry.
/// * `Hillis` — a Hillis–Steele parallel prefix scan; `O(cs·log cs)` work, no `cs×cs` tensor.
///   The portable (all-backends) analogue of `jax.lax.associative_scan`.
/// * `Cubecl` — a custom GPU scan kernel (one thread per state channel, sequential over the
///   chunk).  Requires the `cubecl` feature and the wgpu backend inside the rematerializing
///   path; everywhere else it transparently falls back to `Hillis`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScanAlgo {
    Matrix,
    Hillis,
    Cubecl,
}

/// Configuration for [`crate::SelectiveSsm`] (mirrors the JAX `SelectiveSSM` module).
#[derive(Debug, Clone, Deserialize)]
pub struct SelectiveSsmConfig {
    /// State width N (must be even when `use_complex_ssm`).
    pub hidden_features: usize,
    #[serde(default)]
    pub reverse: bool,
    #[serde(default)]
    pub complement: bool,
    /// Enable the complex-SSM "RoPE trick".
    #[serde(default)]
    pub use_complex_ssm: bool,
    /// Within-chunk block size.  `None` (JAX default) resolves to
    /// [`default_chunk_size`] at forward time.
    #[serde(default)]
    pub chunk_size: Option<usize>,
    #[serde(default = "one")]
    pub n_channel_groups: usize,
    /// Use the rematerializing chunked scan (recompute chunk intermediates in the backward
    /// pass) instead of the reference scan that retains them.  Default on; bitwise-identical
    /// forward output, far lower training memory.  See [`crate::remat`].
    #[serde(default = "yes")]
    pub use_remat: bool,
    /// Within-chunk scan algorithm (see [`ScanAlgo`]).  Default `Hillis`.
    #[serde(default = "hillis")]
    pub scan_algo: ScanAlgo,
    /// Resolved (integer) low-rank dt projection width R.
    pub dt_rank: usize,
    #[serde(default = "yes")]
    pub dt_proj: bool,
    #[serde(default = "three")]
    pub shift_conv_size: usize,
    #[serde(default = "silu")]
    pub activation: String,
    /// Reverse mode only: add the `D` skip term with the flipped-order `u` after the output is
    /// flipped back, as selectssm < 0.2.0 did (the output at position t then gets the skip
    /// term of position L-1-t).  Default `false`: the skip is added in scan orientation.  Set
    /// `true` only to reproduce models trained with the old behaviour.
    #[serde(default)]
    pub legacy_reverse_skip: bool,
}

/// Configuration for [`crate::BidirectionalMamba`] (mirrors the JAX `BidirectionalMamba`).
#[derive(Debug, Clone, Deserialize)]
pub struct BidirectionalMambaConfig {
    pub hidden_features: usize,
    pub expansion_factor: f64,
    pub dt_rank: usize,
    #[serde(default)]
    pub complement: bool,
    #[serde(default)]
    pub tie_in_proj: bool,
    #[serde(default)]
    pub tie_gate: bool,
    #[serde(default = "yes")]
    pub concatenate_fwd_rev: bool,
    #[serde(default = "silu")]
    pub activation: String,
    /// `"rms"` (default) | `"layer"` | `"group"` | `"batch"`; any other value (incl. `""`,
    /// `"none"`) means no normalization — matching the JAX fall-through.
    #[serde(default = "rms")]
    pub norm_type: String,
    /// BatchNorm momentum (only used when `norm_type == "batch"`).
    #[serde(default = "point_nine")]
    pub bn_momentum: f64,
    #[serde(default)]
    pub mlp_layer: bool,
    /// MLP hidden width multiplier (`dense_expansion * D`); only used when `mlp_layer`.
    #[serde(default = "two")]
    pub dense_expansion: usize,
    /// MLP dropout rate; a no-op at inference (`train=False`), kept for config fidelity.
    #[serde(default = "tenth")]
    pub mlp_dropout_rate: f64,
    #[serde(default)]
    pub use_complex_ssm: bool,
    /// Within-chunk block size for the inner SSMs (`None` → JAX default).
    #[serde(default)]
    pub chunk_size: Option<usize>,
    #[serde(default = "one")]
    pub n_channel_groups: usize,
    #[serde(default = "yes")]
    pub use_remat: bool,
    #[serde(default = "hillis")]
    pub scan_algo: ScanAlgo,
    #[serde(default = "yes")]
    pub dt_proj: bool,
    #[serde(default = "three")]
    pub shift_conv_size: usize,
    /// Passed to the reverse inner SSM; see [`SelectiveSsmConfig::legacy_reverse_skip`].
    #[serde(default)]
    pub legacy_reverse_skip: bool,
}

impl BidirectionalMambaConfig {
    /// Build the inner `SelectiveSsmConfig` for the forward (`reverse=false`) or reverse half.
    pub fn inner_ssm(&self, reverse: bool) -> SelectiveSsmConfig {
        SelectiveSsmConfig {
            hidden_features: self.hidden_features,
            reverse,
            complement: reverse && self.complement,
            use_complex_ssm: self.use_complex_ssm,
            chunk_size: self.chunk_size,
            n_channel_groups: self.n_channel_groups,
            use_remat: self.use_remat,
            scan_algo: self.scan_algo,
            dt_rank: self.dt_rank,
            dt_proj: self.dt_proj,
            shift_conv_size: self.shift_conv_size,
            activation: self.activation.clone(),
            legacy_reverse_skip: self.legacy_reverse_skip,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Same cases as jax/tests/test_fused_scan.py:test_default_chunk_size.
    #[test]
    fn default_chunk_size_matches_jax() {
        for (l, want) in [(1, 1), (2, 1), (12, 3), (64, 8), (1024, 32), (1664, 32), (2048, 32), (1667, 40), (37, 6)] {
            assert_eq!(default_chunk_size(l, 1), want, "l = {l}");
        }
        assert_eq!(default_chunk_size(64, 4), 16);
    }
}
