# TV-Aware Privacy Accounting: implementation notes

Companion to `TV-Aware Privacy Accounting for OpenDP.md`. Maps each design section to code, and lists where the implementation deviates from the design and why.

## Where things are

| Design section | Python prototype (`python/src/opendp/extras/tv/`) | Rust port (`rust/src/`) |
| --- | --- | --- |
| Core abstraction | `_region.py` (`check_params`, `max_tv`, `region_delta`), `_opendp.py` (`with_tv`, `make_with_tv`, `make_drop_tv`, `make_tv_to_profile`) | `measures/mod.rs` (`WithTV<M>`), `combinators/tv/mod.rs` |
| Mechanism TV calculators | `_calculators.py` | `NoisePrivacyMap` impls in `measurements/noise/distribution/{laplace,gaussian}/mod.rs`; `measurements/tv_local/` (RR); `measurements/staircase/` |
| Subsampling (Prop. 1) | `_subsample.py`, `amplify_without_replacement_tv` | `combinators/amplify/mod.rs` |
| Accountant API | `_accountant.py` (`TVAccountant`) | `combinators/tv/accountant.rs` (`TVComposition`), `make_tv_composition`, `CompositionMeasure for WithTV<...>` |
| Local-DP tools | `_local.py` | `measurements/tv_local/` (`make_randomized_response_erasure`), `make_erasure`, `accuracy::{ldp_kl_contraction, ldp_chi2_bound}` |
| DP-SGD integration | `_dpsgd.py` (`dpsgd_tv_profile`, `OpacusTVAccountant`) | (accounting only, by design) |
| Proofs | | one `.tex` per constructor, next to the code |
| Docs notebook | | `docs/source/api/user-guide/combinators/tv-aware-accounting.ipynb` |
| Tests | `python/test/extras/tv/` | `test.rs` in each new module |
| CI, mutation testing | `.github/workflows/tv.yml`, `tools/tv_mutation_check.py`, `python/setup.cfg [mutmut]` | `rust/.cargo/mutants.toml` |

Python usage: `make_laplace(..., MO="WithTV<MaxDivergence>")`, `make_gaussian(..., MO="WithTV<ZeroConcentratedDivergence>")`, `dp.with_tv(...)`, `dp.c.make_tv_composition([...])`.

## Deviations from the design

1. **Discrete Laplace and Gaussian need different TV maps.** OpenDP samples discrete noise on a lattice. At odd lattice shifts the discrete TV is strictly larger than the continuous formulas in the design (for a unit shift, tanh(1/2t) > 1 − e^(−1/2t)), so using them would under-report leakage. The OpenDP hooks use proven discrete bounds:
   * Laplace: 1 − exp(−(m/2t + m/8t²)), m = ⌊d_in⌋ in lattice units. Valid for vectors by a coupling argument. For floats (default lattice 2^−1074) this equals the continuous formula to the last digit.
   * Gaussian: min(√(ρ/2), √(1 − e^(−ρ)), 1), from KL ≤ ρ. This is sound for OpenDP's multivariate discrete Gaussian but looser than 2Φ(d/2σ) − 1 by up to ~25%. The continuous formulas remain available as `laplace_tv` and `gaussian_tv` for the accountant and DP-SGD.
2. **Staircase range.** The paper's App. F1 gives the second TV case for γ ∈ [1/2, ∞), but the density only describes a mechanism for γ ∈ [0, 1]. The staircase therefore reaches η ∈ [(1 − e^−ε)/2, tanh(ε/2)]. `make_staircase` needs the `idealized-numerics` feature, because it samples with floats.
3. **Names in this OpenDP version.** `opendp.extrinsics` is now `opendp.extras`, and `make_population_amplification` is now `amplify_without_replacement`. Prop. 1 matches its substitution / fixed-size semantics.
4. **Rust callers must sometimes name the output measure.** `make_laplace`/`make_gaussian`/`make_geometric` now have two possible output measures each, so Rust code that relied on type inference must write `make_laplace::<_, _, MaxDivergence>(...)`. 24 existing OpenDP test call sites were annotated. Python is unaffected.
5. **RR hooks are new constructors** (`make_randomized_response_bool_tv`, `make_randomized_response_tv`), because the existing RR constructors are not generic over the measure.
6. **Rust accountant engine.** Rust uses the exact log-space convolution with directed rounding. The Python prototype adds a tilted-FFT engine and an exact binomial-mixture engine for large k. Both implementations agree to 1e−12 on the golden corpus (`tv_golden.json`). Directed rounding on every lattice cell makes the Rust engine slow in debug builds, so the Rust golden comparison checks the first 50 cases by default (`TV_GOLDEN_RUST_CASES=1000` runs all of them, ideally on a release build; 200 were checked locally).
7. **DP-SGD sensitivity.** The default μ = 1/σ holds when a neighbor replaces a record by a null record. Pass `sensitivity=2` for arbitrary swaps. Poisson sampling is not covered (Prop. 1 is for sampling without replacement).
8. **Composition grids.** Mixed ε values are placed on an exact common lattice when one exists (ε_min/q, q ≤ 1000); otherwise they are rounded up. Bounds from different automatic grids are each valid, but are only monotone in the parameters when the grid is fixed.

9. **Test schedule.** The design asks for both "10,000 Hypothesis examples" and "deterministic tests under 2 minutes on every pull request". Together they take about 2 hours, so they are split. Pull requests run with `TV_FAST=1` and 200 examples (about 2.5 minutes locally): this skips four slow cases (the k = 6 brute-force oracle, the k = 200 closed form, the paper's DP-SGD setup) and checks the first 200 golden cases. The nightly job runs everything at 10,000 examples. The full 10,000-example run passed locally (306 tests).

## Building and testing on this machine

* Rust tests: `cd rust && cargo test --lib --no-default-features --features "untrusted,ffi,derive,partials" -- tv staircase amplify`.
* Library and bindings: `cargo build --features "untrusted,bindings"` needs Strawberry Perl for vendored OpenSSL (installed at `C:\Strawberry`; put `C:\Strawberry\perl\bin` and `~\.cargo\bin` on PATH). This secure build is the one now in `rust/target/debug`, and all TV tests passed against it (338 passed, 3 nightly-only cases skipped). Without Perl, add `--no-default-features --features "untrusted,bindings,partials"`, which uses OpenDP's **insecure** fallback RNG, for testing only. If `VIRTUAL_ENV` points at a deleted environment, set `PYO3_PYTHON` to a real Python 3.11.
* OpenDP's dev loader only picks up `.pyd` files on Windows: copy `rust/target/debug/opendp.dll` to `<dir>/opendp.pyd` and set `OPENDP_LIB_DIR=<dir>`.
* Python prototype tests without the library: copy `python/test/extras/tv/*.py` (minus `__init__.py`) to a scratch folder and run pytest there with `OPENDP_HEADLESS=true`. `TV_HYPOTHESIS_EXAMPLES` sets the property-test count (default 10,000), and `TV_NIGHTLY=1` enables the statistical audits.
* Mutation smoke test: `python tools/tv_mutation_check.py` (all five listed bugs are caught).
