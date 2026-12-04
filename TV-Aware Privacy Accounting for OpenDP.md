# TV-Aware Privacy Accounting for OpenDP

Nov 8, 2026 · @Farid

## Purpose

Extend OpenDP so every mechanism can carry (ε, δ, η): (ε, δ)-DP plus η, the maximum total variation (TV) between its output distributions on neighboring inputs. This implements Ghazi & Issa, [Total Variation Meets Differential Privacy](https://arxiv.org/abs/2311.01553) also present in the folder Extension as a PDF. η-TV equals (0, η)-DP; it cuts a slope −1 line off the privacy region. Tracking it yields tighter composition, closure under subsampling, an explicit membership-inference bound (attacker advantage ≤ η) and sharper local-DP utility bounds. Out of scope: a DP-SGD trainer.

## OpenDP context

Target [OpenDP](https://github.com/opendp/opendp) 0.15.x: a Rust core (`rust/`) with generated Python and R bindings. Building blocks to reuse:

- **Measures** set the privacy-loss type: `MaxDivergence` (ε), `Approximate<M>` (d, δ), `SmoothedMaxDivergence` (a `PrivacyProfile` ε ↦ δ(ε)), `ZeroConcentratedDivergence`.
- **Measurements** pair a randomized function with a privacy map d\_in ↦ d\_out: `make_laplace`, `make_gaussian` (zCDP), `make_randomized_response[_bool|_bitvec]`.
- **Combinators**: `make_composition`, odometers with `make_privacy_filter`, measure casts (`make_approximate`, `make_zCDP_to_approxDP`, `make_fix_delta`), `make_population_amplification`.

A `PrivacyProfile` evaluated at ε = 0 already equals TV; this extension makes η exact, explicit and composable. New code goes behind the `contrib` feature, with a proof per constructor, as OpenDP's [contribution process](https://docs.opendp.org/en/stable/contributing/contribution-process.html) requires.

## Core abstraction

Add a wrapper measure `WithTV<M>` whose distance is `(M::Distance, f64)`:

- `WithTV<Approximate<MaxDivergence>>` → ((ε, δ), η), the main type.
- `WithTV<MaxDivergence>` → (ε, η), for local DP.

Valid range: δ ≤ η ≤ δ + (1 − δ)·tanh(ε/2); clamp larger η down, since (ε, δ) already implies it. New casts:

- `make_with_tv(meas, tv_map)` attaches a map d\_in ↦ η.
- `make_drop_tv(meas)` returns to `M`.
- `make_tv_to_profile(meas)` emits the exact `PrivacyProfile` of the (ε, δ, η) region: δ(ε′) = max over region vertices (β\_II, β\_I) of 1 − β\_I − e^ε′·β\_II. `make_fix_delta` then works unchanged.

Every map must round η and δ up, using OpenDP's conservative `Inf*` arithmetic.

## Mechanism TV calculators

Each existing constructor gains a `WithTV` output-measure option, using these maps (Φ = standard normal CDF):

| Mechanism | η(d\_in) | Hook |
| --- | --- | --- |
| Laplace, scale b | 1 − exp(−d\_in / 2b) | `make_laplace` |
| Gaussian, scale σ | 2Φ(d\_in / 2σ) − 1 | `make_gaussian` |
| Boolean RR, prob p | 2p − 1 | `make_randomized_response_bool` |
| k-ary RR, prob p | p − (1 − p)/(k − 1) | `make_randomized_response` |
| Staircase, γ, ε, Δ | paper App. F1, two cases on γ | new `make_staircase` |

η is 0 when d\_in = 0. Confirm OpenDP's `prob` semantics for RR before coding. Φ needs an upward-rounded implementation. The staircase mechanism exactly fills the (ε, 0, η) region, so it is the reference for tightness tests.

## Subsampling (Prop. 1)

Extend `make_population_amplification` to `WithTV` measures. With sampling rate p = sample size / population size:

(ε, δ, η) ↦ (ln(1 + p(e^ε − 1)), pδ, pη)

This is tight for all three parameters at once. The η rule alone holds for any measure. Keep the existing `honest-but-curious` gate. The proposition covers uniform sampling without replacement only; do not apply it to Poisson sampling without a separate proof.

## Accountant API

Compose k mechanisms (εᵢ, δᵢ, ηᵢ) through the dominating mechanism's privacy-loss distribution; never evaluate the paper's eq. (5) directly, which overflows and cancels. Per step, with αᵢ = 1 − (ηᵢ − δᵢ)(1 + e^εᵢ) / ((1 − δᵢ)(e^εᵢ − 1)), the loss is:

- +∞ with probability δᵢ;
- +εᵢ, 0, −εᵢ with probabilities (1 − δᵢ) times (1 − αᵢ)e^εᵢ/(1 + e^εᵢ), αᵢ, (1 − αᵢ)/(1 + e^εᵢ).

Convolve the finite parts (normalized) in log space, by FFT for large k, giving law P. Then δ(ε′) = 1 − Π(1 − δᵢ) + Π(1 − δᵢ)·Σ\_{L > ε′} P(L)(1 − e^(ε′ − L)), and composed η = δ(0). For mixed εᵢ, round each up to a grid multiple, keeping ηᵢ; the bound stays valid.

Expose:

- `make_tv_composition(measurements)` → a `SmoothedMaxDivergence` measurement; `make_composition` also accepts `WithTV` inputs.
- Python `TVAccountant`: `add(eps, delta, eta, count=1)`, `delta(eps)`, `epsilon(delta)`, `tv()`, `tradeoff_curve()`.

Adaptive composition is supported when per-query parameters are fixed in advance; fully adaptive odometers are out of scope.

## Local-DP tools

- `make_randomized_response_erasure(eps, eta)`: bool in, `Option<bool>` out (None = erasure). Report the truth with probability ηe^ε/(e^ε − 1), flip with η/(e^ε − 1), erase otherwise. Measure: `WithTV<MaxDivergence>`. Preceded by the indicator 1{P₁(x) > P₀(x)}, it maximizes output TV (Prop. 2).
- `make_erasure(meas, alpha)`: erase any output with probability α, mapping (ε, δ, η) ↦ (ε, (1 − α)δ, (1 − α)η). This converts ε-LDP into ε-LDP + η-TV (Thm. 7).
- Utility bounds in `opendp.accuracy`:
  - `ldp_kl_contraction(eps, eta)` = η(e^ε − 1)/(e^ε + 1) (Thm. 5);
  - `ldp_max_f_divergence(eps, eta, f)` = η(f(e^ε) + e^ε·f(e^−ε))/(e^ε − 1) (Thm. 4);
  - `ldp_chi2_bound(eps, eta, tv_in)` = 4η(e^ε − 1)(e^−ε + 1)·tv\_in² (Thm. 6).

## DP-SGD integration

OpenDP has no DP-SGD trainer, so add accounting only: `dpsgd_tv_profile(noise_multiplier, sample_rate, steps, eps_grid)`.

1. Per step, the Gaussian with noise multiplier σ is μ-GDP with μ = 1/σ. For each ε in the grid (default 0 to 10, step 0.1): δ(ε) = Φ(−ε/μ + μ/2) − e^ε·Φ(−ε/μ − μ/2), and η = 2Φ(μ/2) − 1.
2. Amplify each triple with Prop. 1.
3. Compose all steps with the accountant, once per grid point; intersect by taking the minimum δ at each ε′.
4. Return a `PrivacyProfile`, `epsilon(delta)` and the final η as the membership-inference bound.

Also ship an adapter matching Opacus's accountant interface (`step`, `get_epsilon`). Poisson sampling waits on the proof noted under Subsampling.

## Build order

Build a Python prototype in `opendp.extrinsics` first, then the Rust port with FFI bindings and proofs, then a docs notebook. Merge a component only when its tests under Testing and verification pass.

Paper typos to avoid: Thm. 6 and eq. (26) invert the η bound, which is (e^ε − 1)/(e^ε + 1); eq. (20) should read E\_P₁\[f(dP₀/dP₁)\].

## Testing and verification

The implementation is correct when it is **sound** (never reports less privacy loss than the truth), **tight** where the paper proves tightness, and **better** than (ε, δ)-only accounting whenever η is below its maximum. Every test below targets one of these three properties.

### Reference oracles

Check the production accountant against independent implementations, so a shared bug cannot pass unnoticed:

1. **Brute force (trusted).** Enumerate every output sequence of the k-fold dominating mechanism (3^k outcomes, 5^k with δ > 0) in exact rational or 100-digit `mpmath` arithmetic. Compute δ(ε′) = Σₛ max(0, P̃₀(s) − e^ε′·P̃₁(s)) straight from Definition 1. Feasible for k ≤ 10.
2. **Closed form.** The paper's eq. (5) in 100-digit precision, for k ≤ 200.
3. **Production.** The log-space convolution accountant.

Pass: oracles 1 and 2 agree to 1e−12 relative; production matches oracle 2 to 1e−9.

Exact external oracles for real mechanisms:

- **Gaussian:** k-fold μ-GDP is exactly √k·μ-GDP, so its composed profile and TV, 2Φ(√k·μ/2) − 1, are closed form.
- **Randomized response:** exact composed profile by binomial enumeration.
- **Laplace:** exact composed profile from a high-resolution PLD (for example Google's `dp_accounting`) or numerical integration.
- **Staircase:** its likelihood ratio takes only e^ε, 1 and e^−ε, so its exact loss distribution comes from integrating its density.

### Deterministic test layers

| Layer | What is checked | Pass criterion |
| --- | --- | --- |
| Special cases | α = 0 reproduces Kairouz et al. eq. (6); η = δ (α = 1) gives δ(ε′) = 1 − (1 − δ)^k for all ε′, the Bayes-security rule; k = 1 returns the input region; subsampling with p = 1 and erasure with α = 0 are identities | 1e−12 |
| Soundness | Laplace, Gaussian, RR and staircase at ε ∈ {0.1, 0.5, 1, 2, 4}, k ∈ {1, 2, 5, 10, 50, 100, 1000}: accountant δ(ε′) ≥ exact δ(ε′) on 200 ε′ points, and composed η ≥ exact composed TV | zero violations beyond 1e−12 |
| Tightness | Staircase composition equals the accountant (Thm. 2 is tight for it); the subsampled dominating mechanism matches Prop. 1 exactly | 1e−9 |
| Improvement | Accountant ≤ Kairouz et al. at every ε′, and strictly smaller somewhere whenever η < max; reproduce Fig. 3 (Laplace, ε = 1) and Fig. 4 (ε = 1, δ = 0, α = 0.3, k ∈ {1, 5}) | every grid case |
| Properties | Random (ε, δ, η, k) and mixed mechanism lists via Hypothesis: δ(ε′) in \[0, 1\] and non-increasing; δ(0) = composed η; monotone in every εᵢ, δᵢ, ηᵢ; order-invariant; associative; a finer ε grid never gives a larger δ and never drops below the exact value | 10,000 examples, no failures |
| Numerics | ε from 1e−6 to 50, δ down to 1e−15, k up to 10⁵; ε → 0 uses the limit of α's 0/0 form | no NaN or inf; float result ≥ 100-digit reference and within 1e−6 relative; 10⁴ steps in under 1 s |
| Inputs | η < δ, ε < 0, δ outside \[0, 1\], p outside (0, 1\], α outside \[0, 1\] rejected; η above max clamped | correct error type |

### Statistical audits

Black-box checks that run the actual samplers, catching a wrong TV formula or a sampler that does not match its privacy map:

- **TV estimation.** For each calculator mechanism, draw n = 10⁶ samples from M(D₀) and M(D₁). Fix the optimal event A in advance (the set where the likelihood ratio exceeds 1), so TV = P₀(A) − P₁(A). Claimed η must be at least the lower confidence bound (Clopper–Pearson, 1 − 10⁻⁶) and within 3 standard errors of the estimate.
- **Region audit.** For Laplace composed k ∈ {1, 5}, run the Neyman–Pearson test at 50 thresholds. No empirical (type I, type II) pair may fall below the claimed tradeoff curve by more than its 10⁻⁶ confidence margin.
- **Samplers.** Output frequencies of the erasure and RR mechanisms match their stated probabilities (χ² goodness of fit, p > 10⁻⁶).
- **Subsampling.** Draw a real fixed-size sample of n from neighboring populations of size N before running the mechanism. The estimated output TV must match p·η, with p = n/N, within 3 standard errors.
- **Membership inference (end to end).** This checks the claim that attacker advantage ≤ η. Train the DP-SGD logistic-regression model 2,000 times on 1,000 points, half the runs with one canary record added. Attack the canary with the best loss-threshold test. The lower confidence bound on its advantage (TPR − FPR) must not exceed the reported η.

Audits give lower bounds on leakage, so they catch soundness bugs (underestimates), not looseness.

### Local-DP and DP-SGD tests

- **Prop. 2.** For 1,000 random (P₀, P₁) pairs on 2 to 20 symbols, the binary erasure mechanism gives output TV = η·TV(P₀, P₁) to 1e−12. Random channels in Q\_ε,η (random ε-LDP matrices followed by erasure) never exceed it.
- **Thms. 4–6.** Fuzz random feasible channels and input pairs: the computed f-divergence, KL ratio and χ² never exceed the bound functions. Q\* attains Thm. 4's value, and its Le Cam divergence at β = 1/2 equals Thm. 5's value, both to 1e−12.
- **`make_erasure`.** Build the resulting channel matrix and check its exact LDP ratio and TV against the map.
- **DP-SGD.** With one step, the profile matches the subsampled Gaussian's triple, including η = q·(2Φ(1/2σ) − 1). For the paper's setup (n = 60,000, batch 256, 15 epochs), the curve lies below Kairouz et al. for every ε in \[0.5, 3.4\]. The Opacus adapter's `get_epsilon` equals `epsilon(delta)` from the direct call.

### Test-suite quality and CI

- **Mutation testing.** Inject known bugs and confirm at least one test fails for each: drop the Π(1 − δᵢ) factor, round ε down instead of up, swap P₀ and P₁, shift the convolution index by one, forget to clamp η. Use `mutmut` for Python and `cargo-mutants` for Rust.
- **Cross-implementation.** The Python prototype and the Rust port produce identical results (1e−12) on a frozen corpus of 1,000 random parameter sets, stored as golden JSON.
- **Schedule.** Deterministic tests run on every pull request in under 2 minutes; statistical audits run nightly with fixed seeds. At 10⁻⁶ false-alarm probability per audit, the whole suite flakes less than once in 1,000 runs.
