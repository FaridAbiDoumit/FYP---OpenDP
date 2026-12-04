# TV-Aware Accounting: Function Reference

Every function added for TV-aware privacy accounting, grouped by component. Each entry gives its inputs, its output, what it does, how it works, and **where it comes from in the paper**: Ghazi & Issa, *Total Variation Meets Differential Privacy* (`Total variation meets Differential Privacy.pdf` in this folder).

**Where the code lives**

* **Python prototype:** `python/src/opendp/extras/tv/`, imported as `from opendp.extras import tv`. The accountant, calculators and bounds need only numpy and scipy. Functions named `make_*` build OpenDP measurements and need the compiled library.
* **Rust port:** `rust/src/`, called from Python as `dp.<name>` (measures), `dp.c.<name>` (combinators), `dp.m.<name>` (measurements) and `opendp.accuracy.<name>`.
* **Both:** many functions exist in both forms with the same meaning. The cross-implementation tests check that they agree to 1e-12.

**Notation**

* **ε** (epsilon): the DP privacy-loss bound. **δ** (delta): the probability that the ε bound fails.
* **η** (eta): the largest total variation (TV) between a mechanism's output distributions on neighboring inputs. It is also a bound on any membership-inference attacker's advantage (TPR − FPR).
* **d_in**: input distance, for example how many records differ.
* **Triple**: an (ε, δ, η) guarantee.
* **Region**: the set of (type I, type II) error pairs that an (ε, δ, η) guarantee allows. Its lower boundary is the **tradeoff curve** (the paper calls it the ROC curve).
* **Privacy profile**: the function ε′ ↦ δ(ε′), the smallest δ that holds at each ε′.
* **Rounding:** every function rounds privacy numbers *up* (conservatively). Python nudges results up by a few ulps (units in the last place); Rust uses OpenDP's `Inf*` directed-rounding arithmetic. The paper works in exact arithmetic, so it has nothing to check here.

## How to read the paper references

Each function has a **Paper** line in the form **p. N, Name**, followed by what to look for there:

* **Page numbers** are the PDF's page numbers. They match the numbers printed on the pages.
* **Names** are the paper's own: "Theorem 2", "Equation (43)", "Section VI-C (Staircase Mechanism)", and so on. Equation numbers appear in brackets at the right edge of each equation.
* **"Not in the paper"** marks functions with no counterpart in the paper. Each says what it is based on instead; the proofs are in the `.tex` files next to the Rust code.

**Where things are in the paper**

| Page | What is on it |
| --- | --- |
| 2 | Section II (Preliminaries): Definition 1 (DP), Definition 2 (ROC curve), Theorem 1 (Kairouz et al.'s DP region) |
| 3 | Remark 1 (largest possible η) · Definition 3 (total variation) · Definition 4 (η-TV mechanism), Equation (1), and the sentence "η-TV can be rewritten as (0, η)-DP" · Corollary 1, Equations (2)–(4) · Figure 2 · start of Section III and Theorem 2 |
| 4 | Theorem 2 continued: Equation (5) and the definition of α just below it · Section III-A (Comparison): Kairouz et al.'s Equation (6), Figure 3, Figure 4 · Section III-B (Discussion), part 1) Membership Inference Attacks |
| 5 | Bayes-security example (end of III-B1) · III-B2 (DP-SGD discussion) · Section III-C (Proof): 1) Dominating Mechanism, Equation (7) · 2) Composed Dominating Mechanism, Equations (8)–(10) |
| 6 | 3) Converse (Blackwell argument) · Section IV (Subsampling): Proposition 1, plus the sentence "if M is η-TV, then M ∘ Sample_m is pη-TV" · Section V: Definition 5, Theorem 3 |
| 7 | End of Section V: erasure remark and Remark 4 · Section VI (Applications): VI-A Laplace (Equations (14)–(15) and its TV) · VI-B Gaussian (Equation (16)) · VI-C Staircase (density, TV formula, γ = 0.0139 example) · VI-D DP-SGD (Equations (17)–(18)) |
| 8 | Figure 5 and "the intersection of all such regions" (end of VI-D) · Section VII (TV with local DP): VII-A Equations (19)–(23), including the f-divergence Equation (20) · VII-B Definition 6, Equation (24); Definition 7, Equation (25) |
| 9 | Equations (26)–(29): the TV of an LDP channel, the set Q_{ε,η}, and the dominating channel Q* · Proposition 2, Equations (30)–(31) · Theorem 4, Equation (32) · VII-C: Theorem 5, Equations (33)–(34); M-ary randomized response, Equation (35); proof of Theorem 5 |
| 10 | Le Cam divergence, Equations (38)–(39) · VII-C1 (binary mechanism with erasure) · VII-D: Theorem 6, Equation (40) · VII-E: Theorem 7, Equation (42) |
| 12 | Appendix A (approximate DP): Equations (43)–(44) and the "p₁ + p₂" split · Appendix B (proof of Theorem 3) · Appendix C (proof of Proposition 1) |
| 13 | Appendix D (Laplace TV) · Appendix E (Gaussian TV) · Appendix F (staircase: 1) Total Variation, 2) Privacy Region) · Appendix G (proof of Proposition 2) |
| 14 | Appendix H (proof of Theorem 7) |

**Typos in the paper** (the code follows the corrected versions):

* **p. 9, Equation (26) and p. 10, Theorem 6:** the condition on η prints the ratio (e^ε − 1)/(e^ε + 1) upside down.
* **p. 8, Equation (20):** the f-divergence is written with the wrong expectation; it should be E_{P₁}[f(dP₀/dP₁)].
* **p. 7, Section VI-C:** says the staircase's second case holds for γ ∈ [1/2, ∞); the density only makes sense for γ ≤ 1.
* **pp. 9–10, proofs of Theorems 5 and 6:** they cite "Lemma 4", which appears to mean Theorem 4.

---

## 1. Core abstraction: the (ε, δ, η) privacy type

### Shared numeric helpers (Python, `_numerics.py`)

Used by everything else; not part of the public API except `TVParameterError`. **Paper:** not in the paper; these are floating-point safety helpers.

| Function | Input → Output | What it does / how |
| --- | --- | --- |
| `TVParameterError` | – | Exception (subclass of `ValueError`) raised for any invalid ε, δ, η, rate, etc. |
| `up(x, n=2)` / `down(x, n=2)` | float → float | Moves `x` up or down by `n` ulps with `math.nextafter`. Covers libm's 1–2 ulp error so results stay on the safe side. |
| `tanh_half(eps)` | ε → tanh(ε/2) | Exact at 0 and ∞. Equals (e^ε − 1)/(e^ε + 1), the ratio that appears throughout the paper, without overflow. |
| `phi`, `phi_up`, `phi_down` | x → Φ(x) | Standard normal CDF via `erfc`, rounded up or down by 4 ulps. Φ appears in Equations (16)–(18), p. 7. |
| `log_phi(x)` | x → log Φ(x) | Uses scipy's `log_ndtr`: accurate deep in the lower tail, where Φ itself underflows. |
| `erf_up(x)`, `neg_expm1_up(x)` | x → erf(x), 1 − e^(−x) | Rounded up. `neg_expm1_up` uses `expm1`, so small x keeps full precision. |
| `check_unit`, `check_nonneg` | (name, value) → value | Validate a parameter in [0, 1] or ≥ 0, else raise `TVParameterError`. |

### `TVParams` (Python)

* **Input:** `epsilon`, `delta`, `eta`.
* **Output:** a named tuple.
* **What:** a validated triple, as returned by `check_params`, `amplify_tv` and `erase_params`.
* **Paper:**
  * **p. 2, Definition 1:** what (ε, δ)-DP means.
  * **p. 3, Definition 4:** what η-TV means.

### `max_tv(epsilon, delta)` (Python and Rust)

* **Input:** ε ≥ 0, δ ∈ [0, 1].
* **Output:** float, the largest η that (ε, δ)-DP already implies.
* **What:** returns δ + (1 − δ)·tanh(ε/2). Any η above this carries no information, so it is clamped down to it.
* **How:** special cases: δ = 1 or ε = ∞ gives 1, and ε = 0 gives δ. Otherwise it evaluates the formula with tanh and rounds up.
* **Paper:**
  * **p. 3, Remark 1:** "the maximum possible value for η" is δ + (1 − δ)(e^ε − 1)/(e^ε + 1).
  * The same bound is the upper end of η's range in Corollary 1 (p. 3) and Theorem 2 (p. 3).

### `check_params(epsilon, delta, eta=None)` (Python); `check_triple(epsilon, delta, eta)` (Rust)

* **Input:** a candidate triple. In Python, `eta=None` means "no TV information".
* **Output:** a valid `TVParams` / `(f64, f64, f64)`, or an error.
* **What:** rejects ε < 0, δ or η outside [0, 1], and η < δ. Clamps η above `max_tv` down to `max_tv`. In Python, `None` becomes `max_tv`.
* **How:** two normalizations: ε = ∞ becomes (0, η, η), since it says nothing beyond η. ε = 0 becomes (0, δ, δ), the only valid η when ε = 0.
* **Paper:**
  * **p. 3, Theorem 2 (first line):** the allowed range η ∈ [δ, δ + (1 − δ)(e^ε − 1)/(1 + e^ε)].
  * **p. 3, the sentence after Definition 4:** "η-TV can be rewritten as (0, η)-DP". This is why η ≥ δ.
  * The ε = ∞ and ε = 0 normalizations are not in the paper.

### `alpha(epsilon, delta, eta)` (Python)

* **Input:** a triple. **Output:** α ∈ [0, 1].
* **What:** the probability that the *dominating mechanism* (below) has zero privacy loss: α = 1 − (η − δ)(1 + e^ε)/((1 − δ)(e^ε − 1)). α = 0 means no TV information; α = 1 means η = δ.
* **How:** computed as 1 − β with β = (η − δ)/((1 − δ)·tanh(ε/2)). Writing it with tanh avoids the 0/0 form as ε → 0.
* **Paper:**
  * **p. 4, Theorem 2:** α is defined in the line just below Equation (5).
  * **p. 5, Section III-C, part 1) Dominating Mechanism:** for δ = 0, α is chosen so that Equation (7) has total variation η.

### `dominating_probs(epsilon, delta, eta)` (Python); `dominating_probs_up` (Rust, internal)

* **Input:** a triple.
* **Output:** `(p_plus, p_zero, p_minus)`: the probabilities that the privacy loss is +ε, 0 or −ε, given that it is finite.
* **What:** the per-step building block for composition (Theorem 2). The loss is +∞ with probability δ; otherwise it follows these three probabilities.
* **How:** p+ = β/(1 + e^(−ε)), p0 = 1 − β, p− = β·e^(−ε)/(1 + e^(−ε)). Rust rounds each one up, and uses only e^(−ε) for large ε so nothing overflows.
* **Paper:**
  * **p. 12, Appendix A, Equations (43)–(44):** take outcomes x = 1, 2, 3 of P₀ and divide by (1 − δ). This gives p+, p0 and p−.
  * **p. 5, Equation (7):** the same three numbers, for δ = 0.

### `dominating_mechanism(epsilon, delta, eta)` (Python)

* **Input:** a triple.
* **Output:** `(p0, p1)`, two probability lists over 5 outcomes.
* **What:** the worst-case mechanism whose privacy region is exactly the (ε, δ, η) region. P₀ is its output distribution when the record is in (database D₀), P₁ when it's out (D₁). The 5 outcomes have privacy losses +∞, +ε, 0, −ε, −∞.
* **How:** p0 = [δ, (1 − δ)p+, (1 − δ)p0, (1 − δ)p−, 0]. p1 is the mirror image.
* **Paper:**
  * **p. 12, Appendix A ("Proof for Approximate Differential Privacy"), Equations (43)–(44):** the two 5-outcome distributions, exactly as in the code.
  * **p. 5, Section III-C, part 1) Dominating Mechanism, Equation (7):** the 3-outcome version for δ = 0.
  * **p. 6, Section III-C, part 3) Converse:** why it is the worst case. Every (ε, δ, η) mechanism can be simulated from it (Blackwell's theorem).

### `region_vertices(epsilon, delta, eta)` (Python)

* **Input:** a triple.
* **Output:** a list of `(type_I, type_II)` corner points, sorted by type I.
* **What:** the corners of the region's tradeoff curve.
* **How:** runs the Neyman–Pearson test on the dominating mechanism: it accepts outcomes from largest loss to smallest and records the cumulative error pairs. It then keeps only the lowest type II at each type I (the "lower envelope"), which removes a dominated corner.
* **Paper:**
  * **p. 3, Figure 2:** the curve whose corners these are.
  * **p. 5, Section III-C, part 2):** the Neyman–Pearson argument ("tests of the form P̃₀/P̃₁ > T").

### `region_tradeoff(epsilon, delta, eta, t)` (Python)

* **Input:** a triple and a type I error t ∈ [0, 1].
* **Output:** f(t), the smallest achievable type II error.
* **How:** f(t) = max(0, 1 − δ − e^ε·t, (1 − δ − t)/e^ε, 1 − η − t).
* **Paper:** **p. 3, Corollary 1, Equations (2), (3) and (4)**, each solved for f. Equation (4) is the η constraint: the slope −1 line that "slices" the region in Figure 2.

### `region_delta(epsilon, delta, eta, eps_prime)` (Python and Rust)

* **Input:** a triple and ε′ ≥ 0.
* **Output:** δ(ε′), the exact privacy profile of the region.
* **What:** the smallest δ such that the mechanism is (ε′, δ)-DP given only (ε, δ, η). δ(0) = η.
* **How:** closed form. For ε′ < ε it is δ + (1 − δ)·p+·(1 − e^(ε′−ε)); for ε′ ≥ ε it is δ. It uses `expm1` for accuracy and rounds up.
* **Paper:**
  * **pp. 3–4, Theorem 2 with k = 1:** δ = 1 − (1 − δ)(1 − δ_j).
  * **p. 5, Equations (8)–(9):** the same thing as "max over A of P₀(A) − e^(ε′)·P₁(A)", applied to one step of the dominating mechanism.

### `region_delta_from_vertices(...)` (Python)

* **Input and output:** same as `region_delta`.
* **What:** the same quantity evaluated literally as max over corners of 1 − β_I − e^(ε′)·β_II. Used only to cross-check `region_delta`.
* **Paper:** **p. 5, Equation (8):** "for a slope −e^ε, find the largest shift 1 − δ such that the line is below the tradeoff curve".

### `WithTV<M>` measure: `dp.with_tv(measure)` (Rust); `tv.with_tv(measure)` (Python)

* **Input:** an inner privacy measure: `max_divergence()`, `approximate(max_divergence())` or `zero_concentrated_divergence()`.
* **Output:** a new measure whose distance is the pair `(inner distance, η)`. Examples: `((ε, δ), η)` for approximate DP, `(ε, η)` for pure DP, `(ρ, η)` for zCDP.
* **What:** the core type. A measurement with this output measure promises both its usual DP guarantee and η-TV.
* **How:**
  * In Rust it is `pub struct WithTV<PM>(pub PM)` with `Distance = (PM::Distance, f64)`, registered with the FFI type system.
  * Distances compare in product order: a guarantee is smaller only if both parts are smaller, and unrelated pairs raise an error, as OpenDP does for (ε, δ).
  * The Python `with_tv` uses the native measure when the library has it; otherwise it falls back to a user-defined divergence named `WithTV(<inner>)`.
* **Paper:**
  * **p. 3, Definition 3:** total variation of two distributions.
  * **p. 3, Definition 4, Equation (1):** a mechanism is η-TV.
  * **p. 3, Corollary 1:** the combined "(ε, δ)-DP and η-TV" guarantee.
  * Pairing η with zCDP is not in the paper.

### `inner_measure(measure)` (Python)

* **Input:** a `WithTV` measure. **Output:** the wrapped inner measure.
* **What:** the inverse of `with_tv`; raises if the measure isn't TV-aware.
* **Paper:** not in the paper (OpenDP plumbing).

### `TVInnerMeasure::tighten(d_out, eta)` (Rust trait, one implementation per inner measure)

* **Input:** an inner distance and η. **Output:** a tightened `(d_out, η)`.
* **What:** normalizes a guarantee using the facts each part implies about the other:
  * **Pure DP:** η ≤ tanh(ε/2).
  * **Approximate DP:** δ ≤ η, because η-TV implies (0, η)-DP; and η ≤ `max_tv(ε, δ)`.
  * **zCDP:** KL ≤ ρ, so η ≤ min(√(ρ/2) (Pinsker), √(1 − e^(−ρ)) (Bretagnolle–Huber)).
* **How:** every constructor that emits a `WithTV` distance passes it through this, so η is never looser than the inner guarantee already allows. One proof per implementation (3 `.tex` files).
* **Paper:**
  * **p. 3, Remark 1:** η is at most δ + (1 − δ)tanh(ε/2).
  * **p. 3, the sentence after Definition 4:** η-TV is (0, η)-DP, so δ ≤ η.
  * **p. 9, Equation (26) (corrected):** the pure-DP bound in the local-DP setting.
  * The zCDP rule is not in the paper. It uses Pinsker's inequality (named at the start of Section VI, p. 7) and Bretagnolle–Huber.

### `make_with_tv(measurement, tv_map)` (Python and Rust; Rust needs `honest-but-curious`)

* **Input:** any measurement, plus a function `d_in → η` that the caller promises bounds the TV.
* **Output:** the same measurement with output measure `WithTV(original)`. Its map returns `(original map(d_in), η)`.
* **What:** the general way to attach TV information to an existing mechanism.
* **How:** wraps the privacy map and calls `tighten`, which clamps η and lowers a δ above η down to η. It needs `honest-but-curious` because OpenDP can't check the user-supplied TV map.
* **Paper:**
  * **p. 3, Definition 4 and Corollary 1:** what the attached guarantee means.
  * The wrapper itself is OpenDP plumbing.

### `make_drop_tv(measurement)` (Python and Rust)

* **Input:** a `WithTV<M>` measurement. **Output:** the same measurement with measure `M`.
* **What:** forgets η, so the result works with code that doesn't know about TV.
* **How:** the new privacy map returns `map(d_in)[0]`.
* **Paper:** not in the paper. It is trivially sound: dropping a constraint only enlarges the region.

### `make_tv_to_profile(measurement)` (Python and Rust)

* **Input:** a `WithTV<MaxDivergence>` or `WithTV<Approximate<MaxDivergence>>` measurement.
* **Output:** a `SmoothedMaxDivergence` measurement whose map returns a `PrivacyProfile` (ε′ ↦ δ).
* **What:** converts (ε, δ, η) into its exact privacy profile. OpenDP's existing `make_fix_delta` then works on it unchanged, for example to get the best ε at a chosen δ.
* **How:** the map computes the triple, validates it with `check_triple`, and returns a profile that calls `region_delta`.
* **Paper:** **p. 3, Corollary 1 and Figure 2:** the region being converted. The conversion formula is `region_delta` (above).

---

## 2. η formulas for mechanisms

### Continuous formulas (Python, `_calculators.py`)

Exact for the idealized real-valued mechanisms. The accountant and DP-SGD use them.

| Function | Input | Output | Formula and notes | Paper |
| --- | --- | --- | --- | --- |
| `laplace_tv(scale, d_in=1)` | scale b, distance | η | 1 − e^(−d_in/2b). Uses `expm1`, rounded up. d_in = 0 gives 0; b = 0 gives 1. | **p. 7, Section VI-A (Laplace Mechanism):** d_TV = 1 − e^(−ε/2), with scale b = Δ/ε, just after Equation (15). Derivation: **p. 13, Appendix D**. Also the caption of **Figure 3, p. 4**. |
| `gaussian_tv(scale, d_in=1)` | σ, distance | η | 2Φ(d_in/2σ) − 1, computed as `gdp_tv(d_in/σ)`. | **p. 7, Section VI-B (Gaussian Mechanism), Equation (16).** Derivation: **p. 13, Appendix E**. |
| `gdp_tv(mu)` | μ | η | TV of μ-GDP: 2Φ(μ/2) − 1 = erf(μ/(2√2)). Uses `erf` directly, which avoids the cancellation in 2Φ − 1. | **p. 7, Section VI-D, Equation (18):** η = δ_μ(0). |
| `randomized_response_bool_tv(prob)` | prob ∈ [0.5, 1] | η | 2·prob − 1. In OpenDP, `prob` is the probability of reporting the true bit (I checked this, as the design asked). | **p. 5, Equation (7) with α = 0:** binary randomized response with ε = ln(prob/(1 − prob)). Its TV, (e^ε − 1)/(e^ε + 1), is the maximum from **p. 3, Remark 1**. |
| `randomized_response_tv(prob, num_categories)` | prob ∈ [1/k, 1], k ≥ 2 | η | prob − (1 − prob)/(k − 1). Inputs outside the category set get a uniform output, whose TV is smaller (prob − 1/k), so the formula still holds. | **p. 9, Equation (35):** M-ary randomized response, with prob = e^ε/(e^ε + M − 1). Its TV is the largest distance between two rows (**p. 8, Definition 7**). The paper doesn't write this TV out; it follows from Equation (35). |

### Discrete-sampler bounds (Python and Rust)

OpenDP's `make_laplace` and `make_gaussian` actually add *discrete* noise on a fine lattice. At odd lattice shifts the true TV is larger than the continuous formula (for a unit shift, tanh(1/2t) > 1 − e^(−1/2t)), so the continuous formula would under-report η. These bounds are used inside OpenDP.

**Paper:** not in the paper. The paper only treats continuous Laplace and Gaussian (p. 7, Sections VI-A and VI-B); these bounds replace those formulas for OpenDP's samplers. The proofs are in `NoisePrivacyMap_WithTV_for_ZExpFamily1.tex` (Laplace) and `NoisePrivacyMap_WithTV_for_ZExpFamily2.tex` (Gaussian).

#### `discrete_laplace_tv(scale, d_in=1, scalar=False)` (Python); `discrete_laplace_tv(scale, d_in)` (Rust, internal)

* **Input:** scale t and distance in lattice units (exact rationals).
* **Output:** η.
* **What:** a sound η for OpenDP's discrete Laplace.
* **How:** with m = ⌊d_in⌋:
  * `scalar=False` (the default, and what Rust uses) is valid for vectors under L1: 1 − e^(−x) with x = m/2t + m/8t². It comes from a per-coordinate bound and the coupling inequality 1 − Π(1 − TVᵢ), using ln cosh(u) ≤ u²/2.
  * `scalar=True` is the exact one-dimensional TV: 1 − c^(m/2) for even m, and 1 − 2c^((m+1)/2)/(1 + c) for odd m, with c = e^(−1/t).
  * For floats, OpenDP's lattice is 2^(−1074), so the vector bound equals the paper's Laplace formula (p. 7) to the last digit.

#### `discrete_gaussian_tv(scale, d_in=1)` (Python); built into the Rust Gaussian hook

* **Input:** σ and distance in lattice units.
* **Output:** η.
* **What:** a sound η for OpenDP's (multi-dimensional) discrete Gaussian under L2.
* **How:** OpenDP already proves KL ≤ ρ = d²/2σ² for this sampler (Canonne–Kamath–Steinke). From KL it takes min(√(ρ/2), √(1 − e^(−ρ)), 1): Pinsker's and Bretagnolle–Huber's inequalities. This is up to about 25% looser than Equation (16), but valid at every shift.

### Hooks on existing OpenDP constructors (Rust, used from Python)

#### `make_laplace(input_domain, input_metric, scale, k=None, MO="WithTV<MaxDivergence>")`

* **Input:** as before, plus the new output-measure option.
* **Output:** a Laplace measurement whose map returns `(ε, η)`.
* **How:** a new `NoisePrivacyMap<L1Distance<RBig>, WithTV<MaxDivergence>>` implementation for OpenDP's integer-noise core (`ZExpFamily<1>`). It reuses the existing ε map, computes η with `discrete_laplace_tv` in exact rational arithmetic, rounds up, and calls `tighten`. Float inputs reuse OpenDP's existing conversion to the lattice.
* **Paper:** **p. 7, Section VI-A (Laplace Mechanism)**, with the discrete correction above.

#### `make_gaussian(..., MO="WithTV<ZeroConcentratedDivergence>")`

* **Output:** a Gaussian measurement whose map returns `(ρ, η)`.
* **How:** a new implementation for `ZExpFamily<2>`: it gets ρ from the existing map, then lets `tighten` for zCDP compute η = min(√(ρ/2), √(1 − e^(−ρ))).
* **Paper:** **p. 7, Section VI-B (Gaussian Mechanism), Equation (16)**, replaced by the discrete bound above.

#### `make_randomized_response_bool_tv(prob, constant_time=False)` (Python and Rust)

* **Input:** prob ∈ [0.5, 1].
* **Output:** a measurement from `bool` to `bool` with measure `WithTV<MaxDivergence>`, whose map returns `(ln(prob/(1 − prob)), 2·prob − 1)`.
* **How:** builds OpenDP's existing `make_randomized_response_bool` and wraps it with `make_with_tv`, with η = 2·prob − 1 rounded up (0 when d_in = 0). It's a new constructor because the existing one isn't generic over the measure.
* **Paper:** **p. 5, Equation (7)** with α = 0, and **p. 3, Remark 1**.

#### `make_randomized_response_tv(categories, prob)` (Python and Rust)

* **Input:** a set of k categories and prob ∈ [1/k, 1].
* **Output:** a measurement from T to T with measure `WithTV<MaxDivergence>`.
* **How:** wraps `make_randomized_response`. η = prob − (1 − prob)/(k − 1), with the subtracted term rounded *down* so η rounds up.
* **Paper:** **p. 9, Equation (35)** (M-ary randomized response) and **p. 8, Definition 7**.

### Staircase mechanism

#### `make_staircase(input_domain, input_metric, epsilon, gamma, sensitivity=1.0)` (Python and Rust; Rust needs `contrib` + `idealized-numerics`)

* **Input:** a float atom domain with absolute distance, ε > 0, γ ∈ [0, 1], and sensitivity Δ > 0.
* **Output:** a measurement from `f64` to `f64` with measure `WithTV<MaxDivergence>`, whose map returns `(ε·⌈d_in/Δ⌉, η)`.
* **What:** adds staircase noise (Geng et al. 2015). Its privacy region is *exactly* the (ε, 0, η) region, which makes it the reference for the accountant's tightness tests.
* **How:** the noise density is a on [0, γΔ) and a·e^(−ε) on [γΔ, Δ). It decays by e^(−ε) every Δ and is symmetric.
  * **Sampling:** a random sign, a geometric number of whole periods, a Bernoulli choice of the high or low step, then a uniform position within the step.
  * **η:** the exact P(|X| < d_in/2), via `staircase_abs_cdf`.
  * **Feature gate:** it computes with real-valued floats, hence `idealized-numerics`.
  * **Python version:** samples with numpy (for simulation only).
* **Paper:**
  * **p. 7, Section VI-C (Staircase Mechanism):** the density f_γ, the height a(γ), and the TV formula with its two cases on γ.
  * **p. 13, Appendix F, part 1) Total Variation:** derivation of the TV formula.
  * **p. 13, Appendix F, part 2) Privacy Region:** proof that it exactly fills the (ε, 0, η) region.
  * The sampler is not in the paper; it is Algorithm 1 of Geng et al. (reference [32]).
  * The ε·⌈d_in/Δ⌉ rule for distances other than Δ is not in the paper (group privacy).

#### Staircase helpers (Python; `staircase_abs_cdf` also in Rust)

| Function | Input → Output | What it does / how | Paper |
| --- | --- | --- | --- |
| `staircase_a(epsilon, gamma)` | → a | The density height (1 − e^(−ε))/(2(γ + e^(−ε)(1 − γ))) for Δ = 1. | **p. 7, Section VI-C:** the definition of a(γ), right under the density f_γ. |
| `staircase_abs_cdf(epsilon, gamma, s)` | → P(\|X\| < s) | Exact CDF of the noise's absolute value. Whole periods contribute 1 − e^(−εi); the partial period integrates the two steps. | **p. 13, Appendix F, part 1):** TV is computed as this probability at s = 1/2. The general-s version is an extension. |
| `staircase_tv(epsilon, gamma, sensitivity=1, d_in=None)` | → η | Exact TV, P(\|X\| < d_in/2Δ), rounded up. At d_in = Δ it equals the paper's formula. | **p. 7, Section VI-C:** the TV formula (two cases on γ). Derivation: **p. 13, Appendix F, part 1)**. |
| `staircase_tv_paper(epsilon, gamma)` | → η | The paper's closed form, typed in as printed (two cases on γ). Used only to cross-check. | **p. 7, Section VI-C:** the same formula, with the γ-range typo fixed. |
| `staircase_gamma(epsilon, eta, branch="large")` | → γ | Inverse: the γ that gives a chosen η. The reachable η range is [(1 − e^(−ε))/2, tanh(ε/2)]. `branch` picks the solution with γ ≥ 1/2 or γ ≤ 1/2. | **p. 7, end of Section VI-C:** the example "γ = 0.0139, α ≈ 0.3" (used for Figure 4) is the "small" branch. The inverse itself is not in the paper. |
| `sample_staircase(epsilon, gamma, sensitivity=1, size=None, rng=None)` | → noise array | Numpy version of the sampler, for audits and simulation. Not a secure random generator. | Not in the paper (Geng et al., Algorithm 1). |

---

## 3. Subsampling (Proposition 1)

### `sampling_rate(sample_size, population_size)` (Python)

* **Input:** two integers, 1 ≤ m ≤ n. **Output:** p = m/n, rounded up.
* **Paper:** **p. 6, Section IV (Subsampling), first paragraph:** Sample_m chooses m of the n records uniformly at random. p = m/n is used in Proposition 1.

### `amplify_eta(eta, p)` (Python)

* **Input:** η and a rate p ∈ (0, 1]. **Output:** p·η, rounded up.
* **What:** the η rule alone. It holds for *any* mechanism under uniform sampling without replacement.
* **Paper:**
  * **p. 6, Section IV, the paragraph after Proposition 1:** "if M is η-TV, then M ∘ Sample_m is pη-TV".
  * Proof: **p. 12, Appendix C**.

### `amplify_tv(epsilon, delta, eta, p)` (Python); `amplify_triple` (Rust, internal)

* **Input:** a triple and p. **Output:** the amplified `TVParams`.
* **What:** (ε, δ, η) ↦ (ln(1 + p(e^ε − 1)), p·δ, p·η). It is tight in all three parameters at once.
* **How:** uses `log1p` and `expm1` for accuracy, with every step rounded up, and re-validates with `check_params`. p = 1 is the identity. Valid only for fixed-size sampling *without replacement* with change-one neighbors, not for Poisson sampling.
* **Paper:**
  * **p. 6, Proposition 1:** the formula. Its last sentence states that it is tight.
  * Proof: **p. 12, Appendix C ("Proof of Proposition 1")**.

### `group_privacy_tv(epsilon, delta, eta, group_size)` (Python; Rust internal)

* **Input:** an adjacent-pair triple and a distance d. **Output:** the triple for inputs d substitutions apart.
* **How:** (d·ε, δ·Σ_{j<d} e^(jε), d·η). Then δ is lowered to η and η is clamped.
* **Paper:** not in the paper.
  * The (ε, δ) part is standard group privacy.
  * The d·η part is the triangle inequality for total variation (p. 3, Definition 3).
  * It's needed because OpenDP evaluates the map at every distance, not only at neighbors.

### `dp.c.amplify_without_replacement(input_metric, output_measure, privacy_map, population_size, sample_size)` (Rust, existing function extended; `honest-but-curious`)

* **Input:** the existing arguments. The output measure can now be `with_tv(max_divergence())` or `with_tv(approximate(max_divergence()))`, and the privacy map returns `(d_out, η)`.
* **Output:** the population-level privacy map.
* **How:** a new `AmplifyWithoutReplacement` implementation for both `WithTV` measures. It evaluates the sample map at distance 1, applies `amplify_triple` with p = m/n, then `group_privacy_tv` for larger distances, then `tighten`.
* **Note:** this is the design's `make_population_amplification`, which this OpenDP version has renamed.
* **Paper:** **p. 6, Proposition 1**; proof on **p. 12, Appendix C**.

### `amplify_without_replacement_tv(privacy_map, population_size, sample_size)` (Python)

* **Input:** a sample-level map `d → ((ε, δ), η)` or `d → (ε, η)`, plus n and m.
* **Output:** the population-level map.
* **What and how:** the Python twin of the Rust version above, with the same steps.
* **Paper:** **p. 6, Proposition 1**; proof on **p. 12, Appendix C**.

---

## 4. Accountant (composition, Theorem 2)

### `TVAccountant(grid=None, max_support=2**14+1, method="auto")` (Python)

The main tool. Records many mechanisms and answers questions about their combined privacy.

* **Constructor inputs:**
  * `grid`: the spacing of the privacy-loss lattice. `None` chooses one automatically.
  * `max_support`: the size limit for the lattice when ε values don't share a common divisor.
  * `method`: `"auto"`, `"direct"`, `"fft"` or `"binomial"` (the computation engine).
* **How it works:**
  * **Model:** each mechanism is replaced by its dominating mechanism (loss +∞ with probability δᵢ, otherwise ±εᵢ or 0).
  * **Convolution:** the finite parts are convolved (added as random variables) on a lattice g·J, giving a law P for the total loss.
  * **Result:** δ(ε′) = 1 − Π(1 − δᵢ) + Π(1 − δᵢ)·Σ_{L>ε′} P(L)(1 − e^(ε′−L)). The paper's closed form (Equation (5)) is never used, because it overflows and cancels.
  * **Choosing the grid:** if all ε values are multiples of ε_min/q for some q ≤ 1000, that exact lattice is used, so nothing is rounded. Otherwise each ε is rounded *up* to a grid multiple, which keeps the bound valid. The condition n·g ≥ ε is checked in exact fractions.
  * **Engines** (`"auto"` picks one):
    * `direct`: exact convolution in log space, three points per step. Accurate in the far tails.
    * `fft`: for very many mechanisms. It tilts the distribution so that the part each query needs is computed accurately (a saddlepoint method), convolves by FFT, and adds a proven error bound.
    * `binomial`: for one triple repeated many times (auto when more than 256 steps and ε ≥ 1e-3). Exact, using a mixture of binomial distributions and scipy's binomial tail functions.
  * The engine is built on first query and cached; adding a mechanism resets it.
* **Paper:**
  * **pp. 3–4, Theorem 2 (the main result):** δ = 1 − (1 − δ)^k(1 − δ_j), with δ_j from Equation (5). The accountant computes the same quantity without using Equation (5).
  * **p. 5, Section III-C, part 2) Composed Dominating Mechanism, Equations (8)–(10):** where the formula comes from: compose the dominating mechanism and apply Neyman–Pearson.
  * **p. 12, Appendix A, the "p₁ + p₂" paragraph:** the split into the 1 − Π(1 − δᵢ) part ("an output 0 appears", i.e. the +∞-loss outcome) and the finite part.
  * **p. 6, Section III-C, part 3) Converse:** why composing the dominating mechanism is the worst case.
  * Not in the paper:
    * Theorem 2 is stated for k copies of *one* triple. Mixing different (εᵢ, δᵢ, ηᵢ) applies the same argument from part 3) mechanism by mechanism.
    * The lattice rounding.
    * The three engines (numerical methods).

**Methods**

| Method | Input | Output | What it does / how | Paper |
| --- | --- | --- | --- | --- |
| `add(epsilon, delta=0, eta=None, count=1)` | triple and a repeat count | the accountant (for chaining) | Records `count` copies. `eta=None` means "no TV information". Validated with `check_params`; identical triples are grouped. | **p. 3, Theorem 2:** `count` is k. With η at its maximum, α = 0 and the result reduces to **p. 4, Equation (6)** (Kairouz et al.). |
| `extend(triples)` | iterable of triples | the accountant | Calls `add` once per triple. | – |
| `delta(epsilon)` | ε′ (number or array) | δ(ε′) | The composed privacy profile, rounded up. | **pp. 3–4, Theorem 2:** 1 − (1 − δ)^k(1 − δ_j) at ε′ = jε. Here it is evaluated at any ε′, not just multiples of ε. |
| `tv()` | – | η of the composition | Equals `delta(0)`. Bounds any membership-inference attack on the whole composition. | **p. 3, Theorem 2:** "d_TV = 1 − (1 − δ)^k(1 − δ₀)". Membership-inference meaning: **p. 4, Section III-B, part 1)**. With η = δ it reproduces the Bayes-security rule 1 − (1 − δ)^k (**p. 5, top**). |
| `epsilon(delta)` | target δ | smallest ε with δ(ε) ≤ target | Bisection (64 rounds) on `delta`, returning the upper end. Returns ∞ if the +∞-loss mass alone exceeds the target. | Not in the paper (it inverts Theorem 2). |
| `tradeoff_curve()` | – | arrays `(type_I, type_II)` | Corners of the composed tradeoff curve: a Neyman–Pearson sweep over the composed loss law, keeping the lower envelope. | **p. 4, Figure 4** (k = 1 and k = 5). Method: **p. 5, part 2)**. |
| `tradeoff(t)` | type I t | type II f(t) | Linear interpolation of `tradeoff_curve()`. | **p. 2, Definition 2** (ROC curve), applied to the composition. |
| `profile()` | – | callable ε → δ | Convenience wrapper around `delta`. | – |
| `steps`, `grid` | – | int, float | Number of mechanisms; the lattice spacing used. | – |

### `compose_tv(triples, **kwargs)` (Python)

* **Input:** triples, plus any `TVAccountant` constructor options. **Output:** a filled `TVAccountant`.
* **Paper:** **pp. 3–4, Theorem 2** (see `TVAccountant`).

### `kairouz_delta(epsilon, delta, k, eps_prime)` (Python)

* **Input:** one (ε, δ) pair, a count k and ε′. **Output:** δ(ε′) without TV information.
* **What:** the optimal (ε, δ)-only composition (Kairouz et al.), used as the baseline the TV-aware result must beat.
* **How:** a `TVAccountant` with `eta=None`.
* **Paper:** **p. 4, Section III-A (Comparison), Equation (6)**. It's the green line in **Figure 4, p. 4**.

### `TVComposition::new(triples, max_support)`, `.delta(eps_prime)`, `.tv()` (Rust)

* **Input:** a list of `(ε, δ, η)` and a lattice size limit. **Output:** a composition object you can query for δ(ε′) and η.
* **What:** the Rust accountant behind `make_tv_composition` and `make_composition`.
* **How:**
  * It uses the same model and grid rule as the Python version (`choose_grid`) and the direct log-space engine only.
  * Every lattice cell is computed with upward rounding (`log_add_exp_up`, `inf_*`). Π(1 − δᵢ) uses `ln_1p` and `exp_m1` to avoid cancellation.
  * It refuses compositions larger than 2·10⁹ cell updates.
  * The rounding makes it slower than Python, especially in debug builds. Proof: `TVComposition.tex`.
* **Paper:** same as `TVAccountant`: **pp. 3–4, Theorem 2**; **p. 5, Equations (8)–(10)**; **p. 12, Appendix A**.

### `make_tv_composition(measurements)` (Python and Rust)

* **Input:** a list of measurements, all with the same input domain and metric, and measure `WithTV<MaxDivergence>` or `WithTV<Approximate<MaxDivergence>>`.
* **Output:** one `SmoothedMaxDivergence` measurement. It returns a list of all outputs, and its map returns the composed `PrivacyProfile`.
* **How:** runs OpenDP's `make_composition` for the function. The privacy map evaluates each part at d_in, collects the triples and builds a `TVComposition`. Rust uses the native accountant; Python uses `TVAccountant` (extra keyword arguments are passed to it).
* **Paper:**
  * **pp. 3–4, Theorem 2.**
  * **p. 3, Section III, the bulleted "k-fold experiment":** each query may depend on earlier outputs, but each must be (ε, δ)-DP and η-TV with parameters fixed in advance. That matches what this function accepts.

### `make_composition` with `WithTV` inputs (Rust; existing function extended)

* **Input:** a list of `WithTV` measurements. **Output:** a `WithTV` measurement whose map returns `((ε_total, δ_total), η_total)`.
* **How:** new `CompositionMeasure` implementations for both `WithTV` measures:
  * ε and δ use basic composition (sums); η uses Theorem 2 via `TVComposition::tv()`; then `tighten`.
  * Adaptive and non-adaptive compositions are allowed. Fully adaptive ones (privacy filters and odometers) raise an error, as the design said.
* **Paper:**
  * **p. 3, Theorem 2:** η is "d_TV = 1 − (1 − δ)^k(1 − δ₀)".
  * **p. 3, Section III, the k-fold experiment:** the adaptivity limits.
  * Basic composition for (ε, δ) is standard and not from this paper.

### `dp.c.tv_composition_delta(epsilons, deltas, etas, epsilon)` (Rust, for cross-checks)

* **Input:** three equal-length lists and one ε′. **Output:** float δ(ε′).
* **What:** direct access to the Rust accountant, used by the golden-corpus test to compare Rust against Python.
* **Paper:** **pp. 3–4, Theorem 2** (same as `TVComposition`).

---

## 5. Local-DP tools (Section VII)

### `rr_erasure_probs(epsilon, eta)` (Python)

* **Input:** ε > 0 finite and η ∈ [0, tanh(ε/2)].
* **Output:** `(truth, flip, erase)` probabilities.
* **What:** randomized response with erasure: report the true bit with probability η·e^ε/(e^ε − 1), flip it with η/(e^ε − 1), erase otherwise.
* **Paper:**
  * **p. 9, Equation (28):** the 2×3 table of P₀* and P₁* gives these three numbers.
  * **p. 9, Equation (29):** the channel Q*_{ε,η} built from them, which the paper calls the "dominating mechanism" for local DP.

### `rr_erasure_channel(epsilon, eta)` (Python)

* **Output:** a 2×3 matrix. Rows are the inputs (False, True); columns are the outputs (False, True, erased).
* **Paper:** **p. 9, Equations (28)–(29):** the same matrix.

### `make_randomized_response_erasure(epsilon, eta)` (Python and Rust)

* **Input:** ε and η as above.
* **Output:** a measurement from `bool` to `Option<bool>` (`None` means erased) with measure `WithTV<MaxDivergence>`. Its map returns `(ε, η)`.
* **How:** Rust samples in two steps. First "keep" with probability q = η/tanh(ε/2), otherwise erase. Then "truthful" with probability p = 1/(1 + e^(−ε)). This gives exactly Q*. The map reports the parameters of the channel actually sampled (after float rounding), rounded up. Python uses `secrets.SystemRandom`.
* **Paper:** **p. 9, Equations (28)–(29).** The two-step sampler is not in the paper; it produces exactly the Equation (28) probabilities.

### `binary_erasure_mechanism(p0, p1, epsilon, eta)` (Python)

* **Input:** two distributions on a finite alphabet, plus ε and η.
* **Output:** an |X|×3 channel matrix.
* **What:** maps each symbol x to the bit 1{P₁(x) > P₀(x)}, then applies randomized response with erasure. It maximizes the output TV, which equals η·TV(P₀, P₁).
* **Paper:**
  * **p. 9, Proposition 2:** Equation (30) is the maximum output TV, and Equation (31) the channel Q^(be).
  * Proof: **p. 13, Appendix G**.

### `sample_rr_erasure(x, epsilon, eta, rng=None)` (Python)

* **Input:** an array of booleans. **Output:** an object array of True, False or None.
* **What:** a numpy sampler for simulations and audits.
* **Paper:** samples **p. 9, Equation (29)**.

### `make_erasure(measurement, alpha)` (Python and Rust)

* **Input:** a `WithTV<MaxDivergence>` or `WithTV<Approximate<MaxDivergence>>` measurement, and α ∈ [0, 1].
* **Output:** the same measurement, except its output is `None` with probability α (Rust output type `Option<TO>`).
* **What:** (ε, δ, η) ↦ (ε, (1 − α)δ, (1 − α)η). On an ε-LDP mechanism, this turns it into ε-LDP with (1 − α)·tanh(ε/2)-TV.
* **How:** erasing keeps every likelihood ratio and shrinks every probability gap by (1 − α). Rust samples the erasure with OpenDP's exact Bernoulli sampler and rounds (1 − α) up.
* **Paper:**
  * **p. 10, Section VII-E, the paragraph right after Theorem 7:** "composing Q with an erasure channel W with parameter λ yields a channel in Q_{ε,(1−λ)(e^ε−1)/(e^ε+1)}". Details: **p. 14, Appendix H**.
  * **p. 7, top (end of Section V):** "one can always reduce the total variation of a mechanism by a factor (1 − λ) by passing its output through an erasure channel".
  * The (1 − α)δ part for approximate DP is not in the paper; it follows the same argument.

### `erase_params(epsilon, delta, eta, alpha)` (Python)

* **Input:** a triple and α. **Output:** `TVParams`.
* **What:** the parameter rule of `make_erasure` on its own.
* **Paper:** same as `make_erasure`: **p. 10, after Theorem 7**; **p. 14, Appendix H**.

### `erasure_channel(channel, alpha)` (Python)

* **Input:** a channel matrix and α. **Output:** the matrix with an extra "erased" column.
* **What:** the matrix form of erasure, used to check the rule above exactly.
* **Paper:** the erasure channel W: **p. 10, after Theorem 7**, and **p. 14, Appendix H**.

### Utility bounds (`opendp.accuracy` in Rust and the Python prototype)

These bound how much statistical information survives an ε-LDP channel with η-TV. Q_{ε,η}, the set of such channels, is defined on **p. 9, Equation (27)**.

| Function | Input | Output | Formula and how | Paper |
| --- | --- | --- | --- | --- |
| `ldp_kl_contraction(epsilon, eta)` (Python and Rust) | ε, η | coefficient ∈ [0, 1] | η·(e^ε − 1)/(e^ε + 1) = η·tanh(ε/2): the largest factor by which the channel can shrink KL divergence. Rounded up. | **p. 9, Section VII-C, Theorem 5, Equation (33).** The η-at-maximum case is Equation (34), just below. The proof's Le Cam step (**p. 10, Equations (38)–(39)**, supremum at λ = 1/2) is also checked in the tests. |
| `ldp_chi2_bound(epsilon, eta, tv_in)` (Python and Rust) | ε, η, input TV | bound | χ²(M₀‖M₁) ≤ 4η(e^ε − 1)(e^(−ε) + 1)·tv_in². Requires η ≤ (e^ε − 1)/(e^ε + 1). | **p. 10, Section VII-D, Theorem 6, Equation (40).** The theorem's condition on η prints the ratio upside down; the code uses the corrected one. |
| `ldp_max_f_divergence(epsilon, eta, f)` (Python only) | ε, η, a convex function f with f(1) = 0 | bound | η(f(e^ε) + e^ε·f(e^(−ε)))/(e^ε − 1): the largest f-divergence between the channel's outputs. Python only, because it takes an arbitrary function. Uses D_f = E_{P₁}[f(dP₀/dP₁)]. | **p. 9, Theorem 4, Equation (32)**; attained by the channel of Equation (28). The f-divergence is defined on **p. 8, Equation (20)** (with the typo fixed). |

### Channel diagnostics (Python, used by tests)

| Function | Input → Output | What it does | Paper |
| --- | --- | --- | --- |
| `channel_ldp_epsilon(channel)` | matrix → ε | The exact LDP ε of a channel: the largest log ratio within any output column. | **p. 8, Definition 6, Equation (24)** (ε-LDP). |
| `channel_tv(channel)` | matrix → η | The largest TV between two rows (Dobrushin coefficient). | **p. 8, Definition 7, Equation (25)** (η-TV locally; the text right after it names the Dobrushin coefficient). |

---

## 6. DP-SGD accounting (Section VI-D)

Accounting only; there's no trainer, as the design specified.

### `gdp_delta(mu, epsilon)` (Python)

* **Input:** μ and ε. **Output:** δ(ε) of a μ-GDP mechanism.
* **What:** Φ(−ε/μ + μ/2) − e^ε·Φ(−ε/μ − μ/2).
* **How:** computed in log space with `log_phi`, so large ε neither overflows nor cancels to a negative number. Rounded up.
* **Paper:** **p. 7, Section VI-D, Equation (17)**, quoted from Dong et al. (reference [5], Corollary 2.13).

### `dpsgd_tv_profile(noise_multiplier, sample_rate, steps, eps_grid=None, sensitivity=1.0, use_tv=True)` (Python)

* **Input:**
  * σ, the noise multiplier.
  * p, the sampling rate (batch size / dataset size).
  * the number of steps.
  * a grid of ε values (default 0 to 10 in steps of 0.1).
  * `sensitivity`: how many clipping norms one record can move the gradient sum.
  * `use_tv=False` gives the (ε, δ)-only comparison.
* **Output:** a `DPSGDProfile`.
* **How:** four steps:
  1. Each step is μ-GDP with μ = sensitivity/σ. At each grid ε it is (ε, `gdp_delta`(μ, ε), `gdp_tv`(μ)).
  2. Amplify each triple with `amplify_tv` at rate p.
  3. Compose `steps` copies in one `TVAccountant` per grid point.
  4. The profile is the minimum δ across these accountants at each ε′.
* **Caveats:**
  * The default sensitivity of 1 holds when a neighbor replaces a record with a "null" record. Use 2 for arbitrary swaps.
  * Poisson sampling, the Opacus default, is not covered.
* **Paper:** all in **p. 7, Section VI-D (Differentially Private Stochastic Gradient Descent)**, continuing on p. 8:
  * The setup: uniform subsample of size m, each step (1/1.3)-GDP (first two paragraphs).
  * Step 1: Equations (17)–(18).
  * Step 2: Proposition 1 (p. 6).
  * Step 3: Theorem 2 (pp. 3–4).
  * Step 4: "we consider the intersection of all such regions" (top of p. 8).
  * The result is **Figure 5, p. 8** (n = 60,000, batch 256, 15 epochs). The test `test_paper_setup_beats_kairouz` reproduces this comparison for ε ∈ [0.5, 3.4].
  * The `sensitivity` option is not in the paper.

### `DPSGDProfile` (Python)

| Method | Input → Output | What it does | Paper |
| --- | --- | --- | --- |
| `delta(epsilon)` | ε′ (number or array) → δ | The minimum over the per-grid-point accountants. Each one is a valid bound, so their minimum is too. | **p. 8, top:** "the intersection of all such regions"; **Figure 5**. |
| `epsilon(delta)` | δ → ε | The minimum of each accountant's ε. Skips accountants that can't beat the best answer so far. | Not in the paper (inverse of the above). |
| `tv()` | → η | The minimum composed TV: the membership-inference bound for the whole training run. | **p. 3, Theorem 2** (d_TV); meaning: **p. 4, Section III-B, part 1)**. |
| `privacy_profile()` | → OpenDP `PrivacyProfile` | Wraps `delta` with `dp.new_privacy_profile`; needs the compiled library. | – |

### `OpacusTVAccountant(eps_grid=None)` (Python)

The design's Opacus plug-in: it has the same interface as Opacus's privacy accountants. **Paper:** the adapter itself is not in the paper; the accounting is p. 7, Section VI-D, as above.

| Method | Input → Output | What it does / how |
| --- | --- | --- |
| `step(noise_multiplier=..., sample_rate=...)` | → None | Records one training step. Consecutive identical steps are merged into one entry with a count. |
| `get_epsilon(delta)` | δ → ε | With one phase, calls `dpsgd_tv_profile(...).epsilon(delta)`. With mixed phases (σ or p changing), it composes every phase in one accountant per grid point. |
| `get_tv()` | → η | The membership-inference bound for the recorded history. |
| `len(acct)` | → int | Number of recorded steps. |

---

## 7. Build order: prototype, Rust port, bindings, notebook

This section is about software structure. **None of it comes from the paper**, apart from the functions it points back to.

### Python prototype

All of the above in `opendp.extras.tv` (the design said `extrinsics`, which this OpenDP version has renamed `extras`). The `make_*` functions in `_opendp.py` are built from OpenDP's user-defined measurements, so they run on any OpenDP build. When the Rust port is present they use the native `WithTV` measure, so prototype and native measurements can be combined.

Internal helpers (in `_opendp.py`):

* **`_tighten`:** Python's version of Rust's `tighten` (p. 3, Remark 1).
* **`_triple`:** reads a `WithTV` distance as (ε, δ, η).
* **`_lattice`:** mirrors OpenDP's float-to-lattice conversion, so `make_laplace_tv` and `make_gaussian_tv` compute η in the same units as the sampler.

Three of these functions are not described above:

* **`make_laplace_tv(input_domain, input_metric, scale, k=None)`:** `make_laplace` plus `make_with_tv` with `discrete_laplace_tv` (p. 7, Section VI-A, discrete version).
* **`make_gaussian_tv(..., scale, k=None)`:** the same idea, with `discrete_gaussian_tv` (p. 7, Section VI-B, discrete version).
* **`with_tv`, `inner_measure`:** see section 1.

### Rust port: plumbing

* **Feature gates:** everything is behind the `contrib` feature. `make_with_tv` and `amplify_without_replacement` also need `honest-but-curious`, and `make_staircase` needs `idealized-numerics`.
* **Proofs:** every constructor and trait implementation is marked `#[proven]` and has a LaTeX proof next to it. There are 13 `.tex` files; `make_with_tv.tex` has one section per cast (`make_with_tv`, `make_drop_tv`, `make_tv_to_profile`, `make_tv_composition`, `make_erasure`). The proofs cite the paper results listed above.
* **Generated bindings:** `#[bootstrap]` annotations generate the Python (and R) wrappers.
* **FFI type support:**
  * The three `WithTV` measure types are registered in `rust/src/ffi/util.rs`.
  * The distance type `((f64, f64), f64)` gained conversions in both directions (`raw_to_nested_f64_tuple` and `nested_f64_tuple_to_raw` in Rust, `_is_nested_f64_tuple` in `python/src/opendp/_convert.py`).
  * It also gained cloning and comparison (product order), so `m.check(d_in, ((ε, δ), η))` works.
* **Existing OpenDP code touched:** 24 existing Rust test call sites had to name the output measure, because `make_laplace` and `make_gaussian` now have two possible output measures each. Python callers are unaffected.

### Tutorial notebook

`docs/source/api/user-guide/combinators/tv-aware-accounting.ipynb`, linked from the user-guide index. Its stored outputs come from a real run. Its sections, with the paper pages they follow:

* the `WithTV` measure (p. 3);
* composition compared with Kairouz et al. (p. 4, Section III-A and Figure 4);
* subsampling (p. 6, Proposition 1);
* DP-SGD accounting (pp. 7–8, Section VI-D and Figure 5);
* local DP (pp. 8–10, Section VII).

### Test helpers (not part of the library)

`python/test/extras/tv/` contains:

* **`tv_oracles.py`:** independent reference implementations in 100-digit `mpmath`:
  * brute-force enumeration straight from Definition 1 (p. 2);
  * Equation (5) (p. 4) and Kairouz et al.'s Equation (6) (p. 4);
  * GDP (Equation (17), p. 7);
  * randomized response;
  * staircase loss masses (p. 13, Appendix F).
* **`tv_exact.py`:** exact composed profiles for real mechanisms, used as ground truth.
* **`make_tv_golden.py`:** writes the 1,000-case `tv_golden.json` used by the Python–Rust comparison.
* **`tools/tv_mutation_check.py`:** plants the design's five bugs and checks that the tests catch each one.

---

## Paper-to-code index

To go the other way: from a result in the paper to the code that implements or checks it.

| Page | Paper item | Implemented by | Checked by (tests) |
| --- | --- | --- | --- |
| 2 | Definition 1 (DP), Definition 2 (ROC), Theorem 1 | `region_tradeoff` (first two terms), `kairouz_delta` | brute-force oracle in `tv_oracles.py` |
| 3 | Definition 3, Definition 4, Equation (1) (TV of a mechanism) | `WithTV`, `with_tv`, `make_with_tv` | `test_tv_opendp.py` |
| 3 | Remark 1 (largest η) | `max_tv`, `check_params`, `tighten` | `test_tv_region.py::test_max_tv`, `test_eta_above_max_is_clamped` |
| 3 | Corollary 1, Equations (2)–(4), Figure 2 (the (ε, δ, η) region) | `region_tradeoff`, `region_vertices`, `region_delta`, `make_tv_to_profile` | `test_tv_region.py` |
| 3–4 | Theorem 2, Equation (5), α | `TVAccountant`, `TVComposition`, `make_tv_composition`, `make_composition`, `alpha` | `test_tv_accountant.py` (oracles, soundness, tightness), `test_tv_properties.py`, `test_tv_golden.py` |
| 4 | Section III-A, Equation (6) (Kairouz et al.) | `kairouz_delta`, `TVAccountant.add(..., eta=None)` | `test_alpha_zero_reproduces_kairouz`, `test_never_worse_and_strictly_better_than_kairouz` |
| 4 | Figure 3 (Laplace region) | `laplace_tv`, `region_tradeoff` | `test_fig3_laplace_region_contains_exact_tradeoff` |
| 4 | Figure 4 (ε = 1, δ = 0, α = 0.3, k = 1 and 5) | `TVAccountant.tradeoff_curve` | `test_fig4_dominating_tradeoff_improves` |
| 4–5 | Section III-B, part 1) (membership inference, Bayes security) | `TVAccountant.tv`, `DPSGDProfile.tv` | `test_eta_equal_delta_is_bayes_security`, `test_membership_inference_advantage_below_eta` (audit) |
| 5 | Section III-C, part 1), Equation (7) (dominating mechanism, δ = 0) | `dominating_mechanism`, `dominating_probs` | `test_dominating_mechanism_has_the_right_parameters` |
| 5 | Section III-C, part 2), Equations (8)–(10) (composed dominating mechanism) | the accountant's engines | `test_brute_force_matches_closed_form` |
| 6 | Section III-C, part 3) (converse) | justifies using the dominating mechanism | – |
| 6 | Proposition 1 (proof: Appendix C, p. 12) | `amplify_tv`, `amplify_eta`, `amplify_without_replacement` (Rust), `amplify_without_replacement_tv` | `test_subsampling_identity_and_formula`, `test_subsampled_dominating_mechanism_is_tight`, `test_subsampling_real_samples` (audit) |
| 6 | Theorem 3 (asymptotic CLT) | not implemented (the design didn't ask for it) | – |
| 7 | Section VI-A (Laplace; derivation: Appendix D, p. 13) | `laplace_tv`; `discrete_laplace_tv` / `make_laplace(MO=WithTV)` for OpenDP's sampler | `test_laplace_tv_matches_integration`, `test_laplace_tv_audit` |
| 7 | Section VI-B, Equation (16) (Gaussian; derivation: Appendix E, p. 13) | `gaussian_tv`; `discrete_gaussian_tv` / `make_gaussian(MO=WithTV)` | `test_gaussian_tv_matches_integration`, `test_gaussian_tv_audit` |
| 7 | Section VI-C (staircase; Appendix F, p. 13) | `make_staircase`, `staircase_tv`, `staircase_tv_paper`, `staircase_gamma` | `test_staircase_tv_matches_paper_and_integration`, `test_soundness_and_tightness_staircase`, `test_staircase_loss_equals_dominating_mechanism` |
| 7–8 | Section VI-D, Equations (17)–(18), Figure 5 (DP-SGD) | `gdp_delta`, `gdp_tv`, `dpsgd_tv_profile`, `OpacusTVAccountant` | `test_tv_dpsgd.py` |
| 8 | Definition 6, Definition 7, Equations (24)–(25) (LDP, local TV) | `channel_ldp_epsilon`, `channel_tv` | `test_tv_local.py` |
| 9 | Equation (26) (TV of an ε-LDP channel, corrected) | `tighten` for pure DP, `ldp_*` input checks | `test_tv_local.py` |
| 9 | Equations (27)–(29) (Q_{ε,η}, P₀*, P₁*, Q*) | `rr_erasure_probs`, `rr_erasure_channel`, `make_randomized_response_erasure`, `sample_rr_erasure` | `test_rr_erasure_probabilities`, `test_rr_erasure_sampler_frequencies` (audit) |
| 9 | Proposition 2, Equations (30)–(31) (proof: Appendix G, p. 13) | `binary_erasure_mechanism` | `test_proposition_2` |
| 9 | Theorem 4, Equation (32) | `ldp_max_f_divergence` | `test_theorem_4_bound_and_attainment` |
| 9–10 | Theorem 5, Equations (33)–(34); Le Cam, Equations (38)–(39) | `ldp_kl_contraction` | `test_theorem_5_kl_contraction` |
| 9 | Equation (35) (M-ary randomized response) | `randomized_response_tv`, `make_randomized_response_tv` | `test_randomized_response_kary_including_non_members` |
| 10 | Theorem 6, Equation (40) | `ldp_chi2_bound` | `test_theorem_6_chi2` |
| 10 | Theorem 7, Equation (42) (proof: Appendix H, p. 14) | `make_erasure`, `erase_params`, `erasure_channel` | `test_theorem_7_erasure_converts_ldp`, `test_erasure_params` |
| 12 | Appendix A, Equations (43)–(44) (dominating mechanism with δ > 0) | `dominating_mechanism`, `dominating_probs` | `test_dominating_mechanism_has_the_right_parameters` |
