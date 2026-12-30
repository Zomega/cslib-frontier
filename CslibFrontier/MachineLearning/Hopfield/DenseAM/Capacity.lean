/-
Copyright (c) 2026 Google LLC. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Will Oursler
-/

module
-- upstream: candidate

public import CslibFrontier.Init
public import CslibFrontier.MachineLearning.Hopfield.DenseAM.Dynamics
public import Mathlib.Algebra.BigOperators.Expect
public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.Convex.Function
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.InformationTheory.Hamming
import CslibFrontier.Foundations.Data.BitString.Sign.BigOperators
import CslibFrontier.Foundations.Data.Finset.Expect
import CslibFrontier.Probability.BitString.Rademacher
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Exponential storage capacity of dense associative memory (Demircigil et al. 2017)

Formalizes Theorem 1.3 and Remarks 1.4–1.5 of Demircigil, Heusel, Löwe, Upgang, and Vermet
[Demircigil2017] for the exponential-interaction Krotov–Hopfield dense associative memory
(`F = Real.exp`):

* **Rademacher Cramér rate function (`rademacherRate`):**
  `I(x) = ((1 + x) * log (1 + x) + (1 - x) * log (1 - x)) / 2` on `[-1, 1]`, with continuity,
  convexity, strict monotonicity on `[0, 1]`, exact Cramér–Chernoff upper tail
  `expect_sum_signVal_ge_le` (`ℙ(∑_j signVal (ε_j) ≥ N x) ≤ exp (-N I(x))`), and the variational
  inequality `sub_rademacherRate_le` (`x - I(x) ≤ s - I(s) / 2` for `0 ≤ x ≤ s ≤ 1`).
* **Exponential storage capacity (`demircigil_exp_uniform_bound`,
  `demircigil_exp_recovery_tendsto_zero`, `demircigil_exp_all_stability_tendsto_zero`):**
  for any corruption radius `ρ ∈ [0, 1/2)`, `0 < α < I(1 - 2 ρ) / 2`, and
  `M(N) ≤ exp (α N) + 1` eventually (covering `⌊exp (α N)⌋₊ + 1`), all `M(N)` corrupted probes
  within Hamming radius `ρ N` (depending only on the target pattern `ξ μ`) are simultaneously
  recovered in one synchronous step `denseUpdate Real.exp` with probability tending to `1` as
  `N → ∞`. At `ρ = 0` (`α < log 2 / 2`), all `M(N)` patterns are simultaneously fixed points.

## Main definitions

* `Cslib.MachineLearning.Hopfield.DenseAM.rademacherRate`: Rademacher Cramér rate function.

## Main results

* `Cslib.MachineLearning.Hopfield.DenseAM.expect_sum_signVal_ge_le`: exact Cramér–Chernoff
  upper tail for a fair Rademacher sum.
* `Cslib.MachineLearning.Hopfield.DenseAM.sub_rademacherRate_le`: variational bound
  `x - I(x) ≤ s - I(s) / 2` for `0 ≤ x ≤ s ≤ 1`.
* `Cslib.MachineLearning.Hopfield.DenseAM.demircigil_exp_uniform_bound`: uniform vanishing bound
  over all pattern counts `M ≤ exp (α N) + 1` and all corruption maps within Hamming radius `ρ N`.
* `Cslib.MachineLearning.Hopfield.DenseAM.demircigil_exp_recovery_tendsto_zero`: simultaneous
  one-step recovery of exponentially many patterns ([Demircigil2017], Theorem 1.3).
* `Cslib.MachineLearning.Hopfield.DenseAM.demircigil_exp_all_stability_tendsto_zero`: simultaneous
  fixed-point stability of `exp (α N)` patterns for `α < log 2 / 2` ([Demircigil2017], Remark 1.4).

## References

* [M. Demircigil, J. Heusel, M. Löwe, S. Upgang, and F. Vermet, *On a model of associative memory
  with huge storage capacity*][Demircigil2017], J. Stat. Phys. 168 (2017), 288–299.
-/

public noncomputable section

namespace Cslib.MachineLearning.Hopfield.DenseAM

open Cslib.BitString Cslib.MachineLearning.Hopfield.Classical Filter Set
open scoped BigOperators Topology

/-! ### Rademacher Cramér rate function -/

/-- Cramér rate function of a fair `±1` Rademacher random variable ([Demircigil2017],
Theorem 1.3): `I(x) = ((1 + x) * log (1 + x) + (1 - x) * log (1 - x)) / 2`. -/
def rademacherRate (x : ℝ) : ℝ :=
  ((1 + x) * Real.log (1 + x) + (1 - x) * Real.log (1 - x)) / 2

/-- Defining formula for `rademacherRate`. -/
theorem rademacherRate_def (x : ℝ) :
    rademacherRate x = ((1 + x) * Real.log (1 + x) + (1 - x) * Real.log (1 - x)) / 2 := by
  rw [rademacherRate]

/-- `rademacherRate 0 = 0`. -/
@[simp] theorem rademacherRate_zero : rademacherRate 0 = 0 := by
  simp [rademacherRate_def]

/-- `rademacherRate 1 = log 2`. -/
@[simp] theorem rademacherRate_one : rademacherRate 1 = Real.log 2 := by
  norm_num [rademacherRate_def]

/-- `rademacherRate` is even. -/
theorem rademacherRate_neg (x : ℝ) : rademacherRate (-x) = rademacherRate x := by
  rw [rademacherRate_def, rademacherRate_def, sub_neg_eq_add, ← sub_eq_add_neg]
  ring

/-- `rademacherRate` is continuous on `ℝ`. -/
theorem continuous_rademacherRate : Continuous rademacherRate := by
  have hfun : rademacherRate = fun x =>
      ((1 + x) * Real.log (1 + x) + (1 - x) * Real.log (1 - x)) / 2 :=
    funext rademacherRate_def
  rw [hfun]
  exact ((Real.continuous_mul_log.comp (continuous_const.add continuous_id)).add
    (Real.continuous_mul_log.comp (continuous_const.sub continuous_id))).div_const 2

/-- Derivative of `rademacherRate` on `(-1, 1)` is `(log (1 + x) - log (1 - x)) / 2`. -/
theorem hasDerivAt_rademacherRate {x : ℝ} (hx : x ∈ Ioo (-1 : ℝ) 1) :
    HasDerivAt rademacherRate ((Real.log (1 + x) - Real.log (1 - x)) / 2) x := by
  have hp : 1 + x ≠ 0 := by linarith [hx.1]
  have hm : 1 - x ≠ 0 := by linarith [hx.2]
  have h1 : HasDerivAt (fun t : ℝ => (1 + t) * Real.log (1 + t)) (Real.log (1 + x) + 1) x := by
    have ha : HasDerivAt (fun t : ℝ => 1 + t) 1 x := (hasDerivAt_id x).const_add 1
    have hb : HasDerivAt (fun t : ℝ => Real.log (1 + t)) (1 / (1 + x)) x := ha.log hp
    refine (ha.fun_mul hb).congr_deriv ?_
    field_simp [hp]
  have h2 : HasDerivAt (fun t : ℝ => (1 - t) * Real.log (1 - t)) (-Real.log (1 - x) - 1) x := by
    have ha : HasDerivAt (fun t : ℝ => 1 - t) (-1) x := (hasDerivAt_id x).const_sub 1
    have hb : HasDerivAt (fun t : ℝ => Real.log (1 - t)) ((-1) / (1 - x)) x := ha.log hm
    refine (ha.fun_mul hb).congr_deriv ?_
    field_simp [hm]
    ring
  have hfun : rademacherRate = fun t =>
      ((1 + t) * Real.log (1 + t) + (1 - t) * Real.log (1 - t)) / 2 :=
    funext rademacherRate_def
  rw [hfun]
  exact ((h1.fun_add h2).div_const 2).congr_deriv (by ring)

/-- `rademacherRate` is strictly increasing on `[0, 1]`. -/
theorem rademacherRate_strictMonoOn : StrictMonoOn rademacherRate (Icc 0 1) := by
  refine strictMonoOn_of_deriv_pos (convex_Icc 0 1) continuous_rademacherRate.continuousOn
    fun x hx => ?_
  rw [interior_Icc] at hx
  rw [(hasDerivAt_rademacherRate ⟨by linarith [hx.1], hx.2⟩).deriv]
  have hlt : Real.log (1 - x) < Real.log (1 + x) :=
    Real.log_lt_log (by linarith [hx.2]) (by linarith [hx.1])
  linarith

/-- `rademacherRate` is nonnegative on `[-1, 1]`. -/
theorem rademacherRate_nonneg {x : ℝ} (hx : x ∈ Icc (-1 : ℝ) 1) : 0 ≤ rademacherRate x := by
  rcases le_or_gt 0 x with h | h
  · simpa only [rademacherRate_zero] using
      rademacherRate_strictMonoOn.monotoneOn ⟨le_rfl, zero_le_one⟩ ⟨h, hx.2⟩ h
  · rw [← rademacherRate_neg]
    simpa only [rademacherRate_zero] using
      rademacherRate_strictMonoOn.monotoneOn ⟨le_rfl, zero_le_one⟩ ⟨by linarith, by linarith [hx.1]⟩
        (by linarith)

/-- `rademacherRate` is convex on `[-1, 1]`. -/
theorem rademacherRate_convexOn : ConvexOn ℝ (Icc (-1 : ℝ) 1) rademacherRate := by
  have hmono : MonotoneOn (deriv rademacherRate) (interior (Icc (-1 : ℝ) 1)) := by
    rw [interior_Icc]
    intro x hx y hy hxy
    rw [(hasDerivAt_rademacherRate hx).deriv, (hasDerivAt_rademacherRate hy).deriv]
    have h1 : Real.log (1 + x) ≤ Real.log (1 + y) :=
      Real.log_le_log (by linarith [hx.1]) (by linarith)
    have h2 : Real.log (1 - y) ≤ Real.log (1 - x) :=
      Real.log_le_log (by linarith [hy.2]) (by linarith)
    linarith
  exact hmono.convexOn_of_deriv (convex_Icc (-1) 1) continuous_rademacherRate.continuousOn
    fun x hx => by
      rw [interior_Icc] at hx
      exact (hasDerivAt_rademacherRate hx).differentiableAt.differentiableWithinAt

private theorem fenchel_rademacherRate_eq (θ : ℝ) :
    θ * Real.tanh θ - rademacherRate (Real.tanh θ) = Real.log (Real.cosh θ) := by
  have hc : 0 < Real.cosh θ := Real.cosh_pos θ
  have he : 0 < Real.exp θ := Real.exp_pos θ
  have hem : 0 < Real.exp (-θ) := Real.exp_pos (-θ)
  have h1p : 1 + Real.tanh θ = Real.exp θ / Real.cosh θ := by
    rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
    field_simp [hc.ne']
    ring
  have h1m : 1 - Real.tanh θ = Real.exp (-θ) / Real.cosh θ := by
    rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
    field_simp [hc.ne']
    ring
  rw [rademacherRate_def, h1p, h1m, Real.log_div he.ne' hc.ne', Real.log_div hem.ne' hc.ne',
    Real.log_exp, Real.log_exp]
  rw [show ((Real.exp θ / Real.cosh θ) * (θ - Real.log (Real.cosh θ)) +
      (Real.exp (-θ) / Real.cosh θ) * (-θ - Real.log (Real.cosh θ))) / 2 =
      θ * ((Real.exp θ - Real.exp (-θ)) / (2 * Real.cosh θ)) -
      Real.log (Real.cosh θ) * ((Real.exp θ + Real.exp (-θ)) / (2 * Real.cosh θ)) by ring]
  have hs : (Real.exp θ - Real.exp (-θ)) / (2 * Real.cosh θ) = Real.tanh θ := by
    rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq]
    ring
  have hcc : (Real.exp θ + Real.exp (-θ)) / (2 * Real.cosh θ) = 1 := by
    rw [Real.cosh_eq]
    have : Real.exp θ + Real.exp (-θ) ≠ 0 := by positivity
    field_simp [this]
  rw [hs, hcc, mul_one]
  ring

private theorem fenchel_rademacherRate_le {x : ℝ} (hx : x ∈ Icc (-1 : ℝ) 1) (θ : ℝ) :
    θ * x - rademacherRate x ≤ Real.log (Real.cosh θ) := by
  have htanh_mem : Real.tanh θ ∈ Ioo (-1 : ℝ) 1 := by
    rw [Real.tanh_eq_sinh_div_cosh]
    have hc : 0 < Real.cosh θ := Real.cosh_pos θ
    constructor
    · rw [lt_div_iff₀ hc, Real.sinh_eq, Real.cosh_eq]
      linarith [Real.exp_pos θ]
    · rw [div_lt_iff₀ hc, Real.sinh_eq, Real.cosh_eq]
      linarith [Real.exp_pos (-θ)]
  have hderiv_tanh : (Real.log (1 + Real.tanh θ) - Real.log (1 - Real.tanh θ)) / 2 = θ := by
    have hc : 0 < Real.cosh θ := Real.cosh_pos θ
    have he : 0 < Real.exp θ := Real.exp_pos θ
    have hem : 0 < Real.exp (-θ) := Real.exp_pos (-θ)
    have h1p : 1 + Real.tanh θ = Real.exp θ / Real.cosh θ := by
      rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
      field_simp [hc.ne']
      ring
    have h1m : 1 - Real.tanh θ = Real.exp (-θ) / Real.cosh θ := by
      rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
      field_simp [hc.ne']
      ring
    rw [h1p, h1m, Real.log_div he.ne' hc.ne', Real.log_div hem.ne' hc.ne',
      Real.log_exp, Real.log_exp]
    ring
  have hderiv_sub (t : ℝ) (ht : t ∈ Ioo (-1 : ℝ) 1) :
      HasDerivAt (fun s => rademacherRate s - θ * s)
        ((Real.log (1 + t) - Real.log (1 - t)) / 2 - θ) t :=
    (hasDerivAt_rademacherRate ht).sub (by simpa using (hasDerivAt_id t).const_mul θ)
  have hmin : rademacherRate (Real.tanh θ) - θ * Real.tanh θ ≤ rademacherRate x - θ * x := by
    rcases le_or_gt (Real.tanh θ) x with hle | hlt
    · have hmono : MonotoneOn (fun s => rademacherRate s - θ * s) (Icc (Real.tanh θ) 1) := by
        refine monotoneOn_of_deriv_nonneg (convex_Icc _ _)
          (continuous_rademacherRate.sub (continuous_const.mul continuous_id)).continuousOn
          (fun t ht => by
            rw [interior_Icc] at ht
            exact (hderiv_sub t ⟨htanh_mem.1.trans ht.1, ht.2⟩).differentiableAt
              |>.differentiableWithinAt)
          fun t ht => by
            rw [interior_Icc] at ht
            rw [(hderiv_sub t ⟨htanh_mem.1.trans ht.1, ht.2⟩).deriv, ← hderiv_tanh]
            have h1 : Real.log (1 + Real.tanh θ) ≤ Real.log (1 + t) :=
              Real.log_le_log (by linarith [htanh_mem.1]) (by linarith [ht.1])
            have h2 : Real.log (1 - t) ≤ Real.log (1 - Real.tanh θ) :=
              Real.log_le_log (by linarith [ht.2]) (by linarith [ht.1])
            linarith
      exact hmono ⟨le_rfl, htanh_mem.2.le⟩ ⟨hle, hx.2⟩ hle
    · have hanti : AntitoneOn (fun s => rademacherRate s - θ * s) (Icc (-1) (Real.tanh θ)) := by
        refine antitoneOn_of_deriv_nonpos (convex_Icc _ _)
          (continuous_rademacherRate.sub (continuous_const.mul continuous_id)).continuousOn
          (fun t ht => by
            rw [interior_Icc] at ht
            exact (hderiv_sub t ⟨ht.1, ht.2.trans htanh_mem.2⟩).differentiableAt
              |>.differentiableWithinAt)
          fun t ht => by
            rw [interior_Icc] at ht
            rw [(hderiv_sub t ⟨ht.1, ht.2.trans htanh_mem.2⟩).deriv, ← hderiv_tanh]
            have h1 : Real.log (1 + t) ≤ Real.log (1 + Real.tanh θ) :=
              Real.log_le_log (by linarith [ht.1]) (by linarith [ht.2])
            have h2 : Real.log (1 - Real.tanh θ) ≤ Real.log (1 - t) :=
              Real.log_le_log (by linarith [htanh_mem.2]) (by linarith [ht.2])
            linarith
      exact hanti ⟨hx.1, hlt.le⟩ ⟨htanh_mem.1.le, le_rfl⟩ hlt.le
  linarith [fenchel_rademacherRate_eq θ]

/-- **Key variational inequality for Theorem 1.3:** for all `0 ≤ x ≤ s ≤ 1`,
`x - rademacherRate x ≤ s - rademacherRate s / 2`. -/
theorem sub_rademacherRate_le {x s : ℝ} (hx0 : 0 ≤ x) (hxs : x ≤ s) (hs1 : s ≤ 1) :
    x - rademacherRate x ≤ s - rademacherRate s / 2 := by
  have ht1_mem : Real.tanh 1 ∈ Ioo (0 : ℝ) 1 := by
    rw [Real.tanh_eq_sinh_div_cosh]
    have hc : 0 < Real.cosh 1 := Real.cosh_pos 1
    constructor
    · refine div_pos ?_ hc
      rw [Real.sinh_eq]
      linarith [Real.exp_lt_exp.mpr (by norm_num : (-1 : ℝ) < 1)]
    · rw [div_lt_one hc, Real.sinh_eq, Real.cosh_eq]
      linarith [Real.exp_pos (-1 : ℝ)]
  by_cases hst : s ≤ Real.tanh 1
  · have hmono : MonotoneOn (fun t => t - rademacherRate t) (Icc 0 (Real.tanh 1)) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc 0 (Real.tanh 1))
        (continuous_id.sub continuous_rademacherRate).continuousOn
        (fun t ht => by
          rw [interior_Icc] at ht
          exact ((hasDerivAt_id t).fun_sub (hasDerivAt_rademacherRate
            ⟨by linarith [ht.1], ht.2.trans ht1_mem.2⟩)).differentiableAt.differentiableWithinAt)
        fun t ht => by
          rw [interior_Icc] at ht
          have hd : HasDerivAt (fun r : ℝ => r - rademacherRate r)
              (1 - (Real.log (1 + t) - Real.log (1 - t)) / 2) t :=
            (hasDerivAt_id t).fun_sub
              (hasDerivAt_rademacherRate ⟨by linarith [ht.1], ht.2.trans ht1_mem.2⟩)
          rw [hd.deriv]
          have h1t : 0 < 1 - t := by linarith [ht.2, ht1_mem.2]
          have h1pt : 0 < 1 + t := by linarith [ht.1]
          have hratio : (1 + t) / (1 - t) ≤ Real.exp 2 := by
            have ht_eq : (1 + Real.tanh 1) / (1 - Real.tanh 1) = Real.exp 2 := by
              rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
              have he1 : Real.exp 1 ≠ 0 := (Real.exp_pos 1).ne'
              have hem : Real.exp (-1 : ℝ) = (Real.exp 1)⁻¹ := Real.exp_neg 1
              have he2 : Real.exp 2 = Real.exp 1 * Real.exp 1 := by
                rw [← Real.exp_add]
                norm_num
              have hc : Real.exp 1 + (Real.exp 1)⁻¹ ≠ 0 := by positivity
              rw [hem, he2]
              field_simp [he1, hc]
              ring
            rw [← ht_eq, div_le_div_iff₀ h1t (by linarith [ht1_mem.2])]
            nlinarith [ht.2]
          have hlog : Real.log (1 + t) - Real.log (1 - t) ≤ 2 := by
            rw [← Real.log_div h1pt.ne' h1t.ne']
            calc Real.log ((1 + t) / (1 - t)) ≤ Real.log (Real.exp 2) :=
                  Real.log_le_log (div_pos h1pt h1t) hratio
              _ = 2 := Real.log_exp 2
          linarith
    have hle := hmono ⟨hx0, hxs.trans hst⟩ ⟨hx0.trans hxs, hst⟩ hxs
    have hIs : 0 ≤ rademacherRate s := rademacherRate_nonneg ⟨by linarith, hs1⟩
    dsimp only at hle
    linarith
  · push Not at hst
    have hfy : x - rademacherRate x ≤ Real.log (Real.cosh 1) := by
      simpa using fenchel_rademacherRate_le ⟨by linarith, hxs.trans hs1⟩ 1
    refine hfy.trans ?_
    set t₁ : ℝ := Real.tanh 1
    have hden : 0 < 1 - t₁ := sub_pos.mpr ht1_mem.2
    set a : ℝ := (1 - s) / (1 - t₁)
    set b : ℝ := (s - t₁) / (1 - t₁)
    have ha : 0 ≤ a := div_nonneg (by linarith) hden.le
    have hb : 0 ≤ b := div_nonneg (by linarith) hden.le
    have hab : a + b = 1 := by dsimp [a, b]; field_simp [hden.ne']; ring
    have hs_eq : a * t₁ + b * 1 = s := by dsimp [a, b]; field_simp [hden.ne']; ring
    have hconv := rademacherRate_convexOn.2
      (show t₁ ∈ Icc (-1 : ℝ) 1 from ⟨by linarith [ht1_mem.1], ht1_mem.2.le⟩)
      (show (1 : ℝ) ∈ Icc (-1 : ℝ) 1 by norm_num) ha hb hab
    simp only [smul_eq_mul, hs_eq, rademacherRate_one] at hconv
    have hend1 : Real.log (Real.cosh 1) ≤ t₁ - rademacherRate t₁ / 2 := by
      have hfeq := fenchel_rademacherRate_eq 1
      have hInn := rademacherRate_nonneg
        (show t₁ ∈ Icc (-1 : ℝ) 1 from ⟨by linarith [ht1_mem.1], ht1_mem.2.le⟩)
      dsimp [t₁] at hInn ⊢
      linarith
    have hend2 : Real.log (Real.cosh 1) ≤ 1 - Real.log 2 / 2 := by
      have hc1 : Real.log (Real.cosh 1) ≤ 1 / 2 := by
        have hcosh : Real.cosh 1 ≤ Real.exp (1 / 2) := by
          have h := expect_exp_mul_sum_mul_signVal_le (fun _ : Fin 1 => (1 : ℝ)) 1
          have h2 := expect_exp_mul_sum_mul_signVal (fun _ : Fin 1 => (1 : ℝ)) 1
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, one_mul,
            one_pow, Finset.prod_const, pow_one, mul_one] at h h2
          linarith
        have := Real.log_le_log (Real.cosh_pos 1) hcosh
        rwa [Real.log_exp] at this
      have hl2 : Real.log 2 ≤ 1 := by
        have h2e : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
        have := Real.log_le_log (by norm_num : (0 : ℝ) < 2) h2e
        rwa [Real.log_exp] at this
      linarith
    have hcomb : a * Real.log (Real.cosh 1) + b * Real.log (Real.cosh 1) ≤
        a * (t₁ - rademacherRate t₁ / 2) + b * (1 - Real.log 2 / 2) :=
      add_le_add (mul_le_mul_of_nonneg_left hend1 ha) (mul_le_mul_of_nonneg_left hend2 hb)
    have hab_l : a * Real.log (Real.cosh 1) + b * Real.log (Real.cosh 1) =
        Real.log (Real.cosh 1) := by
      rw [← add_mul, hab, one_mul]
    linarith

/-! ### Exact Cramér–Chernoff upper tail and bucket Chernoff bound -/

/-- **Exact Cramér–Chernoff upper tail for a Rademacher sum:** for all `N : ℕ` and `x ∈ [0, 1]`,
`ℙ(∑_j signVal (ε j) ≥ N * x) ≤ exp (-N * rademacherRate x)` ([Demircigil2017]). -/
theorem expect_sum_signVal_ge_le (N : ℕ) {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    (𝔼 ε : Fin N → Bool, if (N : ℝ) * x ≤ ∑ j : Fin N, signVal (ε j) then (1 : ℝ) else 0) ≤
      Real.exp (-((N : ℝ) * rademacherRate x)) := by
  rcases hx1.eq_or_lt with rfl | hxlt
  · rw [mul_one, rademacherRate_one, Real.exp_neg, Real.exp_natCast_mul,
      Real.exp_log (by norm_num : (0 : ℝ) < 2), Fintype.expect_eq_sum_div_card]
    simp only [Fintype.card_fun, Fintype.card_bool, Fintype.card_fin, Nat.cast_pow, Nat.cast_ofNat]
    rw [div_eq_inv_mul]
    have hsum : (∑ ε : Fin N → Bool,
        if (N : ℝ) ≤ ∑ j : Fin N, signVal (ε j) then (1 : ℝ) else 0) ≤ 1 := by
      have hpt (ε : Fin N → Bool) :
          (if (N : ℝ) ≤ ∑ j : Fin N, signVal (ε j) then (1 : ℝ) else 0) ≤
            if ε = fun _ => false then (1 : ℝ) else 0 := by
        by_cases hε : (N : ℝ) ≤ ∑ j : Fin N, signVal (ε j)
        · have hall : ε = fun _ => false := by
            funext i
            by_contra hne
            have ht : ε i = true := by cases h : ε i <;> simp_all
            have hlt : ∑ j : Fin N, signVal (ε j) < (N : ℝ) := by
              rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), ht, signVal_true]
              have hrest : ∑ j ∈ Finset.univ.erase i, signVal (ε j) ≤ ((N - 1 : ℕ) : ℝ) := by
                calc _ ≤ ∑ _j ∈ Finset.univ.erase i, (1 : ℝ) :=
                      Finset.sum_le_sum fun j _ => by cases ε j <;> simp
                  _ = ((N - 1 : ℕ) : ℝ) := by
                      simp [Finset.card_erase_of_mem (Finset.mem_univ i)]
              have hN1 : ((N - 1 : ℕ) : ℝ) = (N : ℝ) - 1 := by
                rw [Nat.cast_sub (Nat.succ_le_of_lt i.pos), Nat.cast_one]
              linarith
            linarith
          rw [ite_eq_left hε]
          simp [hall]
        · simp only [hε, ↓reduceIte]
          split_ifs <;> norm_num
      exact (Finset.sum_le_sum fun ε _ => hpt ε).trans_eq (by simp)
    exact (mul_le_mul_of_nonneg_left hsum (by positivity)).trans_eq (mul_one _)
  · have h1px : 0 < 1 + x := by linarith
    have h1mx : 0 < 1 - x := by linarith
    set θ : ℝ := Real.log ((1 + x) / (1 - x)) / 2
    have hθ_nn : 0 ≤ θ :=
      div_nonneg (Real.log_nonneg (by rw [one_le_div h1mx]; linarith)) (by norm_num)
    have htanh : Real.tanh θ = x := by
      have he2 : Real.exp (2 * θ) = (1 + x) / (1 - x) := by
        dsimp [θ]
        rw [mul_div_cancel₀ _ two_ne_zero, Real.exp_log (div_pos h1px h1mx)]
      rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
      have he : Real.exp θ ≠ 0 := (Real.exp_pos θ).ne'
      have hem : Real.exp (-θ) = (Real.exp θ)⁻¹ := Real.exp_neg θ
      have hsq : Real.exp θ * Real.exp θ = (1 + x) / (1 - x) := by
        rw [← Real.exp_add, ← two_mul, he2]
      have hnum : (Real.exp θ - (Real.exp θ)⁻¹) / 2 =
          (Real.exp θ * Real.exp θ - 1) / (2 * Real.exp θ) := by field_simp [he]
      have hden : (Real.exp θ + (Real.exp θ)⁻¹) / 2 =
          (Real.exp θ * Real.exp θ + 1) / (2 * Real.exp θ) := by field_simp [he]
      rw [hem, hnum, hden, hsq]
      field_simp [he, h1mx.ne']
      ring
    have hchernoff :
        (𝔼 ε : Fin N → Bool, if (N : ℝ) * x ≤ ∑ j : Fin N, signVal (ε j) then (1 : ℝ) else 0) ≤
          Real.exp (-θ * ((N : ℝ) * x)) *
            𝔼 ε : Fin N → Bool, Real.exp (θ * ∑ j : Fin N, signVal (ε j)) := by
      rw [Finset.mul_expect]
      refine Finset.expect_le_expect fun ε _ => ?_
      rw [← Real.exp_add]
      split_ifs with h
      · exact Real.one_le_exp (by nlinarith)
      · exact (Real.exp_pos _).le
    have hmgf : (𝔼 ε : Fin N → Bool, Real.exp (θ * ∑ j : Fin N, signVal (ε j))) =
        Real.exp ((N : ℝ) * Real.log (Real.cosh θ)) := by
      have h1 := expect_exp_mul_sum_mul_signVal (fun _ : Fin N => (1 : ℝ)) θ
      simp only [one_mul, mul_one, Finset.prod_const, Finset.card_univ, Fintype.card_fin] at h1
      rw [h1, Real.exp_natCast_mul, Real.exp_log (Real.cosh_pos θ)]
    refine hchernoff.trans_eq ?_
    rw [hmgf, ← Real.exp_add]
    congr 1
    have hfeq := fenchel_rademacherRate_eq θ
    rw [htanh] at hfeq
    have hNfeq := congrArg ((N : ℝ) * ·) hfeq
    linarith

private theorem expect_row_prod {m N : ℕ} (f : (Fin N → Bool) → ℝ) :
    (𝔼 η : Fin m → Fin N → Bool, ∏ ν : Fin m, f (η ν)) = (𝔼 y : Fin N → Bool, f y) ^ m := by
  rw [Fintype.expect_eq_sum_div_card, Fintype.expect_eq_sum_div_card,
    ← Fintype.prod_sum (f := fun (_ : Fin m) (y : Fin N → Bool) => f y),
    Finset.prod_const, Finset.card_univ, Fintype.card_fin, div_pow]
  congr 1
  simp [← pow_mul]

private theorem expect_row_count_ge_le {m N : ℕ} (P : (Fin N → Bool) → Prop) [DecidablePred P]
    (r : ℝ) :
    (𝔼 η : Fin m → Fin N → Bool,
      if r ≤ ∑ ν : Fin m, (if P (η ν) then (1 : ℝ) else 0) then (1 : ℝ) else 0) ≤
      Real.exp (-r + Real.exp 1 * (m : ℝ) * 𝔼 y : Fin N → Bool, if P y then (1 : ℝ) else 0) := by
  set p : ℝ := 𝔼 y : Fin N → Bool, if P y then (1 : ℝ) else 0
  have hch :
      (𝔼 η : Fin m → Fin N → Bool,
        if r ≤ ∑ ν : Fin m, (if P (η ν) then (1 : ℝ) else 0) then (1 : ℝ) else 0) ≤
        Real.exp (-r) * 𝔼 η : Fin m → Fin N → Bool,
          Real.exp (∑ ν : Fin m, if P (η ν) then (1 : ℝ) else 0) := by
    rw [Finset.mul_expect]
    refine Finset.expect_le_expect fun η _ => ?_
    rw [← Real.exp_add]
    split_ifs with h
    · exact Real.one_le_exp (by linarith)
    · exact (Real.exp_pos _).le
  have hfac (η : Fin m → Fin N → Bool) :
      Real.exp (∑ ν : Fin m, if P (η ν) then (1 : ℝ) else 0) =
        ∏ ν : Fin m, Real.exp (if P (η ν) then (1 : ℝ) else 0) := Real.exp_sum _ _
  simp_rw [hfac] at hch
  rw [expect_row_prod (f := fun y => Real.exp (if P y then (1 : ℝ) else 0))] at hch
  have hrow : (𝔼 y : Fin N → Bool, Real.exp (if P y then (1 : ℝ) else 0)) ≤
      Real.exp (Real.exp 1 * p) := by
    have hpt (y : Fin N → Bool) :
        Real.exp (if P y then (1 : ℝ) else 0) ≤
          1 + Real.exp 1 * (if P y then (1 : ℝ) else 0) := by
      split_ifs <;> simp [Real.exp_zero]
    calc (𝔼 y : Fin N → Bool, Real.exp (if P y then (1 : ℝ) else 0))
        ≤ 𝔼 y : Fin N → Bool, (1 + Real.exp 1 * if P y then (1 : ℝ) else 0) :=
          Finset.expect_le_expect fun y _ => hpt y
      _ = 1 + Real.exp 1 * p := by
          rw [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty,
            ← Finset.mul_expect]
      _ ≤ Real.exp (Real.exp 1 * p) := by linarith [Real.add_one_le_exp (Real.exp 1 * p)]
  have hrow_nn : 0 ≤ 𝔼 y : Fin N → Bool, Real.exp (if P y then (1 : ℝ) else 0) :=
    Finset.expect_nonneg fun _ _ => (Real.exp_pos _).le
  refine hch.trans ?_
  calc Real.exp (-r) * (𝔼 y : Fin N → Bool, Real.exp (if P y then (1 : ℝ) else 0)) ^ m
      ≤ Real.exp (-r) * (Real.exp (Real.exp 1 * p)) ^ m :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hrow_nn hrow m) (Real.exp_pos _).le
    _ = Real.exp (-r + Real.exp 1 * (m : ℝ) * p) := by
        rw [← Real.exp_natCast_mul, ← Real.exp_add]
        congr 1
        ring

/-! ### Exponential-interaction storage capacity (Demircigil et al. 2017, Theorem 1.3) -/

private theorem expect_sum_exp_overlap_ge_le {m N : ℕ} (hN : 0 < N)
    (τ : Fin N → Bool) {s α ε : ℝ} (hs1 : s ≤ 1) (hε0 : 0 < ε) (hεs : ε < s)
    (hgap : 3 * ε ≤ rademacherRate s / 2 - α)
    (hm : (m : ℝ) ≤ Real.exp (α * (N : ℝ)))
    (hN_emp : Real.exp (1 - (N : ℝ) * ε) ≤ 1 / 2)
    (hN_sum : ((N : ℝ) + 2) * Real.exp 2 < Real.exp ((N : ℝ) * (ε / 2))) :
    (𝔼 η : Fin m → Fin N → Bool,
      if Real.exp ((N : ℝ) * s - 2) ≤
          ∑ ν : Fin m, Real.exp (∑ j : Fin N, signVal (η ν j) * signVal (τ j))
      then (1 : ℝ) else 0) ≤
      ((N : ℝ) + 1) * Real.exp ((N : ℝ) * (α - rademacherRate (s - ε))) +
        ((N : ℝ) + 1) * Real.exp (-(Real.exp ((N : ℝ) * (ε / 2))) / 2) := by
  have hNpos : (0 : ℝ) < N := Nat.cast_pos.mpr hN
  let eg : (Fin m → Fin N → Bool) ≃ (Fin m → Fin N → Bool) :=
    { toFun := fun η ν j => τ j ^^ η ν j
      invFun := fun η ν j => τ j ^^ η ν j
      left_inv := fun η => by funext ν j; dsimp only; cases τ j <;> cases η ν j <;> rfl
      right_inv := fun η => by funext ν j; dsimp only; cases τ j <;> cases η ν j <;> rfl }
  have hgauge :
      (𝔼 η : Fin m → Fin N → Bool,
        if Real.exp ((N : ℝ) * s - 2) ≤
            ∑ ν : Fin m, Real.exp (∑ j : Fin N, signVal (η ν j) * signVal (τ j))
        then (1 : ℝ) else 0) =
      𝔼 η : Fin m → Fin N → Bool,
        if Real.exp ((N : ℝ) * s - 2) ≤ ∑ ν : Fin m, Real.exp (∑ j : Fin N, signVal (η ν j))
        then (1 : ℝ) else 0 := by
    rw [← Fintype.expect_equiv eg
      (fun η => if Real.exp ((N : ℝ) * s - 2) ≤
          ∑ ν : Fin m, Real.exp (∑ j : Fin N, signVal (eg η ν j) * signVal (τ j))
        then (1 : ℝ) else 0)
      (fun η => if Real.exp ((N : ℝ) * s - 2) ≤
          ∑ ν : Fin m, Real.exp (∑ j : Fin N, signVal (η ν j) * signVal (τ j))
        then (1 : ℝ) else 0) (fun _ => rfl)]
    refine Finset.expect_congr rfl fun η _ => ?_
    have hsum : ∑ ν : Fin m, Real.exp (∑ j : Fin N, signVal (eg η ν j) * signVal (τ j)) =
        ∑ ν : Fin m, Real.exp (∑ j : Fin N, signVal (η ν j)) := by
      refine Finset.sum_congr rfl fun ν _ => congrArg Real.exp (Finset.sum_congr rfl fun j _ => ?_)
      simp only [eg, Equiv.coe_fn_mk, signVal_xor]
      have hs := signVal_sq (τ j)
      calc signVal (τ j) * signVal (η ν j) * signVal (τ j)
          = signVal (τ j) ^ 2 * signVal (η ν j) := by ring
        _ = signVal (η ν j) := by rw [hs, one_mul]
    rw [hsum]
  rw [hgauge]
  let xk : Fin (N + 1) → ℝ := fun k => (2 * (k : ℝ) - (N : ℝ)) / (N : ℝ)
  let C : Fin (N + 1) → (Fin m → Fin N → Bool) → ℝ := fun k η =>
    ∑ ν : Fin m, if countPos (η ν) = k.val then (1 : ℝ) else 0
  have hspin_eq (y : Fin N → Bool) :
      ∑ j : Fin N, signVal (y j) = 2 * (countPos y : ℝ) - (N : ℝ) := by
    rw [countPos_def]
    have hterm (j : Fin N) : signVal (y j) = 2 * (if y j = false then (1 : ℝ) else 0) - 1 := by
      cases y j <;> norm_num
    simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_boole,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  have hcnt_le (y : Fin N → Bool) : countPos y ≤ N := by
    rw [countPos_def]
    exact (Finset.card_filter_le _ _).trans_eq (by simp)
  have hNxk (k : Fin (N + 1)) : (N : ℝ) * xk k = 2 * (k : ℝ) - (N : ℝ) := by
    dsimp [xk]
    field_simp [hNpos.ne']
  have hxk_le1 (k : Fin (N + 1)) : xk k ≤ 1 := by
    dsimp [xk]
    rw [div_le_one hNpos]
    have : (k : ℝ) ≤ (N : ℝ) := by exact_mod_cast Nat.lt_succ_iff.mp k.isLt
    linarith
  have hdecomp (η : Fin m → Fin N → Bool) :
      ∑ ν : Fin m, Real.exp (∑ j : Fin N, signVal (η ν j)) =
        ∑ k : Fin (N + 1), C k η * Real.exp ((N : ℝ) * xk k) := by
    have hrow (ν : Fin m) : Real.exp (∑ j : Fin N, signVal (η ν j)) =
        ∑ k : Fin (N + 1), (if countPos (η ν) = k.val then (1 : ℝ) else 0) *
          Real.exp ((N : ℝ) * xk k) := by
      let k₀ : Fin (N + 1) := ⟨countPos (η ν), Nat.lt_succ_of_le (hcnt_le (η ν))⟩
      rw [Finset.sum_eq_single k₀]
      · simp [k₀, hNxk, hspin_eq]
      · intro k _ hk
        have hne : countPos (η ν) ≠ k.val := fun h => hk (Fin.ext h.symm)
        simp [hne]
      · intro h
        exact (h (Finset.mem_univ k₀)).elim
    simp_rw [hrow]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun k _ => (Finset.sum_mul _ _ _).symm
  let rk : Fin (N + 1) → ℝ := fun k => Real.exp ((N : ℝ) * (s - xk k - ε / 2))
  let badHi (k : Fin (N + 1)) (η : Fin m → Fin N → Bool) : Prop := s - ε < xk k ∧ 1 ≤ C k η
  let badMid (k : Fin (N + 1)) (η : Fin m → Fin N → Bool) : Prop :=
    0 ≤ xk k ∧ xk k ≤ s - ε ∧ rk k ≤ C k η
  have hα_le : α ≤ s - 3 * ε := by
    have h0 := sub_rademacherRate_le (x := 0) (s := s) le_rfl (by linarith) hs1
    simp only [rademacherRate_zero, sub_zero] at h0
    linarith
  have hpt (η : Fin m → Fin N → Bool) :
      (if Real.exp ((N : ℝ) * s - 2) ≤ ∑ ν : Fin m, Real.exp (∑ j : Fin N, signVal (η ν j))
        then (1 : ℝ) else 0) ≤
      (∑ k : Fin (N + 1), if badHi k η then (1 : ℝ) else 0) +
        (∑ k : Fin (N + 1), if badMid k η then (1 : ℝ) else 0) := by
    by_cases hη : Real.exp ((N : ℝ) * s - 2) ≤ ∑ ν : Fin m, Real.exp (∑ j : Fin N, signVal (η ν j))
    · rw [ite_eq_left hη]
      by_contra hlt
      push Not at hlt
      have hnoHi (k : Fin (N + 1)) : ¬badHi k η := fun h => by
        have h1 : (1 : ℝ) ≤ ∑ k' : Fin (N + 1), if badHi k' η then (1 : ℝ) else 0 := by
          calc (1 : ℝ) = if badHi k η then 1 else 0 := by rw [ite_eq_left h]
            _ ≤ _ := Finset.single_le_sum
                (f := fun k' => if badHi k' η then (1 : ℝ) else 0)
                (fun _ _ => by split_ifs <;> norm_num) (Finset.mem_univ k)
        have hnn : 0 ≤ ∑ k' : Fin (N + 1), if badMid k' η then (1 : ℝ) else 0 :=
          Finset.sum_nonneg fun _ _ => by split_ifs <;> norm_num
        linarith
      have hnoMid (k : Fin (N + 1)) : ¬badMid k η := fun h => by
        have h1 : (1 : ℝ) ≤ ∑ k' : Fin (N + 1), if badMid k' η then (1 : ℝ) else 0 := by
          calc (1 : ℝ) = if badMid k η then 1 else 0 := by rw [ite_eq_left h]
            _ ≤ _ := Finset.single_le_sum
                (f := fun k' => if badMid k' η then (1 : ℝ) else 0)
                (fun _ _ => by split_ifs <;> norm_num) (Finset.mem_univ k)
        have hnn : 0 ≤ ∑ k' : Fin (N + 1), if badHi k' η then (1 : ℝ) else 0 :=
          Finset.sum_nonneg fun _ _ => by split_ifs <;> norm_num
        linarith
      have hC_nn (k : Fin (N + 1)) : 0 ≤ C k η :=
        Finset.sum_nonneg fun _ _ => by split_ifs <;> norm_num
      have hC_sum : ∑ k : Fin (N + 1), C k η = (m : ℝ) := by
        dsimp [C]
        rw [Finset.sum_comm]
        have h1 (ν : Fin m) :
            ∑ k : Fin (N + 1), (if countPos (η ν) = k.val then (1 : ℝ) else 0) = 1 := by
          let k₀ : Fin (N + 1) := ⟨countPos (η ν), Nat.lt_succ_of_le (hcnt_le (η ν))⟩
          rw [Finset.sum_eq_single k₀]
          · simp [k₀]
          · intro k _ hk
            have hne : countPos (η ν) ≠ k.val := fun h => hk (Fin.ext h.symm)
            simp [hne]
          · intro h
            exact (h (Finset.mem_univ k₀)).elim
        simp [h1]
      have hterm (k : Fin (N + 1)) :
          C k η * Real.exp ((N : ℝ) * xk k) ≤ C k η + Real.exp ((N : ℝ) * (s - ε / 2)) := by
        by_cases hneg : xk k < 0
        · have hexp : Real.exp ((N : ℝ) * xk k) ≤ 1 := Real.exp_le_one_iff.mpr (by nlinarith)
          linarith [mul_le_mul_of_nonneg_left hexp (hC_nn k),
            Real.exp_pos ((N : ℝ) * (s - ε / 2))]
        · push Not at hneg
          by_cases hhi : s - ε < xk k
          · have hlt1 : C k η < 1 := lt_of_not_ge fun hge => hnoHi k ⟨hhi, hge⟩
            have hC0 : C k η = 0 := by
              refine Finset.sum_eq_zero fun ν _ => ?_
              by_contra hne
              have hmem : countPos (η ν) = k.val := by
                by_contra hnm
                exact hne (by simp [hnm])
              have hge1 : (1 : ℝ) ≤ C k η := by
                calc (1 : ℝ) = if countPos (η ν) = k.val then 1 else 0 := by simp [hmem]
                  _ ≤ C k η := Finset.single_le_sum
                      (f := fun ν' => if countPos (η ν') = k.val then (1 : ℝ) else 0)
                      (fun _ _ => by split_ifs <;> norm_num) (Finset.mem_univ ν)
              linarith
            rw [hC0, zero_mul, zero_add]
            exact (Real.exp_pos _).le
          · push Not at hhi
            have hlt' : C k η < rk k := lt_of_not_ge fun hge => hnoMid k ⟨hneg, hhi, hge⟩
            have hmul : C k η * Real.exp ((N : ℝ) * xk k) ≤ Real.exp ((N : ℝ) * (s - ε / 2)) := by
              calc C k η * Real.exp ((N : ℝ) * xk k)
                  ≤ rk k * Real.exp ((N : ℝ) * xk k) :=
                    mul_le_mul_of_nonneg_right hlt'.le (Real.exp_pos _).le
                _ = Real.exp ((N : ℝ) * (s - ε / 2)) := by
                    dsimp [rk]
                    rw [← Real.exp_add]
                    congr 1
                    ring
            linarith [hC_nn k]
      have htot : ∑ ν : Fin m, Real.exp (∑ j : Fin N, signVal (η ν j)) <
          Real.exp ((N : ℝ) * s - 2) := by
        rw [hdecomp η]
        have h1 : ∑ k : Fin (N + 1), C k η * Real.exp ((N : ℝ) * xk k) ≤
            (m : ℝ) + ((N : ℝ) + 1) * Real.exp ((N : ℝ) * (s - ε / 2)) := by
          refine (Finset.sum_le_sum fun k _ => hterm k).trans_eq ?_
          rw [Finset.sum_add_distrib, hC_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
            nsmul_eq_mul, Nat.cast_add, Nat.cast_one]
        have hm_le : (m : ℝ) ≤ Real.exp ((N : ℝ) * (s - ε / 2)) :=
          hm.trans (Real.exp_le_exp.mpr (by nlinarith))
        have h2 : ((N : ℝ) + 2) * Real.exp ((N : ℝ) * (s - ε / 2)) <
            Real.exp ((N : ℝ) * s - 2) := by
          have hmul := mul_lt_mul_of_pos_right hN_sum (Real.exp_pos ((N : ℝ) * (s - ε / 2) - 2))
          have hl : ((N : ℝ) + 2) * Real.exp 2 * Real.exp ((N : ℝ) * (s - ε / 2) - 2) =
              ((N : ℝ) + 2) * Real.exp ((N : ℝ) * (s - ε / 2)) := by
            rw [mul_assoc, ← Real.exp_add]
            congr 2
            ring
          have hr : Real.exp ((N : ℝ) * (ε / 2)) * Real.exp ((N : ℝ) * (s - ε / 2) - 2) =
              Real.exp ((N : ℝ) * s - 2) := by
            rw [← Real.exp_add]
            congr 1
            ring
          linarith
        linarith
      linarith
    · rw [ite_eq_right hη]
      exact add_nonneg
        (Finset.sum_nonneg fun _ _ => by split_ifs <;> norm_num)
        (Finset.sum_nonneg fun _ _ => by split_ifs <;> norm_num)
  have hpk (k : Fin (N + 1)) (hk0 : 0 ≤ xk k) :
      (𝔼 y : Fin N → Bool, if countPos y = k.val then (1 : ℝ) else 0) ≤
        Real.exp (-((N : ℝ) * rademacherRate (xk k))) := by
    refine (Finset.expect_le_expect fun y _ => ?_).trans
      (expect_sum_signVal_ge_le N hk0 (hxk_le1 k))
    by_cases hy : countPos y = k.val
    · have hge : (N : ℝ) * xk k ≤ ∑ j : Fin N, signVal (y j) := by
        rw [hNxk, hspin_eq, hy]
      simp [hy, hge]
    · simp only [hy, ↓reduceIte]
      split_ifs <;> norm_num
  have hHi (k : Fin (N + 1)) :
      (𝔼 η : Fin m → Fin N → Bool, if badHi k η then (1 : ℝ) else 0) ≤
        Real.exp ((N : ℝ) * (α - rademacherRate (s - ε))) := by
    by_cases hhi : s - ε < xk k
    · have hmk : (𝔼 η : Fin m → Fin N → Bool, if badHi k η then (1 : ℝ) else 0) ≤
          𝔼 η : Fin m → Fin N → Bool, C k η :=
        Finset.expect_le_expect fun η _ => by
          by_cases h : badHi k η
          · simp [h, h.2]
          · simp only [h, ↓reduceIte]
            exact Finset.sum_nonneg fun _ _ => by split_ifs <;> norm_num
      have havg : (𝔼 η : Fin m → Fin N → Bool, C k η) =
          (m : ℝ) * 𝔼 y : Fin N → Bool, if countPos y = k.val then (1 : ℝ) else 0 := by
        dsimp [C]
        rw [Finset.expect_sum_comm]
        have hrow (ν : Fin m) :
            (𝔼 η : Fin m → Fin N → Bool, if countPos (η ν) = k.val then (1 : ℝ) else 0) =
              𝔼 y : Fin N → Bool, if countPos y = k.val then (1 : ℝ) else 0 := by
          rw [← Fintype.expect_expect_update (fun η : Fin m → Fin N → Bool =>
            if countPos (η ν) = k.val then (1 : ℝ) else 0) ν]
          simp [Function.update_self]
        simp_rw [hrow]
        simp
      rw [havg] at hmk
      have hk0 : 0 ≤ xk k := by linarith
      have hI : rademacherRate (s - ε) ≤ rademacherRate (xk k) :=
        rademacherRate_strictMonoOn.monotoneOn ⟨by linarith, by linarith⟩ ⟨hk0, hxk_le1 k⟩ hhi.le
      refine hmk.trans ?_
      calc (m : ℝ) * (𝔼 y : Fin N → Bool, if countPos y = k.val then (1 : ℝ) else 0)
          ≤ Real.exp (α * (N : ℝ)) * Real.exp (-((N : ℝ) * rademacherRate (xk k))) :=
            mul_le_mul hm (hpk k hk0)
              (Finset.expect_nonneg fun _ _ => by split_ifs <;> norm_num) (Real.exp_pos _).le
        _ ≤ Real.exp ((N : ℝ) * (α - rademacherRate (s - ε))) := by
            rw [← Real.exp_add]
            exact Real.exp_le_exp.mpr (by nlinarith)
    · have hzero (η : Fin m → Fin N → Bool) : (if badHi k η then (1 : ℝ) else 0) = 0 := by
        simp [badHi, hhi]
      simp only [hzero, Finset.expect_const Finset.univ_nonempty]
      exact (Real.exp_pos _).le
  have hMid (k : Fin (N + 1)) :
      (𝔼 η : Fin m → Fin N → Bool, if badMid k η then (1 : ℝ) else 0) ≤
        Real.exp (-(Real.exp ((N : ℝ) * (ε / 2))) / 2) := by
    by_cases hmid : 0 ≤ xk k ∧ xk k ≤ s - ε
    · have hrew (η : Fin m → Fin N → Bool) :
          (if badMid k η then (1 : ℝ) else 0) = if rk k ≤ C k η then (1 : ℝ) else 0 := by
        simp [badMid, hmid]
      simp_rw [hrew]
      refine (expect_row_count_ge_le (fun y => countPos y = k.val) (rk k)).trans
        (Real.exp_le_exp.mpr ?_)
      have hvar := sub_rademacherRate_le hmid.1 (by linarith [hmid.2]) hs1
      have hemp : Real.exp 1 * (m : ℝ) *
          (𝔼 y : Fin N → Bool, if countPos y = k.val then (1 : ℝ) else 0) ≤ rk k / 2 := by
        have h1 : Real.exp 1 * (m : ℝ) *
            (𝔼 y : Fin N → Bool, if countPos y = k.val then (1 : ℝ) else 0) ≤
            Real.exp 1 * Real.exp (α * (N : ℝ)) * Real.exp (-((N : ℝ) * rademacherRate (xk k))) :=
          mul_le_mul (mul_le_mul_of_nonneg_left hm (Real.exp_pos 1).le) (hpk k hmid.1)
            (Finset.expect_nonneg fun _ _ => by split_ifs <;> norm_num) (by positivity)
        refine h1.trans ?_
        rw [← Real.exp_add, ← Real.exp_add]
        have h2 : Real.exp (1 + α * (N : ℝ) + -((N : ℝ) * rademacherRate (xk k))) ≤
            Real.exp (1 - (N : ℝ) * ε) * rk k := by
          dsimp [rk]
          rw [← Real.exp_add]
          exact Real.exp_le_exp.mpr (by nlinarith)
        refine h2.trans ?_
        have hrk_nn : 0 ≤ rk k := (Real.exp_pos _).le
        have h3 := mul_le_mul_of_nonneg_right hN_emp hrk_nn
        linarith
      have hrk_ge : Real.exp ((N : ℝ) * (ε / 2)) ≤ rk k := by
        dsimp [rk]
        exact Real.exp_le_exp.mpr (by nlinarith [hmid.2])
      linarith
    · have hzero (η : Fin m → Fin N → Bool) : (if badMid k η then (1 : ℝ) else 0) = 0 := by
        simp only [badMid]
        have : ¬(0 ≤ xk k ∧ xk k ≤ s - ε ∧ rk k ≤ C k η) := fun h => hmid ⟨h.1, h.2.1⟩
        simp [this]
      simp only [hzero, Finset.expect_const Finset.univ_nonempty]
      exact (Real.exp_pos _).le
  calc (𝔼 η : Fin m → Fin N → Bool,
          if Real.exp ((N : ℝ) * s - 2) ≤ ∑ ν : Fin m, Real.exp (∑ j : Fin N, signVal (η ν j))
          then (1 : ℝ) else 0)
      ≤ (∑ k : Fin (N + 1), 𝔼 η : Fin m → Fin N → Bool, if badHi k η then (1 : ℝ) else 0) +
          (∑ k : Fin (N + 1), 𝔼 η : Fin m → Fin N → Bool, if badMid k η then (1 : ℝ) else 0) := by
        refine (Finset.expect_le_expect fun η _ => hpt η).trans_eq ?_
        rw [Finset.expect_add_distrib, Finset.expect_sum_comm, Finset.expect_sum_comm]
    _ ≤ (∑ _k : Fin (N + 1), Real.exp ((N : ℝ) * (α - rademacherRate (s - ε)))) +
          (∑ _k : Fin (N + 1), Real.exp (-(Real.exp ((N : ℝ) * (ε / 2))) / 2)) :=
        add_le_add (Finset.sum_le_sum fun k _ => hHi k) (Finset.sum_le_sum fun k _ => hMid k)
    _ = _ := by simp [Nat.cast_add]

/-- Deterministic signal-vs-noise criterion for `F = Real.exp` ([Demircigil2017]): if
`∑ j, signVal (x j) * signVal (τ j) ≥ N * s` and
`∑ ν, exp (∑ j, signVal (η ν j) * signVal (τ j)) < exp (N * s - 2)`, then
`denseUpdate Real.exp (μ.insertNth x η) τ i = x i` for every neuron `i : Fin N`. -/
theorem denseUpdate_exp_eq_of_sum_lt {m N : ℕ} (μ : Fin (m + 1))
    (x τ : Fin N → Bool) (η : Fin m → Fin N → Bool) {s : ℝ}
    (hov : (N : ℝ) * s ≤ ∑ j : Fin N, signVal (x j) * signVal (τ j))
    (hnoise : ∑ ν : Fin m, Real.exp (∑ j : Fin N, signVal (η ν j) * signVal (τ j)) <
      Real.exp ((N : ℝ) * s - 2))
    (i : Fin N) :
    denseUpdate Real.exp (μ.insertNth x η) τ i = x i := by
  rw [denseUpdate_def]
  apply signRound_eq_of_mul_pos
  set c : ℝ := 1 - Real.exp (-2 : ℝ)
  have hc_pos : 0 < c := by
    dsimp [c]
    linarith [Real.exp_lt_one_iff.mpr (by norm_num : (-2 : ℝ) < 0)]
  let ξ : Fin (m + 1) → Fin N → Bool := μ.insertNth x η
  let term : (Fin N → Bool) → ℝ := fun y =>
    Real.exp (signVal (y i) + ∑ j ∈ Finset.univ.erase i, signVal (y j) * signVal (τ j)) -
      Real.exp (-signVal (y i) + ∑ j ∈ Finset.univ.erase i, signVal (y j) * signVal (τ j))
  have hfield : denseField Real.exp ξ τ i = term x + ∑ ν : Fin m, term (η ν) := by
    rw [denseField_def]
    change ∑ ν : Fin (m + 1), term (ξ ν) = _
    rw [Fin.sum_univ_succAbove _ μ]
    simp only [ξ, Fin.insertNth_apply_same, Fin.insertNth_apply_succAbove]
  have hsig : c * Real.exp ((N : ℝ) * s) ≤ signVal (x i) * term x := by
    set a₀ : ℝ := ∑ j ∈ Finset.univ.erase i, signVal (x j) * signVal (τ j)
    have h1 : signVal (x i) * term x = c * Real.exp (a₀ + 1) := by
      dsimp [term, c]
      have hexp : Real.exp (1 + a₀) - Real.exp (-1 + a₀) =
          (1 - Real.exp (-2 : ℝ)) * Real.exp (a₀ + 1) := by
        rw [sub_mul, one_mul, ← Real.exp_add]
        congr 1 <;> (congr 1; ring)
      cases x i
      · simp only [signVal_false, one_mul]
        exact hexp
      · simp only [signVal_true, neg_neg, neg_one_mul]
        linarith
    have ha₀ : (N : ℝ) * s ≤ a₀ + 1 := by
      have hsp : ∑ j : Fin N, signVal (x j) * signVal (τ j) = signVal (x i) * signVal (τ i) + a₀ :=
        (Finset.add_sum_erase _ _ (Finset.mem_univ i)).symm
      have hle1 : signVal (x i) * signVal (τ i) ≤ 1 := by cases x i <;> cases τ i <;> simp
      linarith
    rw [h1]
    exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ha₀) hc_pos.le
  have hns (ν : Fin m) : |signVal (x i) * term (η ν)| ≤
      c * Real.exp 2 * Real.exp (∑ j : Fin N, signVal (η ν j) * signVal (τ j)) := by
    rw [abs_mul, abs_signVal, one_mul]
    set a : ℝ := ∑ j ∈ Finset.univ.erase i, signVal (η ν j) * signVal (τ j)
    have hdiff : Real.exp (1 + a) - Real.exp (-1 + a) = c * Real.exp (a + 1) := by
      dsimp [c]
      rw [sub_mul, one_mul, ← Real.exp_add]
      congr 1 <;> (congr 1; ring)
    have habs : |term (η ν)| = c * Real.exp (a + 1) := by
      dsimp [term]
      have hpos : 0 ≤ c * Real.exp (a + 1) := by positivity
      cases η ν i
      · simp only [signVal_false]
        change |Real.exp (1 + a) - Real.exp (-1 + a)| = c * Real.exp (a + 1)
        rw [hdiff, abs_of_nonneg hpos]
      · simp only [signVal_true, neg_neg]
        rw [show Real.exp (-1 + a) - Real.exp (1 + a) = -(Real.exp (1 + a) - Real.exp (-1 + a))
          by ring, abs_neg, hdiff, abs_of_nonneg hpos]
    have ha : a + 1 ≤ 2 + ∑ j : Fin N, signVal (η ν j) * signVal (τ j) := by
      have hsp : ∑ j : Fin N, signVal (η ν j) * signVal (τ j) =
          signVal (η ν i) * signVal (τ i) + a :=
        (Finset.add_sum_erase _ _ (Finset.mem_univ i)).symm
      have hge : -1 ≤ signVal (η ν i) * signVal (τ i) := by cases η ν i <;> cases τ i <;> simp
      linarith
    rw [habs, mul_assoc, ← Real.exp_add]
    exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ha) hc_pos.le
  have hns_sum : |∑ ν : Fin m, signVal (x i) * term (η ν)| < c * Real.exp ((N : ℝ) * s) := by
    calc |∑ ν : Fin m, signVal (x i) * term (η ν)|
        ≤ ∑ ν : Fin m, |signVal (x i) * term (η ν)| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ ν : Fin m, c * Real.exp 2 * Real.exp (∑ j : Fin N, signVal (η ν j) * signVal (τ j)) :=
          Finset.sum_le_sum fun ν _ => hns ν
      _ = c * Real.exp 2 * ∑ ν : Fin m, Real.exp (∑ j : Fin N, signVal (η ν j) * signVal (τ j)) :=
          (Finset.mul_sum _ _ _).symm
      _ < c * Real.exp 2 * Real.exp ((N : ℝ) * s - 2) :=
          mul_lt_mul_of_pos_left hnoise (by positivity)
      _ = c * Real.exp ((N : ℝ) * s) := by
          rw [mul_assoc, ← Real.exp_add]
          congr 2
          ring
  rw [hfield, mul_add, Finset.mul_sum]
  linarith [(abs_lt.mp hns_sum).1]

private theorem tendsto_add_one_mul_exp_neg {c : ℝ} (hc : 0 < c) :
    Tendsto (fun N : ℕ => ((N : ℝ) + 1) * Real.exp (-c * (N : ℝ))) atTop (𝓝 0) := by
  have h1 : Tendsto (fun N : ℕ => (N : ℝ) * Real.exp (-c * (N : ℝ))) atTop (𝓝 0) := by
    have h := ((Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero 1).comp
      (tendsto_natCast_atTop_atTop.const_mul_atTop hc)).const_mul c⁻¹
    simp only [pow_one, mul_zero] at h
    refine h.congr fun N => ?_
    dsimp only [Function.comp_apply]
    rw [neg_mul]
    field_simp [hc.ne']
  have h2 : Tendsto (fun N : ℕ => Real.exp (-c * (N : ℝ))) atTop (𝓝 0) :=
    Real.tendsto_exp_atBot.comp
      (tendsto_natCast_atTop_atTop.const_mul_atTop_of_neg (neg_lt_zero.mpr hc))
  simpa [add_mul, one_mul] using h1.add h2

/-- **Uniform vanishing bound for [Demircigil2017], Theorem 1.3:** for any `ρ ∈ [0, 1/2)` and
`0 < α < rademacherRate (1 - 2 ρ) / 2`, there exists a sequence `B : ℕ → ℝ` with `0 ≤ B N` and
`B N → 0` such that for all sufficiently large `N`, every `M ≤ exp (α N) + 1`, and every family
of corruption maps `g : Fin M → (Fin N → Bool) → (Fin N → Bool)` staying within Hamming radius
`ρ * N`, `ℙ(∃ μ i, denseUpdate Real.exp ξ (g μ (ξ μ)) i ≠ ξ μ i) ≤ B N`. -/
theorem demircigil_exp_uniform_bound {ρ α : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1 / 2)
    (hα0 : 0 < α) (hα : α < rademacherRate (1 - 2 * ρ) / 2) :
    ∃ B : ℕ → ℝ, (∀ N, 0 ≤ B N) ∧ Tendsto B atTop (𝓝 0) ∧
      ∀ᶠ N : ℕ in atTop, ∀ (M : ℕ), (M : ℝ) ≤ Real.exp (α * (N : ℝ)) + 1 →
        ∀ (g : Fin M → (Fin N → Bool) → (Fin N → Bool)),
          (∀ μ x, (hammingDist x (g μ x) : ℝ) ≤ ρ * (N : ℝ)) →
          (𝔼 ξ : Fin M → Fin N → Bool,
            if ∃ (μ : Fin M) (i : Fin N),
                denseUpdate Real.exp ξ (g μ (ξ μ)) i ≠ ξ μ i
            then (1 : ℝ) else 0) ≤ B N := by
  set s : ℝ := 1 - 2 * ρ
  have hs0 : 0 < s := by dsimp [s]; linarith
  have hs1 : s ≤ 1 := by dsimp [s]; linarith
  have h2α : 2 * α < rademacherRate s := by linarith
  obtain ⟨δ, hδ_pos, hδ⟩ := Metric.continuousAt_iff.mp
    (continuous_rademacherRate.continuousAt (x := s)) ((rademacherRate s - 2 * α) / 2) (by linarith)
  set ε : ℝ := min (δ / 2) (min (s / 2) ((rademacherRate s / 2 - α) / 3))
  have hε0 : 0 < ε := lt_min (half_pos hδ_pos) (lt_min (half_pos hs0) (by linarith))
  have hεs : ε < s := lt_of_le_of_lt ((min_le_right _ _).trans (min_le_left _ _)) (by linarith)
  have hgap : 3 * ε ≤ rademacherRate s / 2 - α := by
    have hle : ε ≤ (rademacherRate s / 2 - α) / 3 := (min_le_right _ _).trans (min_le_right _ _)
    linarith
  have hI_gt : 2 * α < rademacherRate (s - ε) := by
    have hdist : dist (s - ε) s < δ := by
      rw [Real.dist_eq, sub_sub_cancel_left, abs_neg, abs_of_pos hε0]
      exact lt_of_le_of_lt (min_le_left _ _) (by linarith)
    have hclose := hδ hdist
    rw [Real.dist_eq] at hclose
    linarith [(abs_lt.mp hclose).1]
  set γ : ℝ := rademacherRate (s - ε) - 2 * α
  have hγ : 0 < γ := sub_pos.mpr hI_gt
  let B : ℕ → ℝ := fun N =>
    2 * (((N : ℝ) + 1) * Real.exp (-γ * (N : ℝ))) +
      2 * (((N : ℝ) + 1) * Real.exp (-(1 : ℝ) * (N : ℝ)))
  refine ⟨B, fun N => by dsimp [B]; positivity, ?_, ?_⟩
  · have t1 := (tendsto_add_one_mul_exp_neg hγ).const_mul 2
    have t2 := (tendsto_add_one_mul_exp_neg one_pos).const_mul 2
    simpa [B] using t1.add t2
  have h_emp : ∀ᶠ N : ℕ in atTop, Real.exp (1 - (N : ℝ) * ε) ≤ 1 / 2 := by
    have ht : Tendsto (fun N : ℕ => Real.exp (1 - (N : ℝ) * ε)) atTop (𝓝 0) := by
      have h1 : Tendsto (fun N : ℕ => (-ε) * (N : ℝ) + 1) atTop atBot :=
        (tendsto_natCast_atTop_atTop.const_mul_atTop_of_neg (neg_lt_zero.mpr hε0)).atBot_add
          tendsto_const_nhds
      exact (Real.tendsto_exp_atBot.comp h1).congr fun N => by
        dsimp only [Function.comp_apply]
        congr 1
        ring
    exact (ht.eventually (gt_mem_nhds (by norm_num : (0 : ℝ) < 1 / 2))).mono fun _ h => h.le
  have h_sum : ∀ᶠ N : ℕ in atTop,
      ((N : ℝ) + 2) * Real.exp 2 < Real.exp ((N : ℝ) * (ε / 2)) := by
    have ht := tendsto_add_one_mul_exp_neg (half_pos hε0)
    filter_upwards [eventually_ge_atTop 1,
      ht.eventually (gt_mem_nhds (by positivity : 0 < (2 * Real.exp 2)⁻¹))] with N hN hlt
    have hmul := mul_lt_mul_of_pos_right hlt (Real.exp_pos ((N : ℝ) * (ε / 2)))
    have hl : ((N : ℝ) + 1) * Real.exp (-(ε / 2) * (N : ℝ)) * Real.exp ((N : ℝ) * (ε / 2)) =
        (N : ℝ) + 1 := by
      rw [mul_assoc, ← Real.exp_add, show -(ε / 2) * (N : ℝ) + (N : ℝ) * (ε / 2) = 0 by ring,
        Real.exp_zero, mul_one]
    rw [hl] at hmul
    have h2 : 2 * Real.exp 2 * ((N : ℝ) + 1) < Real.exp ((N : ℝ) * (ε / 2)) := by
      have := mul_lt_mul_of_pos_left hmul (by positivity : 0 < 2 * Real.exp 2)
      rwa [← mul_assoc, mul_inv_cancel₀ (by positivity), one_mul] at this
    have hN1 : (1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
    nlinarith [Real.exp_pos 2]
  have h_dbl : ∀ᶠ N : ℕ in atTop, 2 * (α + 1) * (N : ℝ) ≤ Real.exp ((N : ℝ) * (ε / 2)) := by
    have ht := tendsto_add_one_mul_exp_neg (half_pos hε0)
    filter_upwards [ht.eventually (gt_mem_nhds (by positivity : 0 < (2 * (α + 1))⁻¹))]
      with N hlt
    have hmul := mul_lt_mul_of_pos_right hlt (Real.exp_pos ((N : ℝ) * (ε / 2)))
    have hl : ((N : ℝ) + 1) * Real.exp (-(ε / 2) * (N : ℝ)) * Real.exp ((N : ℝ) * (ε / 2)) =
        (N : ℝ) + 1 := by
      rw [mul_assoc, ← Real.exp_add, show -(ε / 2) * (N : ℝ) + (N : ℝ) * (ε / 2) = 0 by ring,
        Real.exp_zero, mul_one]
    rw [hl] at hmul
    have := mul_lt_mul_of_pos_left hmul (by positivity : 0 < 2 * (α + 1))
    rw [← mul_assoc, mul_inv_cancel₀ (by positivity), one_mul] at this
    nlinarith
  filter_upwards [eventually_ge_atTop 1, h_emp, h_sum, h_dbl] with N hN hemp hsum hdbl M hM g hg
  cases M with
  | zero =>
    simp only [IsEmpty.exists_iff, ↓reduceIte, Finset.expect_const Finset.univ_nonempty]
    dsimp [B]
    positivity
  | succ m =>
    have hm : (m : ℝ) ≤ Real.exp (α * (N : ℝ)) := by
      push_cast at hM
      linarith
    have hM2 : ((m + 1 : ℕ) : ℝ) ≤ 2 * Real.exp (α * (N : ℝ)) := by
      have : (1 : ℝ) ≤ Real.exp (α * (N : ℝ)) := Real.one_le_exp (by positivity)
      linarith
    have hsingle (μ : Fin (m + 1)) :
        (𝔼 ξ : Fin (m + 1) → Fin N → Bool,
          if ∃ i : Fin N, denseUpdate Real.exp ξ (g μ (ξ μ)) i ≠ ξ μ i then (1 : ℝ) else 0) ≤
          ((N : ℝ) + 1) * Real.exp ((N : ℝ) * (α - rademacherRate (s - ε))) +
            ((N : ℝ) + 1) * Real.exp (-(Real.exp ((N : ℝ) * (ε / 2))) / 2) := by
      let eIns : ((Fin N → Bool) × (Fin m → Fin N → Bool)) ≃ (Fin (m + 1) → Fin N → Bool) :=
        { toFun := fun p => μ.insertNth p.1 p.2
          invFun := fun ξ => (ξ μ, fun j => ξ (μ.succAbove j))
          left_inv := fun ⟨x, η⟩ => by ext <;> simp
          right_inv := fun ξ => by
            funext ν
            refine Fin.succAboveCases μ ?_ ?_ ν <;> simp }
      rw [← Fintype.expect_equiv eIns
        (fun p => if ∃ i : Fin N,
            denseUpdate Real.exp (μ.insertNth (α := fun _ => Fin N → Bool) p.1 p.2)
              (g μ ((μ.insertNth (α := fun _ => Fin N → Bool) p.1 p.2) μ)) i ≠
              (μ.insertNth (α := fun _ => Fin N → Bool) p.1 p.2) μ i then (1 : ℝ) else 0)
        (fun ξ => if ∃ i : Fin N, denseUpdate Real.exp ξ (g μ (ξ μ)) i ≠ ξ μ i
          then (1 : ℝ) else 0) (fun _ => rfl), Fintype.expect_prod_type]
      refine (Finset.expect_le_expect fun x _ => ?_).trans_eq
        (Finset.expect_const Finset.univ_nonempty _)
      refine (Finset.expect_le_expect fun η _ => ?_).trans
        (expect_sum_exp_overlap_ge_le hN (g μ x) hs1 hε0 hεs hgap hm hemp hsum)
      simp only [Fin.insertNth_apply_same]
      by_cases hη : ∃ i : Fin N, denseUpdate Real.exp (μ.insertNth x η) (g μ x) i ≠ x i
      · rw [ite_eq_left hη, ite_eq_left]
        by_contra hlt
        push Not at hlt
        obtain ⟨i, hi⟩ := hη
        have hov : (N : ℝ) * s ≤ ∑ j : Fin N, signVal (x j) * signVal (g μ x j) := by
          rw [sum_signVal_mul_signVal_eq_card_sub, Fintype.card_fin]
          dsimp [s]
          linarith [hg μ x]
        exact hi (denseUpdate_exp_eq_of_sum_lt μ x (g μ x) η hov hlt i)
      · rw [ite_eq_right hη]
        split_ifs <;> norm_num
    have hunion :
        (𝔼 ξ : Fin (m + 1) → Fin N → Bool,
          if ∃ (μ : Fin (m + 1)) (i : Fin N),
              denseUpdate Real.exp ξ (g μ (ξ μ)) i ≠ ξ μ i then (1 : ℝ) else 0) ≤
        ∑ μ : Fin (m + 1), 𝔼 ξ : Fin (m + 1) → Fin N → Bool,
          if ∃ i : Fin N, denseUpdate Real.exp ξ (g μ (ξ μ)) i ≠ ξ μ i then (1 : ℝ) else 0 := by
      rw [← Finset.expect_sum_comm]
      refine Finset.expect_le_expect fun ξ _ => ?_
      by_cases h : ∃ (μ : Fin (m + 1)) (i : Fin N), denseUpdate Real.exp ξ (g μ (ξ μ)) i ≠ ξ μ i
      · obtain ⟨μ₀, hμ₀⟩ := h
        rw [ite_eq_left ⟨μ₀, hμ₀⟩]
        calc (1 : ℝ) = if ∃ i : Fin N, denseUpdate Real.exp ξ (g μ₀ (ξ μ₀)) i ≠ ξ μ₀ i
              then 1 else 0 := by rw [ite_eq_left hμ₀]
          _ ≤ _ := Finset.single_le_sum
              (f := fun μ =>
                if ∃ i : Fin N, denseUpdate Real.exp ξ (g μ (ξ μ)) i ≠ ξ μ i then (1 : ℝ) else 0)
              (fun _ _ => by split_ifs <;> norm_num) (Finset.mem_univ μ₀)
      · rw [ite_eq_right h]
        exact Finset.sum_nonneg fun _ _ => by split_ifs <;> norm_num
    calc _ ≤ ∑ μ : Fin (m + 1), 𝔼 ξ : Fin (m + 1) → Fin N → Bool,
              if ∃ i : Fin N, denseUpdate Real.exp ξ (g μ (ξ μ)) i ≠ ξ μ i then (1 : ℝ) else 0 :=
            hunion
      _ ≤ ((m + 1 : ℕ) : ℝ) *
            (((N : ℝ) + 1) * Real.exp ((N : ℝ) * (α - rademacherRate (s - ε))) +
              ((N : ℝ) + 1) * Real.exp (-(Real.exp ((N : ℝ) * (ε / 2))) / 2)) := by
          refine (Finset.sum_le_sum fun μ _ => hsingle μ).trans_eq ?_
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ ≤ (2 * Real.exp (α * (N : ℝ))) *
            (((N : ℝ) + 1) * Real.exp ((N : ℝ) * (α - rademacherRate (s - ε))) +
              ((N : ℝ) + 1) * Real.exp (-(Real.exp ((N : ℝ) * (ε / 2))) / 2)) :=
          mul_le_mul_of_nonneg_right hM2 (by positivity)
      _ ≤ B N := by
          rw [mul_add]
          dsimp [B]
          refine add_le_add ?_ ?_
          · apply le_of_eq
            calc 2 * Real.exp (α * (N : ℝ)) *
                  (((N : ℝ) + 1) * Real.exp ((N : ℝ) * (α - rademacherRate (s - ε))))
                = 2 * (((N : ℝ) + 1) *
                    (Real.exp (α * (N : ℝ)) *
                      Real.exp ((N : ℝ) * (α - rademacherRate (s - ε))))) := by ring
              _ = 2 * (((N : ℝ) + 1) * Real.exp (-γ * (N : ℝ))) := by
                  rw [← Real.exp_add]
                  congr 3
                  dsimp [γ]
                  ring
          · calc 2 * Real.exp (α * (N : ℝ)) *
                  (((N : ℝ) + 1) * Real.exp (-(Real.exp ((N : ℝ) * (ε / 2))) / 2))
                = 2 * (((N : ℝ) + 1) *
                    Real.exp (α * (N : ℝ) + -(Real.exp ((N : ℝ) * (ε / 2))) / 2)) := by
                  rw [Real.exp_add]
                  ring
              _ ≤ 2 * (((N : ℝ) + 1) * Real.exp (-(1 : ℝ) * (N : ℝ))) :=
                  mul_le_mul_of_nonneg_left
                    (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by linarith))
                      (by positivity)) (by norm_num)

/-- **Demircigil et al. (2017), Theorem 1.3 ([Demircigil2017]):** for `ρ ∈ [0, 1/2)`,
`0 < α < rademacherRate (1 - 2 ρ) / 2`, `M(N) ≤ exp (α N) + 1` eventually (in particular
`M(N) = ⌊exp (α N)⌋₊ + 1`), and any probes `g N μ (ξ μ)` within Hamming radius `ρ * N` depending
only on `ξ μ`, all `M(N)` patterns are simultaneously recovered in one synchronous step
`denseUpdate Real.exp` with probability tending to `1`. -/
theorem demircigil_exp_recovery_tendsto_zero {ρ α : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1 / 2)
    (hα0 : 0 < α) (hα : α < rademacherRate (1 - 2 * ρ) / 2)
    {M : ℕ → ℕ} (hM : ∀ᶠ N : ℕ in atTop, (M N : ℝ) ≤ Real.exp (α * (N : ℝ)) + 1)
    (g : ∀ N, Fin (M N) → (Fin N → Bool) → (Fin N → Bool))
    (hg : ∀ N μ x, (hammingDist x (g N μ x) : ℝ) ≤ ρ * (N : ℝ)) :
    Tendsto (fun N : ℕ =>
      𝔼 ξ : Fin (M N) → Fin N → Bool,
        if ∃ (μ : Fin (M N)) (i : Fin N),
            denseUpdate Real.exp ξ (g N μ (ξ μ)) i ≠ ξ μ i
        then (1 : ℝ) else 0) atTop (𝓝 0) := by
  obtain ⟨B, _, hB_lim, hB_ev⟩ := demircigil_exp_uniform_bound hρ0 hρ1 hα0 hα
  refine squeeze_zero' (Eventually.of_forall fun _ =>
    Finset.expect_nonneg fun _ _ => by split_ifs <;> norm_num) ?_ hB_lim
  filter_upwards [hB_ev, hM] with N hBN hMN
  exact hBN (M N) hMN (g N) (hg N)

/-- **Demircigil et al. (2017), Remark 1.4 (`ρ = 0`, [Demircigil2017]):** for
`0 < α < Real.log 2 / 2` and `M(N) ≤ exp (α N) + 1` eventually, all `M(N)` stored patterns are
simultaneously fixed points of `denseUpdate Real.exp` with probability tending to `1`. -/
theorem demircigil_exp_all_stability_tendsto_zero {α : ℝ}
    (hα0 : 0 < α) (hα : α < Real.log 2 / 2)
    {M : ℕ → ℕ} (hM : ∀ᶠ N : ℕ in atTop, (M N : ℝ) ≤ Real.exp (α * (N : ℝ)) + 1) :
    Tendsto (fun N : ℕ =>
      𝔼 ξ : Fin (M N) → Fin N → Bool,
        if ∃ (μ : Fin (M N)) (i : Fin N),
            denseUpdate Real.exp ξ (ξ μ) i ≠ ξ μ i
        then (1 : ℝ) else 0) atTop (𝓝 0) :=
  demircigil_exp_recovery_tendsto_zero le_rfl (by norm_num) hα0
    (by simpa [rademacherRate_one] using hα) hM (fun _ _ => id) (fun _ _ x => by simp)

/-! ### Non-vacuity witness -/

/-- Witness: for `α = 1 / 4 < log 2 / 2` and `M(N) = ⌊exp (N / 4)⌋₊ + 1`, all stored patterns are
simultaneously fixed points of `denseUpdate Real.exp` with probability tending to `1`. -/
private example :
    Tendsto (fun N : ℕ =>
      𝔼 ξ : Fin (⌊Real.exp ((1 / 4 : ℝ) * (N : ℝ))⌋₊ + 1) → Fin N → Bool,
        if ∃ (μ : Fin (⌊Real.exp ((1 / 4 : ℝ) * (N : ℝ))⌋₊ + 1)) (i : Fin N),
            denseUpdate Real.exp ξ (ξ μ) i ≠ ξ μ i
        then (1 : ℝ) else 0) atTop (𝓝 0) := by
  have hlog2 : (1 / 2 : ℝ) < Real.log 2 := by
    rw [← Real.exp_lt_exp, Real.exp_log (by norm_num : (0 : ℝ) < 2)]
    have h1 := Real.exp_bound (x := (1 / 2 : ℝ)) (by norm_num) (n := 4) (by norm_num)
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_zero] at h1
    norm_num [Nat.factorial] at h1
    linarith [(abs_le.mp h1).2]
  refine demircigil_exp_all_stability_tendsto_zero (α := 1 / 4) (by norm_num) (by linarith) ?_
  filter_upwards with N
  push_cast
  linarith [Nat.floor_le (Real.exp_pos ((1 / 4 : ℝ) * (N : ℝ))).le]

end Cslib.MachineLearning.Hopfield.DenseAM
