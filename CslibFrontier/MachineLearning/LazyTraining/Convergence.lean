/-
Copyright (c) 2026 Google LLC. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Will Oursler
-/

module
-- upstream: candidate

public import CslibFrontier.Init
public import CslibFrontier.MachineLearning.LazyTraining.Basic
public import Mathlib.Analysis.Asymptotics.Defs
public import Mathlib.Analysis.Convex.Strong.Basic
public import Mathlib.Analysis.SpecialFunctions.Exp
public import Mathlib.Order.Filter.Extr
import CslibFrontier.Foundations.Analysis.Calculus.LipschitzDeriv
import CslibFrontier.Foundations.Analysis.Convex.FirstOrder
import CslibFrontier.Foundations.Analysis.Convex.Strong
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.ODE.Gronwall
import Mathlib.Tactic.Abel
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Lazy Training: Convergence and Finite-Horizon Trajectory Comparison

Formalizes exponential convergence of strongly convex gradient flows in time-dependent metrics
(including the linearized lazy-training flow) and finite-horizon trajectory comparison between the
rescaled nonlinear gradient flow and its linearized counterpart, following Chizat, Oyallon, and
Bach [ChizatOyallonBach2019] (no specific theorem number or locator claimed).

## Main results

* `Cslib.MachineLearning.LazyTraining.stronglyConvex_flow_obj_le`,
  `stronglyConvex_flow_dist_le`: Polyak–Łojasiewicz exponential decay of objective excess and
  iterate distance for a strongly convex gradient flow in a time-dependent coercive metric on a
  real Hilbert space.
* `Cslib.MachineLearning.LazyTraining.linFlow_exp_conv`: exponential convergence of the
  linearized rescaled gradient flow `IsLinFlow` when `Dh(w₀)*` is bounded below by `σmin`.
* `Cslib.MachineLearning.LazyTraining.flow_displacement_le_div`: `O(1 / α)` parameter
  displacement bound on `[0, T]` when `h w₀ = 0`.
* `Cslib.MachineLearning.LazyTraining.finiteHorizon_comparison`: non-asymptotic finite-horizon
  comparison giving `α`-independent constants `Cw, Cy, Cd ≥ 0` such that for all `α ≥ 1` and
  `t ∈ [0, T]`, `‖w t - w₀‖ ≤ Cw / α`,
  `‖α • h (w t) - α • linModel h w₀ (wbar t)‖ ≤ Cy / α`, and `‖w t - wbar t‖ ≤ Cd / α²`.
* `Cslib.MachineLearning.LazyTraining.finiteHorizon_isBigO`: `IsBigO` / `sSup` asymptotic form
  as `α → ∞`, with boundedness of all three suprema on `[0, T]`.

## References

* [L. Chizat, E. Oyallon, and F. Bach, *On Lazy Training in Differentiable
  Programming*][ChizatOyallonBach2019], NeurIPS 2019.
-/

public noncomputable section

open Asymptotics Filter Metric Set
open scoped InnerProductSpace NNReal Topology

namespace Cslib.MachineLearning.LazyTraining

/-! ## Strongly convex gradient flows and linearized convergence -/

section StronglyConvexFlow

variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]

/-- Objective-excess exponential decay for a strongly convex gradient flow in a time-dependent
metric on a real Hilbert space: if `R` is differentiable and `m`-strongly convex (`m > 0`) on
`univ`, and `y` solves `y'(t) = -Σ(t) ∇R(y(t))` on `[0, T]` with `lam * ‖v‖² ≤ ⟪Σ(t) v, v⟫`
(`lam ≥ 0`), then `R(y(t)) - R(y*) ≤ exp(-2 m lam t) * (R(y(0)) - R(y*))` for every `y* : F` and
`t ∈ [0, T]`. -/
theorem stronglyConvex_flow_obj_le {R : F → ℝ} {m lam T : ℝ} (ystar : F)
    {Sig : ℝ → F →L[ℝ] F} {y : ℝ → F}
    (hm : 0 < m) (hlam : 0 ≤ lam)
    (hdiff : Differentiable ℝ R)
    (hsc : StrongConvexOn (univ : Set F) m R)
    (hSig : ∀ t ∈ Icc (0 : ℝ) T, ∀ v : F, lam * ‖v‖ ^ 2 ≤ ⟪Sig t v, v⟫_ℝ)
    (hyd : ∀ t ∈ Icc (0 : ℝ) T, HasDerivWithinAt y (-(Sig t (gradient R (y t)))) (Icc 0 T) t)
    {t : ℝ} (ht : t ∈ Icc 0 T) :
    R (y t) - R ystar ≤ Real.exp (-2 * m * lam * t) * (R (y 0) - R ystar) := by
  let ψ : ℝ → ℝ := fun r => Real.exp (2 * m * lam * r) * (R (y r) - R ystar)
  have hψd : ∀ r ∈ Icc (0 : ℝ) T, HasDerivWithinAt ψ
      (Real.exp (2 * m * lam * r) *
        (2 * m * lam * (R (y r) - R ystar) -
          ⟪Sig r (gradient R (y r)), gradient R (y r)⟫_ℝ)) (Icc 0 T) r := fun r hr => by
    have he := ((hasDerivAt_id r).const_mul (2 * m * lam)).exp.hasDerivWithinAt (s := Icc 0 T)
    have hR := ((hasGradientAt_iff_hasFDerivAt.mp (hdiff (y r)).hasGradientAt).comp_hasDerivWithinAt
      r (hyd r hr)).sub_const (R ystar)
    refine (he.mul hR).congr_deriv ?_
    simp only [InnerProductSpace.toDual_apply_apply, inner_neg_right, real_inner_comm, id_eq,
      Function.comp_apply]
    ring
  have hanti : AntitoneOn ψ (Icc 0 T) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc 0 T)
      (fun r hr => (hψd r hr).continuousWithinAt)
      (fun r hr => (hψd r (interior_subset hr)).differentiableWithinAt.mono interior_subset)
      fun r hr => ?_
    rw [interior_Icc] at hr
    have hrT := Ioo_subset_Icc_self hr
    rw [((hψd r hrT).hasDerivAt (Icc_mem_nhds hr.1 hr.2)).deriv]
    have hfo := hsc.add_inner_add_le_of_hasGradientAt (mem_univ (y r)) (mem_univ ystar)
      (hdiff (y r)).hasGradientAt
    have hcs := neg_le_of_abs_le (abs_real_inner_le_norm (gradient R (y r)) (ystar - y r))
    have h1 : R (y r) - R ystar ≤
        ‖gradient R (y r)‖ * ‖ystar - y r‖ - m / 2 * ‖ystar - y r‖ ^ 2 := by
      linarith
    have hpl : 2 * m * (R (y r) - R ystar) ≤ ‖gradient R (y r)‖ ^ 2 := by
      nlinarith [mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ 2 * m),
        sq_nonneg (m * ‖ystar - y r‖ - ‖gradient R (y r)‖)]
    have hco := hSig r hrT (gradient R (y r))
    have hinner : 2 * m * lam * (R (y r) - R ystar) -
        ⟪Sig r (gradient R (y r)), gradient R (y r)⟫_ℝ ≤ 0 := by
      nlinarith [mul_le_mul_of_nonneg_left hpl hlam]
    exact mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos _).le hinner
  have hψle : ψ t ≤ ψ 0 := hanti ⟨le_rfl, ht.1.trans ht.2⟩ ht ht.1
  dsimp only [ψ] at hψle
  simp only [mul_zero, Real.exp_zero, one_mul] at hψle
  have hmul := mul_le_mul_of_nonneg_left hψle (Real.exp_pos (-2 * m * lam * t)).le
  rwa [← mul_assoc, ← Real.exp_add,
    show -2 * m * lam * t + 2 * m * lam * t = 0 by ring, Real.exp_zero, one_mul] at hmul

/-- Iterate-distance exponential decay for a strongly convex gradient flow in a time-dependent
metric on a real Hilbert space: if `R` is differentiable, `m`-strongly convex (`m > 0`) on `univ`
with `M`-Lipschitz gradient, `y*` is a global minimizer, and `y` solves `y'(t) = -Σ(t) ∇R(y(t))`
on `[0, T]` with `lam * ‖v‖² ≤ ⟪Σ(t) v, v⟫` (`lam ≥ 0`), then
`‖y(t) - y*‖ ≤ √(M / m) * ‖y(0) - y*‖ * exp(-m lam t)` for all `t ∈ [0, T]`. -/
theorem stronglyConvex_flow_dist_le {R : F → ℝ} {m lam T : ℝ} {M : ℝ≥0} {ystar : F}
    {Sig : ℝ → F →L[ℝ] F} {y : ℝ → F}
    (hm : 0 < m) (hlam : 0 ≤ lam)
    (hdiff : Differentiable ℝ R)
    (hsc : StrongConvexOn (univ : Set F) m R)
    (hlip : LipschitzWith M (gradient R))
    (hmin : IsMinOn R univ ystar)
    (hSig : ∀ t ∈ Icc (0 : ℝ) T, ∀ v : F, lam * ‖v‖ ^ 2 ≤ ⟪Sig t v, v⟫_ℝ)
    (hyd : ∀ t ∈ Icc (0 : ℝ) T, HasDerivWithinAt y (-(Sig t (gradient R (y t)))) (Icc 0 T) t)
    {t : ℝ} (ht : t ∈ Icc 0 T) :
    ‖y t - ystar‖ ≤ Real.sqrt ((M : ℝ) / m) * ‖y 0 - ystar‖ * Real.exp (-m * lam * t) := by
  have hRle := stronglyConvex_flow_obj_le ystar hm hlam hdiff hsc hSig hyd ht
  have hlow : m / 2 * ‖y t - ystar‖ ^ 2 ≤ R (y t) - R ystar := by
    linarith [Cslib.ForMathlib.StrongConvexOn.add_le_of_isMinOn hsc (mem_univ ystar) hmin
      (mem_univ (y t))]
  have hfd0 : InnerProductSpace.toDual ℝ F (gradient R ystar) = 0 := by
    rw [← (hasGradientAt_iff_hasFDerivAt.mp (hdiff ystar).hasGradientAt).fderiv]
    exact (hmin.isLocalMin univ_mem).fderiv_eq_zero
  have hRlip_fd : LipschitzWith M (fun x => InnerProductSpace.toDual ℝ F (gradient R x)) :=
    LipschitzWith.of_dist_le_mul fun x y => by
      simpa only [LinearIsometryEquiv.dist_map] using hlip.dist_le_mul x y
  have hup : R (y 0) - R ystar ≤ (M : ℝ) / 2 * ‖y 0 - ystar‖ ^ 2 := by
    have h1 := Cslib.ForMathlib.image_le_of_lipschitzWith_hasFDerivAt
      (fun x => hasGradientAt_iff_hasFDerivAt.mp (hdiff x).hasGradientAt) hRlip_fd ystar (y 0)
    rw [hfd0] at h1
    change R (y 0) ≤ R ystar + 0 + (M : ℝ) / 2 * ‖y 0 - ystar‖ ^ 2 at h1
    linarith
  have hsq : ‖y t - ystar‖ ^ 2 ≤
      ((M : ℝ) / m) * ‖y 0 - ystar‖ ^ 2 * (Real.exp (-m * lam * t)) ^ 2 := by
    have h1 : m / 2 * ‖y t - ystar‖ ^ 2 ≤
        Real.exp (-2 * m * lam * t) * ((M : ℝ) / 2 * ‖y 0 - ystar‖ ^ 2) :=
      hlow.trans (hRle.trans (mul_le_mul_of_nonneg_left hup (Real.exp_pos _).le))
    have hexp : Real.exp (-2 * m * lam * t) = (Real.exp (-m * lam * t)) ^ 2 := by
      rw [← Real.exp_natCast_mul]
      congr 1
      push_cast
      ring
    rw [hexp] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ 2 / m)
    have hl : 2 / m * (m / 2 * ‖y t - ystar‖ ^ 2) = ‖y t - ystar‖ ^ 2 := by
      field_simp [hm.ne']
    have hr : 2 / m * (Real.exp (-m * lam * t) ^ 2 * ((M : ℝ) / 2 * ‖y 0 - ystar‖ ^ 2)) =
        (M : ℝ) / m * ‖y 0 - ystar‖ ^ 2 * Real.exp (-m * lam * t) ^ 2 := by
      field_simp [hm.ne']
    linarith
  calc ‖y t - ystar‖ = Real.sqrt (‖y t - ystar‖ ^ 2) := (Real.sqrt_sq (norm_nonneg _)).symm
    _ ≤ Real.sqrt (((M : ℝ) / m) * ‖y 0 - ystar‖ ^ 2 * (Real.exp (-m * lam * t)) ^ 2) :=
        Real.sqrt_le_sqrt hsq
    _ = Real.sqrt ((M : ℝ) / m) * ‖y 0 - ystar‖ * Real.exp (-m * lam * t) := by
        rw [Real.sqrt_mul (by positivity), Real.sqrt_mul (by positivity),
          Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (Real.exp_pos _).le]

/-- Exponential convergence of the linearized rescaled gradient flow `IsLinFlow` when `R` is
`m`-strongly convex (`m > 0`) with `M`-Lipschitz gradient and `‖Dh(w₀)* v‖ ≥ σmin ‖v‖`
(`σmin ≥ 0`): for any `α ≠ 0` and `t ≥ 0`, both the objective excess and output residual decay
exponentially at rate `m * σmin²`. -/
theorem linFlow_exp_conv {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [CompleteSpace E] {R : F → ℝ} {h : E → F} {w₀ : E} {ystar : F} {m σmin α : ℝ} {M : ℝ≥0}
    (hm : 0 < m) (hσ : 0 ≤ σmin) (hα : α ≠ 0)
    (hdiff : Differentiable ℝ R)
    (hsc : StrongConvexOn (univ : Set F) m R)
    (hlip : LipschitzWith M (gradient R))
    (hmin : IsMinOn R univ ystar)
    (hσ_le : ∀ v : F, σmin * ‖v‖ ≤ ‖ContinuousLinearMap.adjoint (fderiv ℝ h w₀) v‖)
    {wbar : ℝ → E} (hwb : IsLinFlow R h w₀ α wbar) {t : ℝ} (ht : 0 ≤ t) :
    R (α • linModel h w₀ (wbar t)) - R ystar ≤
      Real.exp (-2 * m * σmin ^ 2 * t) * (R (α • h w₀) - R ystar) ∧
    ‖α • linModel h w₀ (wbar t) - ystar‖ ≤
      Real.sqrt ((M : ℝ) / m) * ‖α • h w₀ - ystar‖ * Real.exp (-m * σmin ^ 2 * t) := by
  have hSig : ∀ _s ∈ Icc (0 : ℝ) t, ∀ v : F,
      σmin ^ 2 * ‖v‖ ^ 2 ≤ ⟪tangentKernel h w₀ v, v⟫_ℝ := fun _ _ v => by
    rw [tangentKernel_inner_self, ← mul_pow]
    exact pow_le_pow_left₀ (mul_nonneg hσ (norm_nonneg v)) (hσ_le v) 2
  obtain ⟨hwb0, hwbd⟩ := (isLinFlow_iff R h w₀ α wbar).mp hwb
  have hyd : ∀ s ∈ Icc (0 : ℝ) t,
      HasDerivWithinAt (fun r => α • linModel h w₀ (wbar r))
        (-tangentKernel h w₀ (gradient R (α • linModel h w₀ (wbar s)))) (Icc 0 t) s :=
    fun s hs => lin_output_hasDerivWithinAt hα ((hwbd s hs.1).mono Icc_subset_Ici_self)
  have h1 := stronglyConvex_flow_obj_le ystar hm (sq_nonneg σmin) hdiff hsc hSig hyd
    (right_mem_Icc.mpr ht)
  have h2 := stronglyConvex_flow_dist_le hm (sq_nonneg σmin) hdiff hsc hlip hmin hSig hyd
    (right_mem_Icc.mpr ht)
  simpa only [hwb0, linModel_def, sub_self, map_zero, add_zero] using And.intro h1 h2

end StronglyConvexFlow

/-! ## Finite-horizon lazy-vs-linearized trajectory comparison -/

section FiniteHorizon

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]

/-- `O(1 / α)` displacement bound on `[0, T]` when `h w₀ = 0`: under `BasicAssumptions`, every
rescaled gradient flow on `[0, T]` with `α ≥ 0` satisfies `‖w t - w₀‖ ≤ √(T * R 0) / α`.
At `α = 0`, both sides evaluate to `0`. -/
theorem flow_displacement_le_div {R : F → ℝ} {h : E → F} {w₀ : E} {α T : ℝ} {w : ℝ → E}
    (hA : BasicAssumptions R h) (hh0 : h w₀ = 0) (hα : 0 ≤ α)
    (hw : IsFlowOn R h w₀ α T w) {t : ℝ} (ht : t ∈ Icc 0 T) :
    ‖w t - w₀‖ ≤ Real.sqrt (T * R 0) / α := by
  obtain ⟨_, hRlip⟩ := hA.R_grad_lip
  have h1 := flow_displacement_le_sqrt hA.R_nonneg hA.h_diff hA.h_fderiv_locLip.continuous
    hA.R_diff hRlip.continuous hw ht
  rcases hα.eq_or_lt with rfl | hαpos
  · simpa only [scaledObj_def, zero_pow two_ne_zero, inv_zero, zero_mul, mul_zero,
      Real.sqrt_zero, div_zero] using h1
  have hF0 : scaledObj R h α w₀ = R 0 / α ^ 2 := by
    rw [scaledObj_def, hh0, smul_zero, div_eq_inv_mul]
  rw [hF0] at h1
  have h2 : t * (R 0 / α ^ 2) ≤ (T * R 0) / α ^ 2 := by
    rw [mul_div_assoc']
    exact div_le_div_of_nonneg_right
      (mul_le_mul_of_nonneg_right ht.2 (hA.R_nonneg 0)) (sq_nonneg α)
  calc ‖w t - w₀‖ ≤ Real.sqrt ((T * R 0) / α ^ 2) := h1.trans (Real.sqrt_le_sqrt h2)
    _ = Real.sqrt (T * R 0) / α := by
        rw [Real.sqrt_div (mul_nonneg (ht.1.trans ht.2) (hA.R_nonneg 0)), Real.sqrt_sq hα]

private theorem gronwallBound_zero_div (K c α t : ℝ) :
    gronwallBound 0 K (c / α) t = gronwallBound 0 K c t / α := by
  unfold gronwallBound
  split_ifs
  · ring
  · ring

private theorem finiteHorizon_output_diff_le {R : F → ℝ} {h : E → F} {w₀ : E}
    {T α Cw Lh LDh Bg : ℝ} {LR : ℝ≥0} {w wbar : ℝ → E}
    (hA : BasicAssumptions R h) (hRlip : LipschitzWith LR (gradient R))
    (hα : 0 < α) (hCw : 0 ≤ Cw) (hLh : 0 ≤ Lh) (hLDh : 0 ≤ LDh) (hBg : 0 ≤ Bg)
    (hDh0 : ‖fderiv ℝ h w₀‖ ≤ Lh)
    (hDhbdd : ∀ t ∈ Icc (0 : ℝ) T, ‖fderiv ℝ h (w t)‖ ≤ Lh)
    (hDhlip : ∀ t ∈ Icc (0 : ℝ) T, ‖fderiv ℝ h (w t) - fderiv ℝ h w₀‖ ≤ LDh * (Cw / α))
    (hgbdd : ∀ t ∈ Icc (0 : ℝ) T, ‖gradient R (α • h (w t))‖ ≤ Bg)
    (hw : IsFlow R h w₀ α w) (hwb : IsLinFlow R h w₀ α wbar) {t : ℝ} (ht : t ∈ Icc 0 T) :
    ‖α • h (w t) - α • linModel h w₀ (wbar t)‖ ≤
      gronwallBound 0 (Lh ^ 2 * (LR : ℝ)) (2 * Lh * LDh * Cw * Bg) T / α := by
  let y : ℝ → F := fun s => α • h (w s)
  let yb : ℝ → F := fun s => α • linModel h w₀ (wbar s)
  let f' : ℝ → F := fun s =>
    -tangentKernel h (w s) (gradient R (y s)) - (-tangentKernel h w₀ (gradient R (yb s)))
  obtain ⟨hw0, _⟩ := (isFlow_iff R h w₀ α w).mp hw
  obtain ⟨hwb0, hwbd⟩ := (isLinFlow_iff R h w₀ α wbar).mp hwb
  obtain ⟨_, hwd⟩ := (isFlowOn_iff R h w₀ α T w).mp (hw.on_Icc T)
  have hfd : ∀ s ∈ Icc (0 : ℝ) T, HasDerivWithinAt (fun r => y r - yb r) (f' s) (Icc 0 T) s :=
    fun s hs =>
      (output_hasDerivWithinAt hα.ne' (hA.h_diff _) (hwd s hs)).sub
        (lin_output_hasDerivWithinAt hα.ne' ((hwbd s hs.1).mono Icc_subset_Ici_self))
  have hbd : ∀ s ∈ Ico (0 : ℝ) T,
      ‖f' s‖ ≤ (Lh ^ 2 * (LR : ℝ)) * ‖y s - yb s‖ + (2 * Lh * LDh * Cw * Bg) / α := fun s hs => by
    have hsT := Ico_subset_Icc_self hs
    have hsplit : f' s =
        -((tangentKernel h (w s) - tangentKernel h w₀) (gradient R (y s)) +
          tangentKernel h w₀ (gradient R (y s) - gradient R (yb s))) := by
      have hsub : (tangentKernel h (w s) - tangentKernel h w₀) (gradient R (y s)) =
          tangentKernel h (w s) (gradient R (y s)) - tangentKernel h w₀ (gradient R (y s)) := rfl
      simp only [f', hsub, map_sub]
      abel
    rw [hsplit, norm_neg]
    have hSig : ‖tangentKernel h (w s) - tangentKernel h w₀‖ ≤ 2 * Lh * (LDh * (Cw / α)) :=
      (tangentKernel_norm_sub_le h (w s) w₀).trans
        ((mul_le_mul (add_le_add (hDhbdd s hsT) hDh0) (hDhlip s hsT) (norm_nonneg _)
          (by positivity)).trans_eq (by ring))
    have ht1 : ‖(tangentKernel h (w s) - tangentKernel h w₀) (gradient R (y s))‖ ≤
        (2 * Lh * LDh * Cw * Bg) / α :=
      ((ContinuousLinearMap.le_opNorm _ _).trans
        (mul_le_mul hSig (hgbdd s hsT) (norm_nonneg _) (by positivity))).trans_eq (by ring)
    have hRdiff : ‖gradient R (y s) - gradient R (yb s)‖ ≤ (LR : ℝ) * ‖y s - yb s‖ := by
      simpa only [dist_eq_norm] using hRlip.dist_le_mul (y s) (yb s)
    have ht2 : ‖tangentKernel h w₀ (gradient R (y s) - gradient R (yb s))‖ ≤
        (Lh ^ 2 * (LR : ℝ)) * ‖y s - yb s‖ := by
      have h0 : ‖tangentKernel h w₀‖ ≤ Lh ^ 2 := by
        rw [tangentKernel_norm_eq]
        exact pow_le_pow_left₀ (norm_nonneg _) hDh0 2
      exact ((ContinuousLinearMap.le_opNorm _ _).trans
        (mul_le_mul h0 hRdiff (norm_nonneg _) (sq_nonneg _))).trans_eq (by ring)
    linarith [norm_add_le ((tangentKernel h (w s) - tangentKernel h w₀) (gradient R (y s)))
      (tangentKernel h w₀ (gradient R (y s) - gradient R (yb s)))]
  have hgr := norm_le_gronwallBound_of_norm_deriv_right_le (f := fun s => y s - yb s) (f' := f')
    (δ := 0) (fun s hs => (hfd s hs).continuousWithinAt)
    (fun s hs => (hfd s (Ico_subset_Icc_self hs)).mono_of_mem_nhdsWithin (Icc_mem_nhdsGE_of_mem hs))
    (by simp [y, yb, hw0, hwb0, linModel_def]) hbd t ht
  rw [sub_zero, gronwallBound_zero_div] at hgr
  exact hgr.trans (div_le_div_of_nonneg_right
    (gronwallBound_mono le_rfl (by positivity) (by positivity) ht.2) hα.le)

private theorem finiteHorizon_param_diff_le {R : F → ℝ} {h : E → F} {w₀ : E}
    {T α Cw Lh LDh Bg Cy : ℝ} {LR : ℝ≥0} {w wbar : ℝ → E}
    (hRlip : LipschitzWith LR (gradient R))
    (hα : 0 < α) (hCw : 0 ≤ Cw) (hLh : 0 ≤ Lh) (hLDh : 0 ≤ LDh) (hBg : 0 ≤ Bg) (hCy : 0 ≤ Cy)
    (hDh0 : ‖fderiv ℝ h w₀‖ ≤ Lh)
    (hDhlip : ∀ t ∈ Icc (0 : ℝ) T, ‖fderiv ℝ h (w t) - fderiv ℝ h w₀‖ ≤ LDh * (Cw / α))
    (hgbdd : ∀ t ∈ Icc (0 : ℝ) T, ‖gradient R (α • h (w t))‖ ≤ Bg)
    (hybd : ∀ t ∈ Icc (0 : ℝ) T, ‖α • h (w t) - α • linModel h w₀ (wbar t)‖ ≤ Cy / α)
    (hw : IsFlow R h w₀ α w) (hwb : IsLinFlow R h w₀ α wbar) {t : ℝ} (ht : t ∈ Icc 0 T) :
    ‖w t - wbar t‖ ≤ T * (LDh * Cw * Bg + Lh * (LR : ℝ) * Cy) / α ^ 2 := by
  let Mv : ℝ := (LDh * Cw * Bg + Lh * (LR : ℝ) * Cy) / α ^ 2
  have hpt : ∀ s ∈ Ico (0 : ℝ) T,
      ‖flowVel R h α (w s) - linFlowVel R h w₀ α (wbar s)‖ ≤ Mv := fun s hs => by
    have hsT := Ico_subset_Icc_self hs
    set As := ContinuousLinearMap.adjoint (fderiv ℝ h (w s))
    set A0 := ContinuousLinearMap.adjoint (fderiv ℝ h w₀)
    have hsp : flowVel R h α (w s) - linFlowVel R h w₀ α (wbar s) =
        -(α⁻¹ • ((As - A0) (gradient R (α • h (w s))) +
          A0 (gradient R (α • h (w s)) - gradient R (α • linModel h w₀ (wbar s))))) := by
      have hsub : (As - A0) (gradient R (α • h (w s))) =
          As (gradient R (α • h (w s))) - A0 (gradient R (α • h (w s))) := rfl
      simp only [flowVel_def, linFlowVel_def, hsub, As, A0, map_sub, smul_add, smul_sub]
      abel
    rw [hsp, norm_neg, norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hα.le)]
    have h1 : ‖(As - A0) (gradient R (α • h (w s)))‖ ≤ LDh * Cw * Bg / α := by
      have hna : ‖As - A0‖ = ‖fderiv ℝ h (w s) - fderiv ℝ h w₀‖ := by
        rw [show As - A0 = ContinuousLinearMap.adjoint (fderiv ℝ h (w s) - fderiv ℝ h w₀) from
          (map_sub _ _ _).symm, LinearIsometryEquiv.norm_map]
      exact ((ContinuousLinearMap.le_opNorm _ _).trans_eq (by rw [hna])).trans
        ((mul_le_mul (hDhlip s hsT) (hgbdd s hsT) (norm_nonneg _) (by positivity)).trans_eq
          (by ring))
    have h2 : ‖A0 (gradient R (α • h (w s)) - gradient R (α • linModel h w₀ (wbar s)))‖ ≤
        Lh * (LR : ℝ) * Cy / α := by
      have hRdiff : ‖gradient R (α • h (w s)) - gradient R (α • linModel h w₀ (wbar s))‖ ≤
          (LR : ℝ) * (Cy / α) := by
        simpa only [dist_eq_norm] using
          (hRlip.dist_le_mul (α • h (w s)) (α • linModel h w₀ (wbar s))).trans
            (mul_le_mul_of_nonneg_left
              (by simpa only [dist_eq_norm] using hybd s hsT) LR.coe_nonneg)
      have hna : ‖A0‖ = ‖fderiv ℝ h w₀‖ := LinearIsometryEquiv.norm_map _ _
      exact ((ContinuousLinearMap.le_opNorm _ _).trans_eq (by rw [hna])).trans
        ((mul_le_mul hDh0 hRdiff (norm_nonneg _) hLh).trans_eq (by ring))
    refine (mul_le_mul_of_nonneg_left ((norm_add_le _ _).trans (add_le_add h1 h2))
      (inv_nonneg.mpr hα.le)).trans_eq ?_
    dsimp only [Mv]
    field_simp [hα.ne']
  obtain ⟨hw0, _⟩ := (isFlow_iff R h w₀ α w).mp hw
  obtain ⟨hwb0, hwbd⟩ := (isLinFlow_iff R h w₀ α wbar).mp hwb
  obtain ⟨_, hwd⟩ := (isFlowOn_iff R h w₀ α T w).mp (hw.on_Icc T)
  have hmvt := norm_image_sub_le_of_norm_deriv_le_segment' (f := fun s => w s - wbar s)
    (fun s hs => (hwd s hs).sub ((hwbd s hs.1).mono Icc_subset_Ici_self))
    hpt t ht
  simp only [hw0, hwb0, sub_self, sub_zero] at hmvt
  refine (hmvt.trans (mul_le_mul_of_nonneg_left ht.2 (by positivity))).trans_eq ?_
  dsimp only [Mv]
  ring

/-- Non-asymptotic finite-horizon lazy-vs-linearized trajectory comparison, following
[ChizatOyallonBach2019]: under `BasicAssumptions` with `h w₀ = 0` on a finite-dimensional
parameter space `E`, for any `T : ℝ` there exist `α`-independent constants `Cw, Cy, Cd ≥ 0` such
that for all `α ≥ 1`, any rescaled flow `IsFlow` `w` and linearized flow `IsLinFlow` `wbar`, and
every `t ∈ [0, T]`, `‖w t - w₀‖ ≤ Cw / α`,
`‖α • h (w t) - α • linModel h w₀ (wbar t)‖ ≤ Cy / α`, and `‖w t - wbar t‖ ≤ Cd / α²`. -/
theorem finiteHorizon_comparison [FiniteDimensional ℝ E] {R : F → ℝ} {h : E → F}
    (hA : BasicAssumptions R h) {w₀ : E} (hh0 : h w₀ = 0) (T : ℝ) :
    ∃ Cw Cy Cd : ℝ, 0 ≤ Cw ∧ 0 ≤ Cy ∧ 0 ≤ Cd ∧
      ∀ {α : ℝ}, 1 ≤ α →
      ∀ {w wbar : ℝ → E}, IsFlow R h w₀ α w → IsLinFlow R h w₀ α wbar →
      ∀ t ∈ Icc (0 : ℝ) T,
        ‖w t - w₀‖ ≤ Cw / α ∧
        ‖α • h (w t) - α • linModel h w₀ (wbar t)‖ ≤ Cy / α ∧
        ‖w t - wbar t‖ ≤ Cd / α ^ 2 := by
  rcases le_or_gt 0 T with hT | hT
  · obtain ⟨LR, hRlip⟩ := hA.R_grad_lip
    let Cw : ℝ := Real.sqrt (T * R 0)
    have hCw : 0 ≤ Cw := Real.sqrt_nonneg _
    obtain ⟨LDh, hK⟩ := hA.h_fderiv_locLip.locallyLipschitzOn.exists_lipschitzOnWith_of_compact
      (isCompact_closedBall w₀ Cw)
    let Lh : ℝ := ‖fderiv ℝ h w₀‖ + (LDh : ℝ) * Cw
    have hLh : 0 ≤ Lh := by positivity
    have hDhlip : ∀ x ∈ closedBall w₀ Cw, ∀ y ∈ closedBall w₀ Cw,
        ‖fderiv ℝ h x - fderiv ℝ h y‖ ≤ (LDh : ℝ) * ‖x - y‖ := fun x hx y hy => by
      simpa only [dist_eq_norm] using hK.dist_le_mul x hx y hy
    have hDhbdd : ∀ x ∈ closedBall w₀ Cw, ‖fderiv ℝ h x‖ ≤ Lh := fun x hx => by
      have hd := hDhlip x hx w₀ (mem_closedBall_self hCw)
      have hxr : ‖x - w₀‖ ≤ Cw := by simpa only [dist_eq_norm] using mem_closedBall.mp hx
      nlinarith [norm_le_norm_sub_add (fderiv ℝ h x) (fderiv ℝ h w₀), LDh.coe_nonneg]
    have hhlip : ∀ x ∈ closedBall w₀ Cw, ∀ y ∈ closedBall w₀ Cw,
        ‖h x - h y‖ ≤ Lh * ‖x - y‖ := fun x hx y hy =>
      (convex_closedBall w₀ Cw).norm_image_sub_le_of_norm_fderiv_le
        (fun z _ => hA.h_diff z) hDhbdd hy hx
    let Bg : ℝ := ‖gradient R 0‖ + (LR : ℝ) * (Lh * Cw)
    have hBg : 0 ≤ Bg := by positivity
    let Cy : ℝ := gronwallBound 0 (Lh ^ 2 * (LR : ℝ)) (2 * Lh * (LDh : ℝ) * Cw * Bg) T
    have hCy : 0 ≤ Cy := by
      simpa only [gronwallBound_x0] using
        gronwallBound_mono (δ := 0) (K := Lh ^ 2 * (LR : ℝ))
          (ε := 2 * Lh * (LDh : ℝ) * Cw * Bg) le_rfl (by positivity) (by positivity) hT
    let Cd : ℝ := T * ((LDh : ℝ) * Cw * Bg + Lh * (LR : ℝ) * Cy)
    refine ⟨Cw, Cy, Cd, hCw, hCy, by positivity, fun {α} hα1 {w wbar} hw hwb => ?_⟩
    have hα : 0 < α := lt_of_lt_of_le zero_lt_one hα1
    have hdisp : ∀ t ∈ Icc (0 : ℝ) T, ‖w t - w₀‖ ≤ Cw / α :=
      fun t ht => flow_displacement_le_div hA hh0 hα.le (hw.on_Icc T) ht
    have hmem : ∀ t ∈ Icc (0 : ℝ) T, w t ∈ closedBall w₀ Cw := fun t ht => by
      rw [mem_closedBall, dist_eq_norm]
      exact (hdisp t ht).trans (div_le_self hCw hα1)
    have hgbdd : ∀ t ∈ Icc (0 : ℝ) T, ‖gradient R (α • h (w t))‖ ≤ Bg := fun t ht => by
      have hy : ‖α • h (w t)‖ ≤ Lh * Cw := by
        rw [norm_smul, Real.norm_of_nonneg hα.le, ← sub_zero (h (w t)), ← hh0]
        calc α * ‖h (w t) - h w₀‖ ≤ α * (Lh * (Cw / α)) :=
              mul_le_mul_of_nonneg_left
                ((hhlip _ (hmem t ht) w₀ (mem_closedBall_self hCw)).trans
                  (mul_le_mul_of_nonneg_left (hdisp t ht) hLh)) hα.le
          _ = Lh * Cw := by field_simp [hα.ne']
      have hlip0 := hRlip.dist_le_mul (α • h (w t)) 0
      rw [dist_eq_norm, dist_eq_norm, sub_zero] at hlip0
      dsimp only [Bg]
      linarith [norm_le_norm_sub_add (gradient R (α • h (w t))) (gradient R 0),
        mul_le_mul_of_nonneg_left hy LR.coe_nonneg]
    have hDh0 : ‖fderiv ℝ h w₀‖ ≤ Lh := hDhbdd w₀ (mem_closedBall_self hCw)
    have hDht : ∀ s ∈ Icc (0 : ℝ) T,
        ‖fderiv ℝ h (w s) - fderiv ℝ h w₀‖ ≤ (LDh : ℝ) * (Cw / α) := fun s hs =>
      (hDhlip _ (hmem s hs) w₀ (mem_closedBall_self hCw)).trans
        (mul_le_mul_of_nonneg_left (hdisp s hs) LDh.coe_nonneg)
    have hybd : ∀ t ∈ Icc (0 : ℝ) T, ‖α • h (w t) - α • linModel h w₀ (wbar t)‖ ≤ Cy / α :=
      fun t ht => finiteHorizon_output_diff_le hA hRlip hα hCw hLh LDh.coe_nonneg hBg hDh0
        (fun s hs => hDhbdd _ (hmem s hs)) hDht hgbdd hw hwb ht
    exact fun t ht => ⟨hdisp t ht, hybd t ht,
      finiteHorizon_param_diff_le hRlip hα hCw hLh LDh.coe_nonneg hBg hCy hDh0
        hDht hgbdd hybd hw hwb ht⟩
  · exact ⟨0, 0, 0, le_rfl, le_rfl, le_rfl,
      fun _ _ _ _ _ t ht => absurd (ht.1.trans ht.2) (not_le_of_gt hT)⟩

/-- Asymptotic `sSup` / `IsBigO` form of finite-horizon lazy-vs-linearized trajectory comparison,
following [ChizatOyallonBach2019]: under `BasicAssumptions` with `h w₀ = 0` and `0 ≤ T`, for any
families of rescaled flows `w α` and linearized flows `wbar α`, the three supremum sets on
`[0, T]` are bounded above for every `α > 0`, and their suprema satisfy `O(1 / α)`, `O(1 / α²)`,
and `O(1 / α)` as `α → ∞`. -/
theorem finiteHorizon_isBigO [FiniteDimensional ℝ E] {R : F → ℝ} {h : E → F}
    (hA : BasicAssumptions R h) {w₀ : E} (hh0 : h w₀ = 0) {T : ℝ} (hT : 0 ≤ T)
    (w wbar : ℝ → ℝ → E)
    (hw : ∀ α > 0, IsFlow R h w₀ α (w α))
    (hwb : ∀ α > 0, IsLinFlow R h w₀ α (wbar α)) :
    (∀ α > 0,
      BddAbove ((fun t => ‖w α t - w₀‖) '' Icc 0 T) ∧
      BddAbove ((fun t => ‖w α t - wbar α t‖) '' Icc 0 T) ∧
      BddAbove ((fun t => ‖α • h (w α t) - α • linModel h w₀ (wbar α t)‖) '' Icc 0 T)) ∧
    (fun α => sSup ((fun t => ‖w α t - w₀‖) '' Icc 0 T)) =O[atTop] (fun α => 1 / α) ∧
    (fun α => sSup ((fun t => ‖w α t - wbar α t‖) '' Icc 0 T)) =O[atTop]
      (fun α => 1 / α ^ 2) ∧
    (fun α => sSup ((fun t => ‖α • h (w α t) - α • linModel h w₀ (wbar α t)‖) '' Icc 0 T))
      =O[atTop] (fun α => 1 / α) := by
  obtain ⟨Cw, Cy, Cd, _, _, _, hbd⟩ := finiteHorizon_comparison hA hh0 T
  have hne : (Icc (0 : ℝ) T).Nonempty := ⟨0, left_mem_Icc.mpr hT⟩
  have hbigO : ∀ {g : ℝ → ℝ → ℝ} {C : ℝ} {p : ℕ},
      (∀ α : ℝ, 1 ≤ α → ∀ t ∈ Icc (0 : ℝ) T, 0 ≤ g α t ∧ g α t ≤ C / α ^ p) →
      (fun α => sSup ((fun t => g α t) '' Icc 0 T)) =O[atTop] (fun α => 1 / α ^ p) := by
    intro g C p hgp
    refine IsBigO.of_bound C ?_
    filter_upwards [eventually_ge_atTop (1 : ℝ)] with α hα
    have hα0 : 0 < α := lt_of_lt_of_le zero_lt_one hα
    have hnn : 0 ≤ sSup ((fun t => g α t) '' Icc 0 T) := by
      refine Real.sSup_nonneg ?_
      rintro _ ⟨t, ht, rfl⟩
      exact (hgp α hα t ht).1
    have hle : sSup ((fun t => g α t) '' Icc 0 T) ≤ C / α ^ p := by
      refine csSup_le (hne.image _) ?_
      rintro _ ⟨t, ht, rfl⟩
      exact (hgp α hα t ht).2
    rw [Real.norm_of_nonneg hnn, Real.norm_of_nonneg (by positivity : 0 ≤ 1 / α ^ p), mul_one_div]
    exact hle
  refine ⟨fun α hα0 => ?_,
    by simpa only [pow_one] using hbigO (p := 1) (C := Cw) fun α hα t ht =>
      ⟨norm_nonneg _, by
        simpa only [pow_one] using
          (hbd hα (hw α (lt_of_lt_of_le zero_lt_one hα))
            (hwb α (lt_of_lt_of_le zero_lt_one hα)) t ht).1⟩,
    hbigO (p := 2) (C := Cd) fun α hα t ht =>
      ⟨norm_nonneg _, (hbd hα (hw α (lt_of_lt_of_le zero_lt_one hα))
        (hwb α (lt_of_lt_of_le zero_lt_one hα)) t ht).2.2⟩,
    by simpa only [pow_one] using hbigO (p := 1) (C := Cy) fun α hα t ht =>
      ⟨norm_nonneg _, by
        simpa only [pow_one] using
          (hbd hα (hw α (lt_of_lt_of_le zero_lt_one hα))
            (hwb α (lt_of_lt_of_le zero_lt_one hα)) t ht).2.1⟩⟩
  have hwc : ContinuousOn (w α) (Icc 0 T) :=
    fun t ht =>
      (((isFlow_iff R h w₀ α (w α)).mp (hw α hα0)).2 t ht.1).continuousWithinAt.mono
        Icc_subset_Ici_self
  have hwbc : ContinuousOn (wbar α) (Icc 0 T) :=
    fun t ht =>
      (((isLinFlow_iff R h w₀ α (wbar α)).mp (hwb α hα0)).2 t ht.1).continuousWithinAt.mono
        Icc_subset_Ici_self
  have hlinc : Continuous (linModel h w₀) := by
    rw [show linModel h w₀ = fun w => h w₀ + fderiv ℝ h w₀ (w - w₀) from
      funext (linModel_def h w₀)]
    exact continuous_const.add
      ((fderiv ℝ h w₀).continuous.comp (continuous_id.sub continuous_const))
  exact ⟨(isCompact_Icc.image_of_continuousOn (hwc.sub continuousOn_const).norm).bddAbove,
    (isCompact_Icc.image_of_continuousOn (hwc.sub hwbc).norm).bddAbove,
    (isCompact_Icc.image_of_continuousOn
      (((hA.h_diff.continuous.comp_continuousOn hwc).const_smul α).sub
        ((hlinc.comp_continuousOn hwbc).const_smul α)).norm).bddAbove⟩

end FiniteHorizon

/-! ## Non-vacuity witness -/

private example :
    let R : ℝ → ℝ := fun y => (1 / 2 : ℝ) * (y - 1) ^ 2
    let h : ℝ → ℝ := fun w => w + w ^ 2
    ∃ wbar : ℝ → ℝ,
      IsLinFlow R h 0 2 wbar ∧
      (∀ t ≥ 0, ‖2 • linModel h 0 (wbar t) - 1‖ ≤ Real.exp (-t)) ∧
      (∃ Cw Cy Cd : ℝ, 0 ≤ Cw ∧ 0 ≤ Cy ∧ 0 ≤ Cd ∧
        ∀ {α : ℝ}, 1 ≤ α → ∀ {w wb : ℝ → ℝ}, IsFlow R h 0 α w → IsLinFlow R h 0 α wb →
          ∀ t ∈ Icc (0 : ℝ) 1,
            ‖w t - 0‖ ≤ Cw / α ∧
            ‖α • h (w t) - α • linModel h 0 (wb t)‖ ≤ Cy / α ∧
            ‖w t - wb t‖ ≤ Cd / α ^ 2) := by
  intro R h
  have hh_deriv (w : ℝ) : HasDerivAt h (1 + 2 * w) w := by
    simpa [h] using (hasDerivAt_id' w).fun_add (hasDerivAt_pow 2 w)
  have hh_fderiv : fderiv ℝ h = fun w => (1 + 2 * w) • ContinuousLinearMap.id ℝ ℝ := by
    ext w
    rw [(hh_deriv w).hasFDerivAt.fderiv]
    simp [mul_comm]
  have hR_grad (y : ℝ) : HasGradientAt R (y - 1) y := by
    rw [hasGradientAt_iff_hasFDerivAt]
    have hd : HasDerivAt R (y - 1) y :=
      ((((hasDerivAt_id' y).sub_const (1 : ℝ)).pow 2).const_mul (1 / 2 : ℝ)).congr_deriv (by ring)
    refine hd.hasFDerivAt.congr_fderiv ?_
    ext
    simp [InnerProductSpace.toDual_apply_apply, mul_comm]
  have hRlip : LipschitzWith 1 (gradient R) :=
    LipschitzWith.of_dist_le_mul fun x y => by
      simp [(hR_grad x).gradient, (hR_grad y).gradient, dist_eq_norm]
  have hA : BasicAssumptions R h :=
    { h_diff := fun w => (hh_deriv w).differentiableAt
      h_fderiv_locLip := by
        rw [hh_fderiv]
        refine (LipschitzWith.of_dist_le_mul (K := 2) fun x y => ?_).locallyLipschitz
        rw [dist_eq_norm, dist_eq_norm, ← sub_smul, norm_smul,
          ContinuousLinearMap.norm_id, mul_one, Real.norm_eq_abs,
          show 1 + 2 * x - (1 + 2 * y) = 2 * (x - y) by ring, abs_mul,
          abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
        norm_num
      R_nonneg := fun y => by positivity
      R_diff := fun y => (hR_grad y).differentiableAt
      R_grad_lip := ⟨1, hRlip⟩ }
  have hsc : StrongConvexOn (univ : Set ℝ) 1 R := by
    simpa only [R, Real.norm_eq_abs, sq_abs] using
      Cslib.ForMathlib.strongConvexOn_mul_norm_sub_sq convex_univ 1 (1 : ℝ)
  have hmin : IsMinOn R univ 1 := fun y _ => by
    simp only [R, sub_self, zero_pow two_ne_zero, mul_zero]
    exact mul_nonneg (by norm_num) (sq_nonneg _)
  have hσ (v : ℝ) : 1 * ‖v‖ ≤ ‖ContinuousLinearMap.adjoint (fderiv ℝ h 0) v‖ := by
    rw [hh_fderiv]
    simp [ContinuousLinearMap.adjoint_id]
  obtain ⟨wbar, hwb⟩ := (linFlow_existsUnique h 0 2 hRlip).1
  refine ⟨wbar, hwb, fun t ht => ?_, finiteHorizon_comparison hA (by simp [h]) 1⟩
  simpa [h] using (linFlow_exp_conv (m := 1) (σmin := 1) (M := 1) one_pos zero_le_one two_ne_zero
    hA.R_diff hsc hRlip hmin hσ hwb ht).2

end Cslib.MachineLearning.LazyTraining
