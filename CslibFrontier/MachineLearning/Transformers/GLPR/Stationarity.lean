/-
Copyright (c) 2026 Google LLC. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Will Oursler
-/

module
-- upstream: candidate

public import CslibFrontier.Init
public import CslibFrontier.MachineLearning.Transformers.GLPR.Energy
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import CslibFrontier.Foundations.Analysis.Calculus.Barbalat
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Asymptotic stationarity of spherical self-attention (USA and SA)

Establishes uniform Lipschitz estimates on the unit sphere, integrated energy-dissipation bounds,
and asymptotic stationarity (`‖x_i'(t)‖ → 0` as `t → ∞`) via Barbalat's lemma
(`Cslib.ForMathlib.tendsto_zero_of_integral_le`) for both unnormalized self-attention (USA) and
normalized softmax self-attention (SA) in any real inner product space `E` and finite token index
type `ι`, following Geshkovski, Letrouit, Polyanskiy, and Rigollet [Geshkovski2025].

## Main results

* `Cslib.MachineLearning.Transformers.GLPR.usa_dissipation_integral_eq`,
  `Cslib.MachineLearning.Transformers.GLPR.usa_dissipation_integral_le`: integrated USA
  dissipation identity and uniform upper bound.
* `Cslib.MachineLearning.Transformers.GLPR.usaVel_norm_le`,
  `Cslib.MachineLearning.Transformers.GLPR.usaVel_norm_sub_le`: uniform norm and Lipschitz bounds
  for `usaVel` on unit-sphere configurations.
* `Cslib.MachineLearning.Transformers.GLPR.usa_asymptotic_stationarity`: `‖usaVel g' (x t) i‖ → 0`
  as `t → ∞` for every spherical USA trajectory.
* `Cslib.MachineLearning.Transformers.GLPR.saVel_norm_sub_le`,
  `Cslib.MachineLearning.Transformers.GLPR.sa_asymptotic_stationarity`: explicit Lipschitz bound
  for `saVel β` and `‖saVel β (x t) i‖ → 0` as `t → ∞` for every spherical SA trajectory and
  every `β : ℝ` ([Geshkovski2025]).

## References

* [B. Geshkovski, C. Letrouit, Y. Polyanskiy, and P. Rigollet, *A mathematical perspective on
  Transformers*][Geshkovski2025], Bull. AMS 62(3), 427–479.
-/

public noncomputable section

namespace Cslib.MachineLearning.Transformers.GLPR

open Cslib.ForMathlib Filter MeasureTheory Set
open scoped RealInnerProductSpace BigOperators Topology

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι]

/-! ### Auxiliary unit-sphere Lipschitz estimates -/

private theorem norm_sum_smul_sub_sum_smul_le {a b : ι → ℝ} {x y : ι → E}
    (hx : ∀ j, ‖x j‖ = 1) :
    ‖(∑ j : ι, a j • x j) - (∑ j : ι, b j • y j)‖ ≤
      (∑ j : ι, |a j - b j|) + (∑ j : ι, |b j|) * ‖x - y‖ := by
  rw [← Finset.sum_sub_distrib, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  have hd : a j • x j - b j • y j = (a j - b j) • x j + b j • (x j - y j) := by
    simp only [sub_smul, smul_sub]
    abel
  rw [hd]
  refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [norm_smul, Real.norm_eq_abs, hx j, mul_one]
  · rw [norm_smul, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left (norm_le_pi_norm (x - y) j) (abs_nonneg _)

private theorem saWeightedSum_norm_le (β : ℝ) {x : ι → E} (hx : ∀ j, ‖x j‖ = 1) (i : ι) :
    ‖∑ j : ι, Real.exp (β * ⟪x i, x j⟫) • x j‖ ≤ saPartition β x i := by
  refine (norm_sum_le _ _).trans_eq ?_
  rw [saPartition_def]
  exact Finset.sum_congr rfl fun j _ => by
    rw [norm_smul, Real.norm_of_nonneg (Real.exp_pos _).le, hx j, mul_one]

private theorem abs_exp_mul_sub_le (β : ℝ) {a b : ℝ}
    (ha : a ∈ Icc (-1 : ℝ) 1) (hb : b ∈ Icc (-1 : ℝ) 1) :
    |Real.exp (β * a) - Real.exp (β * b)| ≤ (|β| * Real.exp |β|) * |a - b| := by
  have hmv := (convex_Icc (-1 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le
    (f := fun s => Real.exp (β * s)) (f' := fun s => Real.exp (β * s) * β)
    (fun s _ => by simpa [mul_one] using (((hasDerivAt_id s).const_mul β).exp).hasDerivWithinAt)
    (fun s hs => by
      rw [Real.norm_eq_abs, abs_mul, abs_of_pos (Real.exp_pos _), mul_comm]
      have hβs : β * s ≤ |β| := by
        calc β * s ≤ |β * s| := le_abs_self _
          _ = |β| * |s| := abs_mul β s
          _ ≤ |β| * 1 := mul_le_mul_of_nonneg_left (abs_le.mpr hs) (abs_nonneg β)
          _ = |β| := mul_one _
      exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hβs) (abs_nonneg β))
    hb ha
  simpa [Real.norm_eq_abs] using hmv

private theorem uniformContinuousOn_of_lipschitz {f : ℝ → ℝ} {L : ℝ} (hL : 0 ≤ L)
    (hlip : ∀ s t, 0 ≤ s → 0 ≤ t → |f s - f t| ≤ L * |s - t|) :
    UniformContinuousOn f (Ici (0 : ℝ)) := by
  refine (LipschitzOnWith.of_dist_le_mul (K := ⟨L, hL⟩) fun s hs t ht => ?_).uniformContinuousOn
  rw [Real.dist_eq, Real.dist_eq]
  exact hlip s t hs ht

private theorem pi_lip_of_hasDerivAt {x : ℝ → ι → E} {v : ℝ → ι → E} {M : ℝ} (hM : 0 ≤ M)
    (hx : ∀ t i, HasDerivAt (fun s => x s i) (v t i) t) (hv : ∀ t i, ‖v t i‖ ≤ M) (s t : ℝ) :
    ‖x s - x t‖ ≤ M * |s - t| := by
  rw [pi_norm_le_iff_of_nonneg (mul_nonneg hM (abs_nonneg _))]
  intro j
  have hmv := convex_univ.norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun τ _ => (hx τ j).hasDerivWithinAt) (fun τ _ => hv τ j) (mem_univ t) (mem_univ s)
  simpa [Real.norm_eq_abs] using hmv

/-! ### USA dissipation integral and asymptotic stationarity -/

/-- Exact integrated USA dissipation identity on `[0, T]`. -/
theorem usa_dissipation_integral_eq {g g' : ℝ → ℝ}
    (hg : ∀ s, HasDerivAt g (g' s) s) (hg'_cont : Continuous g')
    {x : ℝ → ι → E} (h0 : ∀ i, ‖x 0 i‖ = 1)
    (hx : ∀ t i, HasDerivAt (fun s => x s i) (usaVel g' (x t) i) t) (T : ℝ) :
    ∫ t in (0 : ℝ)..T, ((Fintype.card ι : ℝ)⁻¹ * ∑ i : ι, ‖usaVel g' (x t) i‖ ^ 2) =
      interactionEnergy g (x T) - interactionEnergy g (x 0) := by
  have hunit : ∀ t i, ‖x t i‖ = 1 := usa_sphere_invariant hg'_cont hx h0
  have hc (j : ι) : Continuous (fun s => x s j) :=
    (show Differentiable ℝ (fun s => x s j) from fun s => (hx s j).differentiableAt).continuous
  have hvel_cont (i : ι) : Continuous (fun s => usaVel g' (x s) i) := by
    simp only [usaVel_def, sphereProj]
    fun_prop
  have hd_cont :
      Continuous (fun s => (Fintype.card ι : ℝ)⁻¹ * ∑ i : ι, ‖usaVel g' (x s) i‖ ^ 2) := by
    fun_prop
  exact intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun t _ => usa_energy_deriv hg (hunit t) (hx t))
    (hd_cont.intervalIntegrable 0 T)

/-- **USA dissipation integral bound:** if `g ≤ M` on `[-1, 1]`, then for all `T : ℝ`,
`∫_0^T (|ι|⁻¹ ∑_i ‖usaVel g' (x t) i‖²) dt ≤ M / 2 - interactionEnergy g (x 0)`. -/
theorem usa_dissipation_integral_le [Nonempty ι] {g g' : ℝ → ℝ} {M : ℝ}
    (hg : ∀ s, HasDerivAt g (g' s) s) (hg'_cont : Continuous g')
    (hg_le : ∀ s ∈ Icc (-1 : ℝ) 1, g s ≤ M)
    {x : ℝ → ι → E} (h0 : ∀ i, ‖x 0 i‖ = 1)
    (hx : ∀ t i, HasDerivAt (fun s => x s i) (usaVel g' (x t) i) t) (T : ℝ) :
    ∫ t in (0 : ℝ)..T, ((Fintype.card ι : ℝ)⁻¹ * ∑ i : ι, ‖usaVel g' (x t) i‖ ^ 2) ≤
      M / 2 - interactionEnergy g (x 0) := by
  rw [usa_dissipation_integral_eq hg hg'_cont h0 hx T]
  linarith [interactionEnergy_le_of_bound hg_le (usa_sphere_invariant hg'_cont hx h0 T)]

/-- Uniform norm bound on `usaVel g' x i` for unit-sphere configurations. -/
theorem usaVel_norm_le {g' : ℝ → ℝ} {M : ℝ}
    (hg' : ∀ s ∈ Icc (-1 : ℝ) 1, |g' s| ≤ M)
    {x : ι → E} (hx : ∀ j, ‖x j‖ = 1) (i : ι) :
    ‖usaVel g' x i‖ ≤ M := by
  have : Nonempty ι := ⟨i⟩
  have hNpos : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  rw [usaVel_def]
  calc
    ‖sphereProj (x i) ((Fintype.card ι : ℝ)⁻¹ • ∑ j : ι, g' ⟪x i, x j⟫ • x j)‖
        ≤ ‖(Fintype.card ι : ℝ)⁻¹ • ∑ j : ι, g' ⟪x i, x j⟫ • x j‖ := norm_sphereProj_le (hx i) _
    _ = (Fintype.card ι : ℝ)⁻¹ * ‖∑ j : ι, g' ⟪x i, x j⟫ • x j‖ := by
        rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hNpos.le)]
    _ ≤ (Fintype.card ι : ℝ)⁻¹ * ∑ j : ι, ‖g' ⟪x i, x j⟫ • x j‖ := by
        gcongr
        exact norm_sum_le _ _
    _ ≤ (Fintype.card ι : ℝ)⁻¹ * ∑ _j : ι, M := by
        gcongr with j _
        rw [norm_smul, Real.norm_eq_abs, hx j, mul_one]
        exact hg' _ (inner_mem_Icc_of_unit (hx i) (hx j))
    _ = M := by
        simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
        field_simp [hNpos.ne']

private theorem usaVel_norm_sub_le_sum {g' : ℝ → ℝ} {M : ℝ}
    (hg'_bdd : ∀ s ∈ Icc (-1 : ℝ) 1, |g' s| ≤ M)
    {x y : ι → E} (hx : ∀ j, ‖x j‖ = 1) (hy : ∀ j, ‖y j‖ = 1) (i : ι) :
    ‖usaVel g' x i - usaVel g' y i‖ ≤
      2 * (Fintype.card ι : ℝ)⁻¹ * ∑ j : ι, |g' ⟪x i, x j⟫ - g' ⟪y i, y j⟫| +
        4 * M * ‖x - y‖ := by
  have : Nonempty ι := ⟨i⟩
  have hNpos : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  have hM : 0 ≤ M := (abs_nonneg (g' 0)).trans (hg'_bdd 0 (by norm_num))
  let wx : E := (Fintype.card ι : ℝ)⁻¹ • ∑ j : ι, g' ⟪x i, x j⟫ • x j
  let wy : E := (Fintype.card ι : ℝ)⁻¹ • ∑ j : ι, g' ⟪y i, y j⟫ • y j
  have hwnorm (z : ι → E) (hz : ∀ j, ‖z j‖ = 1) :
      ‖(Fintype.card ι : ℝ)⁻¹ • ∑ j : ι, g' ⟪z i, z j⟫ • z j‖ ≤ M := by
    rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hNpos.le)]
    calc (Fintype.card ι : ℝ)⁻¹ * ‖∑ j : ι, g' ⟪z i, z j⟫ • z j‖
        ≤ (Fintype.card ι : ℝ)⁻¹ * ∑ j : ι, ‖g' ⟪z i, z j⟫ • z j‖ := by
          gcongr
          exact norm_sum_le _ _
      _ ≤ (Fintype.card ι : ℝ)⁻¹ * ∑ _j : ι, M := by
          gcongr with j _
          rw [norm_smul, Real.norm_eq_abs, hz j, mul_one]
          exact hg'_bdd _ (inner_mem_Icc_of_unit (hz i) (hz j))
      _ = M := by
          simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
          field_simp [hNpos.ne']
  have hw_sub : ‖wx - wy‖ ≤
      (Fintype.card ι : ℝ)⁻¹ * (∑ j : ι, |g' ⟪x i, x j⟫ - g' ⟪y i, y j⟫|) + M * ‖x - y‖ := by
    dsimp [wx, wy]
    rw [← smul_sub, norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hNpos.le)]
    have hsum := norm_sum_smul_sub_sum_smul_le
      (a := fun j => g' ⟪x i, x j⟫) (b := fun j => g' ⟪y i, y j⟫) (y := y) hx
    have hbdd : ∑ j : ι, |g' ⟪y i, y j⟫| ≤ (Fintype.card ι : ℝ) * M :=
      (Finset.sum_le_sum fun j _ => hg'_bdd _ (inner_mem_Icc_of_unit (hy i) (hy j))).trans_eq
        (by simp [Finset.sum_const, nsmul_eq_mul])
    calc (Fintype.card ι : ℝ)⁻¹ * ‖(∑ j : ι, g' ⟪x i, x j⟫ • x j) - ∑ j : ι, g' ⟪y i, y j⟫ • y j‖
        ≤ (Fintype.card ι : ℝ)⁻¹ *
            ((∑ j : ι, |g' ⟪x i, x j⟫ - g' ⟪y i, y j⟫|) +
              ((Fintype.card ι : ℝ) * M) * ‖x - y‖) := by
          gcongr
          exact hsum.trans (add_le_add le_rfl (mul_le_mul_of_nonneg_right hbdd (norm_nonneg _)))
      _ = (Fintype.card ι : ℝ)⁻¹ * (∑ j : ι, |g' ⟪x i, x j⟫ - g' ⟪y i, y j⟫|) + M * ‖x - y‖ := by
          rw [mul_add]
          congr 1
          field_simp [hNpos.ne']
  have hproj := norm_sphereProj_sub_le (hx i) (hy i) wx wy
  have hxy : (‖wx‖ + ‖wy‖) * ‖x i - y i‖ ≤ (2 * M) * ‖x - y‖ :=
    mul_le_mul (by linarith [hwnorm x hx, hwnorm y hy]) (norm_le_pi_norm (x - y) i)
      (norm_nonneg _) (by linarith)
  rw [usaVel_def, usaVel_def]
  linarith

/-- Explicit Lipschitz estimate for `usaVel` between two unit-sphere configurations. -/
theorem usaVel_norm_sub_le {g' : ℝ → ℝ} {M Lg : ℝ}
    (hg'_bdd : ∀ s ∈ Icc (-1 : ℝ) 1, |g' s| ≤ M)
    (hg'_lip : ∀ a ∈ Icc (-1 : ℝ) 1, ∀ b ∈ Icc (-1 : ℝ) 1, |g' a - g' b| ≤ Lg * |a - b|)
    {x y : ι → E} (hx : ∀ j, ‖x j‖ = 1) (hy : ∀ j, ‖y j‖ = 1) (i : ι) :
    ‖usaVel g' x i - usaVel g' y i‖ ≤ (4 * M + 4 * Lg) * ‖x - y‖ := by
  have : Nonempty ι := ⟨i⟩
  have hNpos : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  have hLg : 0 ≤ Lg := by
    have h := hg'_lip 1 (by norm_num) 0 (by norm_num)
    norm_num at h
    exact (abs_nonneg _).trans h
  have hsum : ∑ j : ι, |g' ⟪x i, x j⟫ - g' ⟪y i, y j⟫| ≤
      (Fintype.card ι : ℝ) * (2 * Lg * ‖x - y‖) := by
    calc ∑ j : ι, |g' ⟪x i, x j⟫ - g' ⟪y i, y j⟫|
        ≤ ∑ _j : ι, (2 * Lg * ‖x - y‖) := by
          refine Finset.sum_le_sum fun j _ => ?_
          have hgl := hg'_lip _ (inner_mem_Icc_of_unit (hx i) (hx j)) _
            (inner_mem_Icc_of_unit (hy i) (hy j))
          have hin := abs_inner_sub_inner_le_of_unit (x₁ := x i) (y₂ := y j) (hx j) (hy i)
          have hi : ‖x i - y i‖ ≤ ‖x - y‖ := norm_le_pi_norm (x - y) i
          have hj : ‖x j - y j‖ ≤ ‖x - y‖ := norm_le_pi_norm (x - y) j
          exact hgl.trans (by nlinarith)
      _ = (Fintype.card ι : ℝ) * (2 * Lg * ‖x - y‖) := by simp [Finset.sum_const, nsmul_eq_mul]
  have hbase := usaVel_norm_sub_le_sum hg'_bdd hx hy i
  have hscaled : 2 * (Fintype.card ι : ℝ)⁻¹ * ∑ j : ι, |g' ⟪x i, x j⟫ - g' ⟪y i, y j⟫| ≤
      4 * Lg * ‖x - y‖ := by
    calc 2 * (Fintype.card ι : ℝ)⁻¹ * ∑ j : ι, |g' ⟪x i, x j⟫ - g' ⟪y i, y j⟫|
        ≤ 2 * (Fintype.card ι : ℝ)⁻¹ * ((Fintype.card ι : ℝ) * (2 * Lg * ‖x - y‖)) := by gcongr
      _ = 4 * Lg * ‖x - y‖ := by
          field_simp [hNpos.ne']
          ring
  linarith

private theorem usaVel_sq_uniformContinuousOn {g' : ℝ → ℝ}
    (hg'_cont : Continuous g') {x : ℝ → ι → E} (hunit : ∀ t j, ‖x t j‖ = 1)
    (hx : ∀ t i, HasDerivAt (fun s => x s i) (usaVel g' (x t) i) t) (i : ι) :
    UniformContinuousOn (fun t => ‖usaVel g' (x t) i‖ ^ 2) (Ici 0) := by
  have : Nonempty ι := ⟨i⟩
  have hNpos : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  obtain ⟨M, hM_bdd⟩ := isCompact_Icc.exists_bound_of_continuousOn
    (hg'_cont.continuousOn (s := Icc (-1 : ℝ) 1))
  have hM : 0 ≤ M := (norm_nonneg (g' 0)).trans (hM_bdd 0 (by norm_num))
  have hM_abs : ∀ s ∈ Icc (-1 : ℝ) 1, |g' s| ≤ M := fun s hs => by
    simpa [Real.norm_eq_abs] using hM_bdd s hs
  have hvel_le (t : ℝ) (j : ι) : ‖usaVel g' (x t) j‖ ≤ M := usaVel_norm_le hM_abs (hunit t) j
  have hx_lip := pi_lip_of_hasDerivAt hM hx hvel_le
  have hg'_uc : UniformContinuousOn g' (Icc (-1 : ℝ) 1) :=
    isCompact_Icc.uniformContinuousOn_of_continuous hg'_cont.continuousOn
  rw [Metric.uniformContinuousOn_iff]
  intro ε hε
  have hM1 : (0 : ℝ) < 2 * M + 1 := by linarith
  have hε' : 0 < ε / (4 * (2 * M + 1)) := by positivity
  obtain ⟨δ₁, hδ₁_pos, hδ₁⟩ := Metric.uniformContinuousOn_iff.mp hg'_uc _ hε'
  refine ⟨min (δ₁ / (2 * (M + 1))) (ε / (8 * (2 * M + 1) * (M + 1) ^ 2)), by positivity,
    fun s _ t _ hst => ?_⟩
  rw [Real.dist_eq] at hst ⊢
  have hxy_le : ‖x s - x t‖ ≤ M * |s - t| := hx_lip s t
  have hdiff_j (j : ι) : |g' ⟪x s i, x s j⟫ - g' ⟪x t i, x t j⟫| < ε / (4 * (2 * M + 1)) := by
    have hin := abs_inner_sub_inner_le_of_unit (x₁ := x s i) (y₂ := x t j)
      (hunit s j) (hunit t i)
    have hdist : dist ⟪x s i, x s j⟫ ⟪x t i, x t j⟫ < δ₁ := by
      rw [Real.dist_eq]
      have hi : ‖x s i - x t i‖ ≤ ‖x s - x t‖ := norm_le_pi_norm (x s - x t) i
      have hj : ‖x s j - x t j‖ ≤ ‖x s - x t‖ := norm_le_pi_norm (x s - x t) j
      have hst1 : |s - t| < δ₁ / (2 * (M + 1)) := hst.trans_le (min_le_left _ _)
      calc |⟪x s i, x s j⟫ - ⟪x t i, x t j⟫|
          ≤ 2 * ‖x s - x t‖ := by linarith
        _ ≤ 2 * (M * |s - t|) := by linarith
        _ ≤ 2 * ((M + 1) * |s - t|) := by nlinarith [abs_nonneg (s - t)]
        _ < 2 * ((M + 1) * (δ₁ / (2 * (M + 1)))) := by gcongr
        _ = δ₁ := by field_simp [show (M + 1 : ℝ) ≠ 0 by linarith]
    simpa [Real.dist_eq] using hδ₁ _ (inner_mem_Icc_of_unit (hunit s i) (hunit s j)) _
      (inner_mem_Icc_of_unit (hunit t i) (hunit t j)) hdist
  have hv_diff : ‖usaVel g' (x s) i - usaVel g' (x t) i‖ < ε / (2 * M + 1) := by
    have hbase := usaVel_norm_sub_le_sum hM_abs (hunit s) (hunit t) i
    have hsum : ∑ j : ι, |g' ⟪x s i, x s j⟫ - g' ⟪x t i, x t j⟫| ≤
        (Fintype.card ι : ℝ) * (ε / (4 * (2 * M + 1))) :=
      (Finset.sum_le_sum fun j _ => (hdiff_j j).le).trans_eq
        (by simp [Finset.sum_const, nsmul_eq_mul])
    have hterm1 : 2 * (Fintype.card ι : ℝ)⁻¹ *
        ∑ j : ι, |g' ⟪x s i, x s j⟫ - g' ⟪x t i, x t j⟫| ≤ ε / (2 * (2 * M + 1)) := by
      calc 2 * (Fintype.card ι : ℝ)⁻¹ * ∑ j : ι, |g' ⟪x s i, x s j⟫ - g' ⟪x t i, x t j⟫|
          ≤ 2 * (Fintype.card ι : ℝ)⁻¹ *
              ((Fintype.card ι : ℝ) * (ε / (4 * (2 * M + 1)))) := by gcongr
        _ = ε / (2 * (2 * M + 1)) := by
            field_simp [hNpos.ne']
            ring
    have hterm2 : 4 * M * ‖x s - x t‖ < ε / (2 * (2 * M + 1)) := by
      have hst2 : |s - t| < ε / (8 * (2 * M + 1) * (M + 1) ^ 2) :=
        hst.trans_le (min_le_right _ _)
      calc 4 * M * ‖x s - x t‖
          ≤ 4 * M * (M * |s - t|) := by gcongr
        _ ≤ 4 * (M + 1) ^ 2 * |s - t| := by nlinarith [abs_nonneg (s - t)]
        _ < 4 * (M + 1) ^ 2 * (ε / (8 * (2 * M + 1) * (M + 1) ^ 2)) := by gcongr
        _ = ε / (2 * (2 * M + 1)) := by
            field_simp [show (M + 1 : ℝ) ≠ 0 by linarith, hM1.ne']
            ring
    have hhalf : ε / (2 * (2 * M + 1)) + ε / (2 * (2 * M + 1)) = ε / (2 * M + 1) := by
      field_simp [hM1.ne']
      ring
    linarith
  rw [sq_sub_sq, abs_mul, abs_of_nonneg (by positivity)]
  calc (‖usaVel g' (x s) i‖ + ‖usaVel g' (x t) i‖) *
          |‖usaVel g' (x s) i‖ - ‖usaVel g' (x t) i‖|
      ≤ (2 * M + 1) * ‖usaVel g' (x s) i - usaVel g' (x t) i‖ :=
        mul_le_mul (by linarith [hvel_le s i, hvel_le t i]) (abs_norm_sub_norm_le _ _)
          (abs_nonneg _) hM1.le
    _ < (2 * M + 1) * (ε / (2 * M + 1)) := mul_lt_mul_of_pos_left hv_diff hM1
    _ = ε := mul_div_cancel₀ ε hM1.ne'

/-- **Asymptotic stationarity of USA:** if `g'` is continuous, then every spherical USA trajectory
satisfies `‖usaVel g' (x t) i‖ → 0` as `t → ∞`. -/
theorem usa_asymptotic_stationarity {g g' : ℝ → ℝ}
    (hg : ∀ s, HasDerivAt g (g' s) s) (hg'_cont : Continuous g')
    {x : ℝ → ι → E} (h0 : ∀ i, ‖x 0 i‖ = 1)
    (hx : ∀ t i, HasDerivAt (fun s => x s i) (usaVel g' (x t) i) t) (i : ι) :
    Tendsto (fun t => ‖usaVel g' (x t) i‖) atTop (𝓝 0) := by
  have : Nonempty ι := ⟨i⟩
  have hNpos : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  have hunit : ∀ t j, ‖x t j‖ = 1 := usa_sphere_invariant hg'_cont hx h0
  have hg_cont : Continuous g :=
    (show Differentiable ℝ g from fun s => (hg s).differentiableAt).continuous
  obtain ⟨Mg, hMg⟩ := isCompact_Icc.exists_bound_of_continuousOn
    (hg_cont.continuousOn (s := Icc (-1 : ℝ) 1))
  let f : ℝ → ℝ := fun t => ‖usaVel g' (x t) i‖ ^ 2
  have hf_uc : UniformContinuousOn f (Ici 0) :=
    usaVel_sq_uniformContinuousOn hg'_cont hunit hx i
  have hf_int (T : ℝ) (hT : T ∈ Ici (0 : ℝ)) :
      ∫ t in (0 : ℝ)..T, f t ≤ (Fintype.card ι : ℝ) * (Mg / 2 - interactionEnergy g (x 0)) := by
    have hc (j : ι) : Continuous (fun s => x s j) :=
      (show Differentiable ℝ (fun s => x s j) from fun s => (hx s j).differentiableAt).continuous
    have hv (j : ι) : Continuous (fun s => usaVel g' (x s) j) := by
      simp only [usaVel_def, sphereProj]
      fun_prop
    have htot := usa_dissipation_integral_le hg hg'_cont
      (fun s hs => (le_abs_self _).trans (by simpa [Real.norm_eq_abs] using hMg s hs)) h0 hx T
    have hle : ∫ t in (0 : ℝ)..T, ((Fintype.card ι : ℝ)⁻¹ * f t) ≤
        ∫ t in (0 : ℝ)..T, ((Fintype.card ι : ℝ)⁻¹ * ∑ j : ι, ‖usaVel g' (x t) j‖ ^ 2) :=
      intervalIntegral.integral_mono_on hT
        ((continuous_const.mul ((hv i).norm.pow 2)).intervalIntegrable 0 T)
        ((by fun_prop : Continuous fun s =>
          (Fintype.card ι : ℝ)⁻¹ * ∑ j : ι, ‖usaVel g' (x s) j‖ ^ 2).intervalIntegrable 0 T)
        fun t _ => by
          dsimp only [f]
          gcongr
          exact Finset.single_le_sum (f := fun j => ‖usaVel g' (x t) j‖ ^ 2)
            (fun j _ => sq_nonneg _) (Finset.mem_univ i)
    rw [intervalIntegral.integral_const_mul] at hle
    calc ∫ t in (0 : ℝ)..T, f t
        = (Fintype.card ι : ℝ) * ((Fintype.card ι : ℝ)⁻¹ * ∫ t in (0 : ℝ)..T, f t) := by
          field_simp [hNpos.ne']
      _ ≤ (Fintype.card ι : ℝ) * (Mg / 2 - interactionEnergy g (x 0)) := by
          gcongr
          exact hle.trans htot
  have hsq_lim : Tendsto f atTop (𝓝 0) :=
    tendsto_zero_of_integral_le (fun _ _ => sq_nonneg _) hf_int hf_uc
  have hsqrt := (Real.continuous_sqrt.tendsto 0).comp hsq_lim
  rw [Real.sqrt_zero] at hsqrt
  exact hsqrt.congr fun t => Real.sqrt_sq (norm_nonneg _)

/-! ### SA Lipschitz estimate and asymptotic stationarity -/

private theorem saVel_weights_sub_le (β : ℝ) {x y : ι → E}
    (hx : ∀ j, ‖x j‖ = 1) (hy : ∀ j, ‖y j‖ = 1) (i : ι) :
    ‖(saPartition β x i)⁻¹ • (∑ j : ι, Real.exp (β * ⟪x i, x j⟫) • x j) -
      (saPartition β y i)⁻¹ • (∑ j : ι, Real.exp (β * ⟪y i, y j⟫) • y j)‖ ≤
      (1 + 4 * |β| * Real.exp (2 * |β|)) * ‖x - y‖ := by
  set Zx := saPartition β x i
  set Zy := saPartition β y i
  have hZx_pos : 0 < Zx := saPartition_pos β x i
  have hZy_pos : 0 < Zy := saPartition_pos β y i
  let ux : E := ∑ j : ι, Real.exp (β * ⟪x i, x j⟫) • x j
  let uy : E := ∑ j : ι, Real.exp (β * ⟪y i, y j⟫) • y j
  have hux_le : ‖ux‖ ≤ Zx := saWeightedSum_norm_le β hx i
  have hexp_diff (j : ι) :
      |Real.exp (β * ⟪x i, x j⟫) - Real.exp (β * ⟪y i, y j⟫)| ≤
        2 * |β| * Real.exp |β| * ‖x - y‖ := by
    have h1 := abs_exp_mul_sub_le β (inner_mem_Icc_of_unit (hx i) (hx j))
      (inner_mem_Icc_of_unit (hy i) (hy j))
    have h2 := abs_inner_sub_inner_le_of_unit (x₁ := x i) (y₂ := y j) (hx j) (hy i)
    have hi : ‖x i - y i‖ ≤ ‖x - y‖ := norm_le_pi_norm (x - y) i
    have hj : ‖x j - y j‖ ≤ ‖x - y‖ := norm_le_pi_norm (x - y) j
    have hβe : 0 ≤ |β| * Real.exp |β| := by positivity
    calc |Real.exp (β * ⟪x i, x j⟫) - Real.exp (β * ⟪y i, y j⟫)|
        ≤ (|β| * Real.exp |β|) * (2 * ‖x - y‖) :=
          h1.trans (mul_le_mul_of_nonneg_left (by linarith) hβe)
      _ = 2 * |β| * Real.exp |β| * ‖x - y‖ := by ring
  have hZ_diff : |Zx - Zy| ≤ (Fintype.card ι : ℝ) * (2 * |β| * Real.exp |β| * ‖x - y‖) := by
    dsimp only [Zx, Zy]
    rw [saPartition_def, saPartition_def, ← Finset.sum_sub_distrib]
    exact (Finset.abs_sum_le_sum_abs _ _).trans <|
      (Finset.sum_le_sum fun j _ => hexp_diff j).trans_eq (by simp [Finset.sum_const, nsmul_eq_mul])
  have hu_diff : ‖ux - uy‖ ≤
      (Fintype.card ι : ℝ) * (2 * |β| * Real.exp |β| * ‖x - y‖) + Zy * ‖x - y‖ := by
    have hsum := norm_sum_smul_sub_sum_smul_le
      (a := fun j => Real.exp (β * ⟪x i, x j⟫)) (b := fun j => Real.exp (β * ⟪y i, y j⟫))
      (y := y) hx
    have h1 : ∑ j : ι, |Real.exp (β * ⟪x i, x j⟫) - Real.exp (β * ⟪y i, y j⟫)| ≤
        (Fintype.card ι : ℝ) * (2 * |β| * Real.exp |β| * ‖x - y‖) :=
      (Finset.sum_le_sum fun j _ => hexp_diff j).trans_eq (by simp [Finset.sum_const, nsmul_eq_mul])
    have h2 : ∑ j : ι, |Real.exp (β * ⟪y i, y j⟫)| = Zy := by
      simp [Zy, saPartition_def, abs_of_pos (Real.exp_pos _)]
    rw [h2] at hsum
    exact hsum.trans (add_le_add h1 le_rfl)
  have hZy_inv : Zy⁻¹ * (Fintype.card ι : ℝ) ≤ Real.exp |β| := by
    rw [inv_mul_le_iff₀ hZy_pos]
    calc (Fintype.card ι : ℝ) = ((Fintype.card ι : ℝ) * Real.exp (-|β|)) * Real.exp |β| := by
          rw [mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one]
      _ ≤ Zy * Real.exp |β| := by
          gcongr
          exact saPartition_ge β hy i
  have hexp2 : Real.exp |β| * Real.exp |β| = Real.exp (2 * |β|) := by
    rw [← Real.exp_add, two_mul]
  have hd : Zx⁻¹ • ux - Zy⁻¹ • uy = (Zx⁻¹ - Zy⁻¹) • ux + Zy⁻¹ • (ux - uy) := by
    simp only [sub_smul, smul_sub]
    abel
  have h1 : ‖(Zx⁻¹ - Zy⁻¹) • ux‖ ≤ 2 * |β| * Real.exp (2 * |β|) * ‖x - y‖ := by
    rw [norm_smul, Real.norm_eq_abs,
      show Zx⁻¹ - Zy⁻¹ = (Zy - Zx) / (Zx * Zy) by field_simp [hZx_pos.ne', hZy_pos.ne'],
      abs_div, abs_sub_comm, abs_of_pos (mul_pos hZx_pos hZy_pos)]
    calc |Zx - Zy| / (Zx * Zy) * ‖ux‖
        ≤ |Zx - Zy| / (Zx * Zy) * Zx := by gcongr
      _ = Zy⁻¹ * |Zx - Zy| := by field_simp [hZx_pos.ne', hZy_pos.ne']
      _ ≤ (Zy⁻¹ * (Fintype.card ι : ℝ)) * (2 * |β| * Real.exp |β| * ‖x - y‖) := by
          have := mul_le_mul_of_nonneg_left hZ_diff (inv_nonneg.mpr hZy_pos.le)
          linarith
      _ ≤ Real.exp |β| * (2 * |β| * Real.exp |β| * ‖x - y‖) := by gcongr
      _ = 2 * |β| * Real.exp (2 * |β|) * ‖x - y‖ := by
          rw [← hexp2]
          ring
  have h2 : ‖Zy⁻¹ • (ux - uy)‖ ≤ (1 + 2 * |β| * Real.exp (2 * |β|)) * ‖x - y‖ := by
    rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hZy_pos.le)]
    calc Zy⁻¹ * ‖ux - uy‖
        ≤ Zy⁻¹ * ((Fintype.card ι : ℝ) * (2 * |β| * Real.exp |β| * ‖x - y‖) + Zy * ‖x - y‖) := by
          gcongr
      _ = (Zy⁻¹ * (Fintype.card ι : ℝ)) * (2 * |β| * Real.exp |β| * ‖x - y‖) + ‖x - y‖ := by
          field_simp [hZy_pos.ne']
      _ ≤ Real.exp |β| * (2 * |β| * Real.exp |β| * ‖x - y‖) + ‖x - y‖ := by gcongr
      _ = (1 + 2 * |β| * Real.exp (2 * |β|)) * ‖x - y‖ := by
          rw [← hexp2]
          ring
  rw [hd]
  linarith [norm_add_le ((Zx⁻¹ - Zy⁻¹) • ux) (Zy⁻¹ • (ux - uy))]

/-- Explicit Lipschitz bound for `saVel β` on unit-sphere configurations. -/
theorem saVel_norm_sub_le (β : ℝ) {x y : ι → E}
    (hx : ∀ j, ‖x j‖ = 1) (hy : ∀ j, ‖y j‖ = 1) (i : ι) :
    ‖saVel β x i - saVel β y i‖ ≤ (4 + 8 * |β| * Real.exp (2 * |β|)) * ‖x - y‖ := by
  let wx : E := (saPartition β x i)⁻¹ • ∑ j : ι, Real.exp (β * ⟪x i, x j⟫) • x j
  let wy : E := (saPartition β y i)⁻¹ • ∑ j : ι, Real.exp (β * ⟪y i, y j⟫) • y j
  have hwnorm (z : ι → E) (hz : ∀ j, ‖z j‖ = 1) :
      ‖(saPartition β z i)⁻¹ • ∑ j : ι, Real.exp (β * ⟪z i, z j⟫) • z j‖ ≤ 1 := by
    have hZ : 0 < saPartition β z i := saPartition_pos β z i
    rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hZ.le)]
    exact (mul_le_mul_of_nonneg_left (saWeightedSum_norm_le β hz i) (inv_nonneg.mpr hZ.le)).trans_eq
      (inv_mul_cancel₀ hZ.ne')
  have hrew (z : ι → E) : saVel β z i =
      sphereProj (z i) ((saPartition β z i)⁻¹ • ∑ j : ι, Real.exp (β * ⟪z i, z j⟫) • z j) := by
    rw [saVel_def, sphereProj_smul]
  rw [hrew x, hrew y]
  have hproj := norm_sphereProj_sub_le (hx i) (hy i) wx wy
  have hw := saVel_weights_sub_le β hx hy i
  have hxy : (‖wx‖ + ‖wy‖) * ‖x i - y i‖ ≤ 2 * ‖x - y‖ :=
    mul_le_mul (by linarith [hwnorm x hx, hwnorm y hy]) (norm_le_pi_norm (x - y) i)
      (norm_nonneg _) (by norm_num)
  linarith

/-- At `β = 0`, normalized self-attention coincides with unnormalized self-attention for the
constant kernel `g' ≡ 1`. -/
theorem saVel_zero_eq_usaVel (x : ι → E) (i : ι) :
    saVel 0 x i = usaVel (fun _ => 1) x i := by
  simp [saVel_def, saPartition_def, usaVel_def, sphereProj_smul, Finset.sum_const]

/-- Every constant single-cluster configuration `x_i(t) ≡ u` (`‖u‖ = 1`) is an exact equilibrium
solution of the SA flow. -/
theorem consensus_is_sa_solution (β : ℝ) {u : E} (hu : ‖u‖ = 1) (t : ℝ) (i : ι) :
    HasDerivAt (fun _ : ℝ => u) (saVel β (fun _ : ι => u) i) t := by
  have hzero : saVel β (fun _ : ι => u) i = 0 := by
    simp only [saVel_def, ← Finset.sum_smul, sphereProj_self_smul hu, smul_zero]
  rw [hzero]
  exact hasDerivAt_const t u

/-- **Asymptotic stationarity of SA ([Geshkovski2025]):** for every `β : ℝ`, every spherical SA
trajectory satisfies `‖saVel β (x t) i‖ → 0` as `t → ∞`. -/
theorem sa_asymptotic_stationarity (β : ℝ) {x : ℝ → ι → E}
    (h0 : ∀ i, ‖x 0 i‖ = 1)
    (hx : ∀ t i, HasDerivAt (fun s => x s i) (saVel β (x t) i) t) (i : ι) :
    Tendsto (fun t => ‖saVel β (x t) i‖) atTop (𝓝 0) := by
  by_cases hβ : β = 0
  · subst hβ
    have hx' (t : ℝ) (j : ι) : HasDerivAt (fun s => x s j) (usaVel (fun _ => 1) (x t) j) t := by
      simpa [saVel_zero_eq_usaVel] using hx t j
    exact (usa_asymptotic_stationarity (g := id) (g' := fun _ => 1)
      (fun s => hasDerivAt_id s) continuous_const h0 hx' i).congr
      fun t => by rw [saVel_zero_eq_usaVel]
  · have : Nonempty ι := ⟨i⟩
    have hNpos : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
    have hunit : ∀ t j, ‖x t j‖ = 1 := sa_sphere_invariant β hx h0
    have hvel_le (t : ℝ) (j : ι) : ‖saVel β (x t) j‖ ≤ 1 := saVel_norm_le β (hunit t) j
    have hx_lip := pi_lip_of_hasDerivAt zero_le_one hx hvel_le
    let f : ℝ → ℝ := fun t => ‖saVel β (x t) i‖ ^ 2
    have hf_uc : UniformContinuousOn f (Ici 0) :=
      uniformContinuousOn_of_lipschitz (L := 2 * (4 + 8 * |β| * Real.exp (2 * |β|))) (by positivity)
        fun s t _ _ => by
          dsimp only [f]
          rw [sq_sub_sq, abs_mul, abs_of_nonneg (by positivity)]
          have hdiff : |‖saVel β (x s) i‖ - ‖saVel β (x t) i‖| ≤
              (4 + 8 * |β| * Real.exp (2 * |β|)) * |s - t| :=
            (abs_norm_sub_norm_le _ _).trans <|
              (saVel_norm_sub_le β (hunit s) (hunit t) i).trans <| by
                have := hx_lip s t
                rw [one_mul] at this
                gcongr
          calc (‖saVel β (x s) i‖ + ‖saVel β (x t) i‖) *
                  |‖saVel β (x s) i‖ - ‖saVel β (x t) i‖|
              ≤ 2 * ((4 + 8 * |β| * Real.exp (2 * |β|)) * |s - t|) :=
                mul_le_mul (by linarith [hvel_le s i, hvel_le t i]) hdiff (abs_nonneg _)
                  (by norm_num)
            _ = 2 * (4 + 8 * |β| * Real.exp (2 * |β|)) * |s - t| := by ring
    let Mpot : ℝ := |β|⁻¹ * Real.exp |β|
    let c : ℝ := (Fintype.card ι : ℝ)⁻¹ * Real.exp (-|β|)
    have hc_pos : 0 < c := by
      dsimp [c]
      positivity
    have hf_int (T : ℝ) (hT : T ∈ Ici (0 : ℝ)) :
        ∫ t in (0 : ℝ)..T, f t ≤ c⁻¹ * (Mpot / 2 - saEnergy β (x 0)) := by
      have hxc (j : ι) : Continuous (fun s => x s j) :=
        (show Differentiable ℝ (fun s => x s j) from fun s => (hx s j).differentiableAt).continuous
      have hZc (j : ι) : Continuous (fun s => saPartition β (x s) j) := by
        simp only [saPartition_def]
        fun_prop
      have hvc (j : ι) : Continuous (fun s => saVel β (x s) j) := by
        simp only [saVel_def, sphereProj]
        exact ((hZc j).inv₀ fun s => (saPartition_pos β (x s) j).ne').smul (by fun_prop)
      have hdish_cont : Continuous (fun s =>
          ((Fintype.card ι : ℝ) ^ 2)⁻¹ *
            ∑ j : ι, saPartition β (x s) j * ‖saVel β (x s) j‖ ^ 2) := by
        fun_prop
      have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
        (fun t _ => sa_energy_deriv hβ (hunit t) (hx t)) (hdish_cont.intervalIntegrable 0 T)
      have hE_le : saEnergy β (x T) ≤ Mpot / 2 := by
        rw [saEnergy_eq_interactionEnergy]
        refine interactionEnergy_le_of_bound (fun s hs => ?_) (hunit T)
        calc β⁻¹ * Real.exp (β * s)
            ≤ |β⁻¹ * Real.exp (β * s)| := le_abs_self _
          _ = |β|⁻¹ * Real.exp (β * s) := by rw [abs_mul, abs_inv, abs_of_pos (Real.exp_pos _)]
          _ ≤ Mpot := by
              dsimp [Mpot]
              gcongr
              calc β * s ≤ |β * s| := le_abs_self _
                _ = |β| * |s| := abs_mul β s
                _ ≤ |β| * 1 := mul_le_mul_of_nonneg_left (abs_le.mpr hs) (abs_nonneg β)
                _ = |β| := mul_one _
      have hle : ∫ t in (0 : ℝ)..T, (c * f t) ≤
          ∫ t in (0 : ℝ)..T, (((Fintype.card ι : ℝ) ^ 2)⁻¹ *
            ∑ j : ι, saPartition β (x t) j * ‖saVel β (x t) j‖ ^ 2) :=
        intervalIntegral.integral_mono_on hT
          ((continuous_const.mul ((hvc i).norm.pow 2)).intervalIntegrable 0 T)
          (hdish_cont.intervalIntegrable 0 T) fun t _ => by
            have hsingle : saPartition β (x t) i * f t ≤
                ∑ j : ι, saPartition β (x t) j * ‖saVel β (x t) j‖ ^ 2 := by
              dsimp only [f]
              exact Finset.single_le_sum
                (f := fun j => saPartition β (x t) j * ‖saVel β (x t) j‖ ^ 2)
                (fun j _ => mul_nonneg (saPartition_pos β (x t) j).le (sq_nonneg _))
                (Finset.mem_univ i)
            calc c * f t
                = ((Fintype.card ι : ℝ) ^ 2)⁻¹ *
                    (((Fintype.card ι : ℝ) * Real.exp (-|β|)) * f t) := by
                  dsimp only [c]
                  field_simp [hNpos.ne']
              _ ≤ ((Fintype.card ι : ℝ) ^ 2)⁻¹ * (saPartition β (x t) i * f t) :=
                  mul_le_mul_of_nonneg_left
                    (mul_le_mul_of_nonneg_right (saPartition_ge β (hunit t) i) (sq_nonneg _))
                    (by positivity)
              _ ≤ _ := mul_le_mul_of_nonneg_left hsingle (by positivity)
      rw [intervalIntegral.integral_const_mul] at hle
      calc ∫ t in (0 : ℝ)..T, f t = c⁻¹ * (c * ∫ t in (0 : ℝ)..T, f t) := by
            field_simp [hc_pos.ne']
        _ ≤ c⁻¹ * (Mpot / 2 - saEnergy β (x 0)) := by
            gcongr
            linarith
    have hsq_lim : Tendsto f atTop (𝓝 0) :=
      tendsto_zero_of_integral_le (fun _ _ => sq_nonneg _) hf_int hf_uc
    have hsqrt := (Real.continuous_sqrt.tendsto 0).comp hsq_lim
    rw [Real.sqrt_zero] at hsqrt
    exact hsqrt.congr fun t => Real.sqrt_sq (norm_nonneg _)

/-! ### Non-vacuity witness -/

/-- Witness: a constant unit-vector configuration `x_i(t) ≡ u` on `Fin 2` in `ℝ` satisfies
`‖saVel β (x t) 0‖ → 0`. -/
private example (β : ℝ) :
    Tendsto (fun _ : ℝ => ‖saVel β (fun _ : Fin 2 => (1 : ℝ)) 0‖) atTop (𝓝 0) :=
  sa_asymptotic_stationarity (ι := Fin 2) (E := ℝ) β (x := fun _ _ => (1 : ℝ))
    (fun _ => by norm_num)
    (fun t i => consensus_is_sa_solution β (by norm_num) t i) 0

end Cslib.MachineLearning.Transformers.GLPR
