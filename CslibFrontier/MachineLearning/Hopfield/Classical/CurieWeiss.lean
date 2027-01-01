/-
Copyright (c) 2026 Google LLC. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Will Oursler
-/

module
-- upstream: candidate

public import CslibFrontier.Init
public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.Convex.Function
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import CslibFrontier.Foundations.Analysis.SpecialFunctions.Hyperbolic
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Topology.Order.IntermediateValue

/-!
# Zero-field Curie–Weiss variational potential, spontaneous magnetization, and limiting pressure

Formalizes the zero-field Curie–Weiss mean-field variational problem used as the reference free
energy for classical Hopfield thermodynamics (tracked in #24372; the planned partition-function
and pressure layer consumes `cwPhi`, `cwSpontMag`, `cwLimPressure`, and
`strictConcaveOn_log_cosh_sqrt`):

* **Strict concavity of `s ↦ log cosh √(c s)`** (`strictConcaveOn_log_cosh_sqrt`): for `c > 0`,
  `s ↦ log (cosh √(c s))` is strictly concave on `[0, ∞)`.
* **Curie–Weiss variational potential** (`cwPhi β m = log cosh (β m) - β m² / 2`): even, smooth,
  with derivative `β (tanh (β m) - m)`.
* **Spontaneous magnetization** (`cwSpontMag β`): `0` for `β ≤ 1`, and the unique root in `(0, 1)`
  of `m = tanh (β m)` for `β > 1` (`existsUnique_pos_root_tanh`).
* **Limiting Curie–Weiss pressure** (`cwLimPressure β = log 2 + ⨆ m, cwPhi β m`): equals `log 2`
  in the paramagnetic regime `0 ≤ β ≤ 1` (`cwLimPressure_of_le_one`) and
  `log 2 + cwPhi β (cwSpontMag β)` in the ferromagnetic regime `β > 1`
  (`cwLimPressure_of_one_lt`).
-/

public noncomputable section

namespace Cslib.MachineLearning.Hopfield.Classical

private theorem one_lt_cosh_of_ne_zero {z : ℝ} (hz : z ≠ 0) : 1 < Real.cosh z := by
  have hsq : Real.cosh z ^ 2 - Real.sinh z ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq z
  have hsinh : Real.sinh z ≠ 0 := fun h => by
    rw [Real.sinh_eq] at h
    have : z = -z := Real.exp_injective (by linarith)
    exact hz (by linarith)
  have hpos : 0 < Real.sinh z ^ 2 := sq_pos_of_ne_zero hsinh
  nlinarith [Real.cosh_pos z]

private theorem self_lt_sinh_of_pos {u : ℝ} (hu : 0 < u) : u < Real.sinh u := by
  let f : ℝ → ℝ := fun t => Real.sinh t - t
  have hcont : ContinuousOn f (Set.Ici 0) := (Real.continuous_sinh.sub continuous_id).continuousOn
  have hpos : ∀ x ∈ interior (Set.Ici (0 : ℝ)), 0 < deriv f x := by
    intro x hx
    rw [interior_Ici] at hx
    have hd : HasDerivAt f (Real.cosh x - 1) x := (Real.hasDerivAt_sinh x).sub (hasDerivAt_id x)
    rw [hd.deriv]
    linarith [one_lt_cosh_of_ne_zero hx.ne']
  have h := (strictMonoOn_of_deriv_pos (convex_Ici 0) hcont hpos)
    (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hu.le) hu
  simp only [f, Real.sinh_zero, sub_zero] at h
  linarith

private theorem tanh_sq_lt_one (x : ℝ) : Real.tanh x ^ 2 < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, div_pow, div_lt_one (sq_pos_of_pos (Real.cosh_pos x))]
  linarith [Real.cosh_sq_sub_sinh_sq x]

private theorem tanh_lt_self_of_pos {z : ℝ} (hz : 0 < z) : Real.tanh z < z := by
  let f : ℝ → ℝ := fun t => t - Real.tanh t
  have hcont : ContinuousOn f (Set.Ici 0) :=
    (continuous_id.sub Cslib.ForMathlib.Real.continuous_tanh).continuousOn
  have hpos : ∀ x ∈ interior (Set.Ici (0 : ℝ)), 0 < deriv f x := by
    intro x hx
    rw [interior_Ici] at hx
    have hd : HasDerivAt f (1 - (Real.cosh x)⁻¹ ^ 2) x :=
      (hasDerivAt_id x).fun_sub (Cslib.ForMathlib.Real.hasDerivAt_tanh x)
    rw [hd.deriv, inv_pow, sub_pos, inv_lt_one_iff₀]
    exact Or.inr (by nlinarith [one_lt_cosh_of_ne_zero hx.ne'])
  have h := (strictMonoOn_of_deriv_pos (convex_Ici 0) hcont hpos)
    (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hz.le) hz
  simp only [f, Real.tanh_zero, sub_zero] at h
  linarith

private theorem log_cosh_lt_sq_div_two {z : ℝ} (hz : z ≠ 0) :
    Real.log (Real.cosh z) < z ^ 2 / 2 := by
  have hpos : ∀ w : ℝ, 0 < w → Real.log (Real.cosh w) < w ^ 2 / 2 := by
    intro w hw
    let g : ℝ → ℝ := fun t => t ^ 2 / 2 - Real.log (Real.cosh t)
    have hcont : ContinuousOn g (Set.Ici 0) :=
      (((continuous_pow 2).div_const 2).sub
        (Real.continuous_cosh.log fun t => (Real.cosh_pos t).ne')).continuousOn
    have hderiv_pos : ∀ x ∈ interior (Set.Ici (0 : ℝ)), 0 < deriv g x := by
      intro x hx
      rw [interior_Ici] at hx
      have hd1 : HasDerivAt (fun t : ℝ => t ^ 2 / 2) x x := by
        simpa using (hasDerivAt_pow 2 x).div_const 2
      have hd2 : HasDerivAt (fun t : ℝ => Real.log (Real.cosh t)) (Real.tanh x) x := by
        simpa [Real.tanh_eq_sinh_div_cosh] using (Real.hasDerivAt_cosh x).log (Real.cosh_pos x).ne'
      rw [(hd1.fun_sub hd2).deriv]
      linarith [tanh_lt_self_of_pos hx]
    have h := (strictMonoOn_of_deriv_pos (convex_Ici 0) hcont hderiv_pos)
      (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hw.le) hw
    simp only [g, zero_pow two_ne_zero, zero_div, Real.cosh_zero, Real.log_one, sub_zero] at h
    linarith
  rcases lt_or_gt_of_ne hz with hneg | hgt
  · simpa [Real.cosh_neg, neg_sq] using hpos (-z) (neg_pos.mpr hneg)
  · exact hpos z hgt

private theorem strictAntiOn_tanh_div_self :
    StrictAntiOn (fun z : ℝ => Real.sinh z / (z * Real.cosh z)) (Set.Ioi 0) := by
  have hcont : ContinuousOn (fun z : ℝ => Real.sinh z / (z * Real.cosh z)) (Set.Ioi 0) :=
    Real.continuous_sinh.continuousOn.div
      (continuous_id.continuousOn.mul Real.continuous_cosh.continuousOn)
      fun z hz => mul_ne_zero (Set.mem_Ioi.mp hz).ne' (Real.cosh_pos z).ne'
  refine strictAntiOn_of_deriv_neg (convex_Ioi 0) hcont fun z hz => ?_
  rw [interior_Ioi] at hz
  have hdenom_ne : z * Real.cosh z ≠ 0 := mul_ne_zero hz.ne' (Real.cosh_pos z).ne'
  have hd_denom : HasDerivAt (fun t : ℝ => t * Real.cosh t)
      (Real.cosh z + z * Real.sinh z) z :=
    ((hasDerivAt_id z).mul (Real.hasDerivAt_cosh z)).congr_deriv (by simp)
  rw [((Real.hasDerivAt_sinh z).fun_div hd_denom hdenom_ne).deriv]
  apply div_neg_of_neg_of_pos _ (sq_pos_of_ne_zero hdenom_ne)
  have hcs : Real.cosh z ^ 2 - Real.sinh z ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq z
  have hnum : Real.cosh z * (z * Real.cosh z) - Real.sinh z * (Real.cosh z + z * Real.sinh z) =
      z * (Real.cosh z ^ 2 - Real.sinh z ^ 2) - Real.sinh z * Real.cosh z := by ring
  rw [hnum, hcs, mul_one]
  have h2 : Real.sinh (2 * z) = 2 * Real.sinh z * Real.cosh z := by
    rw [Real.sinh_eq, Real.sinh_eq, Real.cosh_eq,
      show 2 * z = z + z by ring, Real.exp_add, show -(z + z) = -z + -z by ring, Real.exp_add]
    ring
  have hz0 : 0 < z := hz
  linarith [self_lt_sinh_of_pos (show 0 < 2 * z by linarith)]

/-- For `c > 0`, `s ↦ log cosh √(c s)` is strictly concave on `[0, ∞)`. -/
theorem strictConcaveOn_log_cosh_sqrt {c : ℝ} (hc : 0 < c) :
    StrictConcaveOn ℝ (Set.Ici 0) (fun s : ℝ => Real.log (Real.cosh (Real.sqrt (c * s)))) := by
  let η : ℝ → ℝ := fun s => Real.log (Real.cosh (Real.sqrt (c * s)))
  have hcont : ContinuousOn η (Set.Ici 0) :=
    ((Real.continuous_cosh.comp
      (Real.continuous_sqrt.comp (continuous_const.mul continuous_id))).log
      (fun _ => (Real.cosh_pos _).ne')).continuousOn
  have hderiv : ∀ s ∈ Set.Ioi (0 : ℝ),
      deriv η s = (c / 2) * (Real.sinh (Real.sqrt (c * s)) /
        (Real.sqrt (c * s) * Real.cosh (Real.sqrt (c * s)))) := by
    intro s hs
    have hcs : 0 < c * s := mul_pos hc hs
    have h1 : HasDerivAt (fun t : ℝ => c * t) c s := by
      simpa using (hasDerivAt_id s).const_mul c
    have h2 : HasDerivAt (fun t : ℝ => Real.sqrt (c * t)) (c / (2 * Real.sqrt (c * s))) s :=
      ((Real.hasDerivAt_sqrt hcs.ne').comp s h1).congr_deriv (by ring)
    have h4 : HasDerivAt η
        (Real.sinh (Real.sqrt (c * s)) * (c / (2 * Real.sqrt (c * s))) /
          Real.cosh (Real.sqrt (c * s))) s :=
      ((Real.hasDerivAt_cosh _).comp s h2).log (Real.cosh_pos _).ne'
    rw [h4.deriv]
    have hsq : Real.sqrt (c * s) ≠ 0 := (Real.sqrt_pos.mpr hcs).ne'
    have hch : Real.cosh (Real.sqrt (c * s)) ≠ 0 := (Real.cosh_pos _).ne'
    field_simp [hsq, hch]
  have hanti : StrictAntiOn (deriv η) (interior (Set.Ici 0)) := by
    rw [interior_Ici]
    intro s₁ hs₁ s₂ hs₂ hlt
    rw [hderiv s₁ hs₁, hderiv s₂ hs₂]
    refine mul_lt_mul_of_pos_left ?_ (half_pos hc)
    exact strictAntiOn_tanh_div_self (Real.sqrt_pos.mpr (mul_pos hc hs₁))
      (Real.sqrt_pos.mpr (mul_pos hc hs₂))
      (Real.sqrt_lt_sqrt (mul_pos hc hs₁).le (mul_lt_mul_of_pos_left hlt hc))
  exact hanti.strictConcaveOn_of_deriv (convex_Ici 0) hcont

/-- Zero-field Curie–Weiss variational potential `φ_β(m) = log cosh (β m) - β m² / 2`. -/
def cwPhi (β m : ℝ) : ℝ :=
  Real.log (Real.cosh (β * m)) - β * m ^ 2 / 2

/-- Defining equation of `cwPhi`. -/
theorem cwPhi_def (β m : ℝ) :
    cwPhi β m = Real.log (Real.cosh (β * m)) - β * m ^ 2 / 2 := by
  rfl

/-- `cwPhi β 0 = 0`. -/
@[simp]
theorem cwPhi_zero (β : ℝ) : cwPhi β 0 = 0 := by simp [cwPhi_def]

/-- `cwPhi β` is even in `m`. -/
theorem cwPhi_neg (β m : ℝ) : cwPhi β (-m) = cwPhi β m := by
  simp [cwPhi_def, mul_neg, Real.cosh_neg]

/-- `cwPhi β` is continuous in `m`. -/
theorem cwPhi_continuous (β : ℝ) : Continuous (cwPhi β) :=
  ((Real.continuous_cosh.comp (continuous_const.mul continuous_id)).log
    fun _ => (Real.cosh_pos _).ne').sub ((continuous_const.mul (continuous_pow 2)).div_const 2)

/-- Derivative of `cwPhi β` at `m`: `β * (tanh (β * m) - m)`. -/
theorem cwPhi_hasDerivAt (β m : ℝ) :
    HasDerivAt (cwPhi β) (β * (Real.tanh (β * m) - m)) m := by
  have h1 : HasDerivAt (fun t : ℝ => Real.cosh (β * t)) (Real.sinh (β * m) * β) m := by
    have h0 : HasDerivAt (fun t : ℝ => β * t) β m := by
      simpa using (hasDerivAt_id m).const_mul β
    exact (Real.hasDerivAt_cosh (β * m)).comp m h0
  have h2 : HasDerivAt (fun t : ℝ => Real.log (Real.cosh (β * t))) (β * Real.tanh (β * m)) m := by
    refine (h1.log (Real.cosh_pos _).ne').congr_deriv ?_
    rw [Real.tanh_eq_sinh_div_cosh]
    ring
  have h3 : HasDerivAt (fun t : ℝ => β * t ^ 2 / 2) (β * m) m := by
    refine (((hasDerivAt_pow 2 m).const_mul β).div_const 2).congr_deriv ?_
    norm_num
    ring
  exact (h2.sub h3).congr_deriv (by ring)

/-- For `0 < β ≤ 1` and `m ≠ 0`, `cwPhi β m < 0`. -/
theorem cwPhi_lt_zero_of_ne_zero {β : ℝ} (hβ0 : 0 < β) (hβ1 : β ≤ 1) {m : ℝ} (hm : m ≠ 0) :
    cwPhi β m < 0 := by
  rw [cwPhi_def]
  have hlt := log_cosh_lt_sq_div_two (mul_ne_zero hβ0.ne' hm)
  have hnn : 0 ≤ β * (1 - β) * m ^ 2 := by nlinarith [sq_nonneg m]
  nlinarith

/-- For `0 ≤ β ≤ 1`, `m = 0` is a global maximizer of `cwPhi β`. -/
theorem cwPhi_isMax_zero_of_le_one {β : ℝ} (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1) :
    IsMaxOn (cwPhi β) Set.univ 0 := by
  intro m _
  change cwPhi β m ≤ cwPhi β 0
  rw [cwPhi_zero, cwPhi_def]
  have hle : Real.log (Real.cosh (β * m)) ≤ (β * m) ^ 2 / 2 :=
    (Real.log_le_iff_le_exp (Real.cosh_pos _)).mpr (Real.cosh_le_exp_half_sq _)
  have hnn : 0 ≤ β * (1 - β) * m ^ 2 := mul_nonneg (mul_nonneg hβ0 (by linarith)) (sq_nonneg m)
  nlinarith

private theorem tanh_div_eq_sinh_div {z : ℝ} (hz : z ≠ 0) :
    Real.tanh z / z = Real.sinh z / (z * Real.cosh z) := by
  rw [Real.tanh_eq_sinh_div_cosh]
  field_simp [hz, (Real.cosh_pos z).ne']

/-- For `β > 1`, there is a unique `m ∈ (0, 1)` solving `m = tanh (β * m)`. -/
theorem existsUnique_pos_root_tanh {β : ℝ} (hβ : 1 < β) :
    ∃! m : ℝ, m ∈ Set.Ioo (0 : ℝ) 1 ∧ m = Real.tanh (β * m) := by
  have hβpos : 0 < β := by linarith
  let f : ℝ → ℝ := fun m => m - Real.tanh (β * m)
  have hf_cont : Continuous f :=
    continuous_id.sub (Cslib.ForMathlib.Real.continuous_tanh.comp
      (continuous_const.mul continuous_id))
  set a : ℝ := min (1 / 2 : ℝ) (Real.sqrt ((β - 1) / β ^ 3))
  have hrad_pos : 0 < (β - 1) / β ^ 3 := div_pos (by linarith) (by positivity)
  have hapos : 0 < a := lt_min (by norm_num) (Real.sqrt_pos.mpr hrad_pos)
  have halt1 : a < 1 := lt_of_le_of_lt (min_le_left _ _) (by norm_num)
  have hfa : f a < 0 := by
    have hasq : a ^ 2 ≤ (β - 1) / β ^ 3 := by
      have hale : a ≤ Real.sqrt ((β - 1) / β ^ 3) := min_le_right _ _
      calc a ^ 2 ≤ (Real.sqrt ((β - 1) / β ^ 3)) ^ 2 := by nlinarith
        _ = (β - 1) / β ^ 3 := Real.sq_sqrt hrad_pos.le
    have hcub := Cslib.ForMathlib.Real.tanh_ge_sub_cube_div_three (mul_pos hβpos hapos).le
    have hba2 : β ^ 3 * a ^ 2 ≤ β - 1 := by rwa [le_div_iff₀' (by positivity : 0 < β ^ 3)] at hasq
    have hgap : 0 < a * ((β - 1) - β ^ 3 * a ^ 2 / 3) := mul_pos hapos (by linarith)
    dsimp [f]
    nlinarith
  have hf1 : 0 < f 1 := by
    dsimp [f]
    rw [mul_one]
    have hsq := tanh_sq_lt_one β
    nlinarith
  obtain ⟨m₀, hm₀, hfm₀⟩ := intermediate_value_Ioo halt1.le hf_cont.continuousOn ⟨hfa, hf1⟩
  have hm₀_eq : m₀ = Real.tanh (β * m₀) := by
    dsimp [f] at hfm₀
    linarith
  refine ⟨m₀, ⟨⟨lt_trans hapos hm₀.left, hm₀.right⟩, hm₀_eq⟩, ?_⟩
  rintro m ⟨hm_Ioo, hm_eq⟩
  have hq : ∀ x : ℝ, 0 < x → x = Real.tanh (β * x) →
      Real.sinh (β * x) / ((β * x) * Real.cosh (β * x)) = β⁻¹ := fun x hx hxe => by
    rw [← tanh_div_eq_sinh_div (mul_pos hβpos hx).ne', ← hxe]
    field_simp [hβpos.ne', hx.ne']
  have hinj := strictAntiOn_tanh_div_self.injOn (mul_pos hβpos hm_Ioo.left)
    (mul_pos hβpos (lt_trans hapos hm₀.left))
    ((hq m hm_Ioo.left hm_eq).trans (hq m₀ (lt_trans hapos hm₀.left) hm₀_eq).symm)
  exact mul_left_cancel₀ hβpos.ne' hinj

/-- Zero-field Curie–Weiss spontaneous magnetization: the unique root of `m = tanh (β * m)` in
`(0, 1)` for `1 < β`, and `0` for `β ≤ 1`. -/
def cwSpontMag (β : ℝ) : ℝ :=
  if hβ : 1 < β then (existsUnique_pos_root_tanh hβ).choose else 0

/-- `cwSpontMag β = 0` in the paramagnetic regime `β ≤ 1`. -/
theorem cwSpontMag_eq_zero_of_le_one {β : ℝ} (hβ : β ≤ 1) : cwSpontMag β = 0 := by
  simp [cwSpontMag, not_lt.mpr hβ]

/-- For `β > 1`, `cwSpontMag β ∈ (0, 1)`. -/
theorem cwSpontMag_mem_Ioo {β : ℝ} (hβ : 1 < β) : cwSpontMag β ∈ Set.Ioo (0 : ℝ) 1 := by
  simp only [cwSpontMag, hβ, ↓reduceDIte]
  exact (existsUnique_pos_root_tanh hβ).choose_spec.left.left

/-- For `β > 1`, `0 < cwSpontMag β`. -/
theorem cwSpontMag_pos {β : ℝ} (hβ : 1 < β) : 0 < cwSpontMag β :=
  (cwSpontMag_mem_Ioo hβ).left

/-- For `β > 1`, `cwSpontMag β` satisfies the mean-field fixed-point equation
`m = tanh (β * m)`. -/
theorem cwSpontMag_eq_tanh {β : ℝ} (hβ : 1 < β) :
    cwSpontMag β = Real.tanh (β * cwSpontMag β) := by
  simp only [cwSpontMag, hβ, ↓reduceDIte]
  exact (existsUnique_pos_root_tanh hβ).choose_spec.left.right

private theorem cwSpontMag_lt_tanh_of_lt {β : ℝ} (hβ : 1 < β) {m : ℝ}
    (hm0 : 0 < m) (hmlt : m < cwSpontMag β) : m < Real.tanh (β * m) := by
  have hβpos : 0 < β := by linarith
  have hm₀pos : 0 < cwSpontMag β := cwSpontMag_pos hβ
  have hbm : 0 < β * m := mul_pos hβpos hm0
  have hanti := strictAntiOn_tanh_div_self (Set.mem_Ioi.mpr hbm)
    (Set.mem_Ioi.mpr (mul_pos hβpos hm₀pos)) (mul_lt_mul_of_pos_left hmlt hβpos)
  dsimp only at hanti
  rw [← tanh_div_eq_sinh_div hbm.ne', ← tanh_div_eq_sinh_div (mul_pos hβpos hm₀pos).ne',
    ← cwSpontMag_eq_tanh hβ, show cwSpontMag β / (β * cwSpontMag β) = β⁻¹ by
      field_simp [hβpos.ne', hm₀pos.ne'], lt_div_iff₀ hbm] at hanti
  calc m = β⁻¹ * (β * m) := by field_simp [hβpos.ne']
    _ < Real.tanh (β * m) := hanti

private theorem cwSpontMag_tanh_lt_of_gt {β : ℝ} (hβ : 1 < β) {m : ℝ}
    (hmgt : cwSpontMag β < m) : Real.tanh (β * m) < m := by
  have hβpos : 0 < β := by linarith
  have hm₀pos : 0 < cwSpontMag β := cwSpontMag_pos hβ
  have hbm : 0 < β * m := mul_pos hβpos (lt_trans hm₀pos hmgt)
  have hanti := strictAntiOn_tanh_div_self (Set.mem_Ioi.mpr (mul_pos hβpos hm₀pos))
    (Set.mem_Ioi.mpr hbm) (mul_lt_mul_of_pos_left hmgt hβpos)
  dsimp only at hanti
  rw [← tanh_div_eq_sinh_div hbm.ne', ← tanh_div_eq_sinh_div (mul_pos hβpos hm₀pos).ne',
    ← cwSpontMag_eq_tanh hβ, show cwSpontMag β / (β * cwSpontMag β) = β⁻¹ by
      field_simp [hβpos.ne', hm₀pos.ne'], div_lt_iff₀ hbm] at hanti
  calc Real.tanh (β * m) < β⁻¹ * (β * m) := hanti
    _ = m := by field_simp [hβpos.ne']

/-- For `β > 1`, `cwPhi β` is strictly smaller at any `m` with `|m| ≠ cwSpontMag β` than at
`cwSpontMag β`. -/
theorem cwPhi_lt_at_spontMag {β : ℝ} (hβ : 1 < β) {m : ℝ} (hm : |m| ≠ cwSpontMag β) :
    cwPhi β m < cwPhi β (cwSpontMag β) := by
  have hβpos : 0 < β := by linarith
  set m₀ := cwSpontMag β
  have heven : cwPhi β m = cwPhi β |m| := by
    rcases le_or_gt 0 m with h | h
    · rw [abs_of_nonneg h]
    · rw [abs_of_neg h, cwPhi_neg]
  rw [heven]
  have hmono : StrictMonoOn (cwPhi β) (Set.Icc 0 m₀) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc 0 m₀) (cwPhi_continuous β).continuousOn
      fun x hx => ?_
    rw [interior_Icc] at hx
    rw [(cwPhi_hasDerivAt β x).deriv]
    exact mul_pos hβpos (sub_pos.mpr (cwSpontMag_lt_tanh_of_lt hβ hx.left hx.right))
  have hanti : StrictAntiOn (cwPhi β) (Set.Ici m₀) := by
    refine strictAntiOn_of_deriv_neg (convex_Ici m₀) (cwPhi_continuous β).continuousOn
      fun x hx => ?_
    rw [interior_Ici] at hx
    rw [(cwPhi_hasDerivAt β x).deriv]
    exact mul_neg_of_pos_of_neg hβpos (sub_neg.mpr (cwSpontMag_tanh_lt_of_gt hβ hx))
  rcases lt_or_gt_of_ne hm with hlt | hgt
  · exact hmono ⟨abs_nonneg m, hlt.le⟩ ⟨(cwSpontMag_pos hβ).le, le_rfl⟩ hlt
  · exact hanti (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hgt.le) hgt

/-- For `β > 1`, `cwSpontMag β` is a global maximizer of `cwPhi β`. -/
theorem cwPhi_isMax_spontMag {β : ℝ} (hβ : 1 < β) :
    IsMaxOn (cwPhi β) Set.univ (cwSpontMag β) := by
  intro x _
  change cwPhi β x ≤ cwPhi β (cwSpontMag β)
  by_cases hx : |x| = cwSpontMag β
  · rcases (abs_eq (cwSpontMag_pos hβ).le).mp hx with rfl | rfl
    · exact le_rfl
    · rw [cwPhi_neg]
  · exact (cwPhi_lt_at_spontMag hβ hx).le

/-- For every `β ≥ 0`, `cwPhi β` attains a global maximum on `ℝ`. -/
theorem cwPhi_exists_global_max {β : ℝ} (hβ : 0 ≤ β) :
    ∃ m : ℝ, IsMaxOn (cwPhi β) Set.univ m := by
  rcases le_or_gt β 1 with hβ1 | hβ1
  · exact ⟨0, cwPhi_isMax_zero_of_le_one hβ hβ1⟩
  · exact ⟨cwSpontMag β, cwPhi_isMax_spontMag hβ1⟩

/-- Zero-field limiting Curie–Weiss pressure `p(β) = log 2 + ⨆ m : ℝ, cwPhi β m`. -/
def cwLimPressure (β : ℝ) : ℝ :=
  Real.log 2 + ⨆ m : ℝ, cwPhi β m

/-- Defining equation of `cwLimPressure`. -/
theorem cwLimPressure_def (β : ℝ) :
    cwLimPressure β = Real.log 2 + ⨆ m : ℝ, cwPhi β m := by
  rfl

/-- Evaluating `cwLimPressure β` at any global maximizer of `cwPhi β`. -/
theorem cwLimPressure_eq_of_isMax {β m : ℝ} (hm : IsMaxOn (cwPhi β) Set.univ m) :
    cwLimPressure β = Real.log 2 + cwPhi β m := by
  have hg : IsGreatest (Set.range (cwPhi β)) (cwPhi β m) := by
    refine ⟨⟨m, rfl⟩, ?_⟩
    rintro _ ⟨x, rfl⟩
    exact hm (Set.mem_univ x)
  rw [cwLimPressure_def, iSup, hg.csSup_eq]

/-- For `β ≥ 0`, `log 2 + cwPhi β m ≤ cwLimPressure β` for all `m : ℝ`. -/
theorem cwPhi_le_cwLimPressure {β : ℝ} (hβ : 0 ≤ β) (m : ℝ) :
    Real.log 2 + cwPhi β m ≤ cwLimPressure β := by
  obtain ⟨m₀, hm₀⟩ := cwPhi_exists_global_max hβ
  have hle : cwPhi β m ≤ cwPhi β m₀ := hm₀ (Set.mem_univ m)
  rw [cwLimPressure_eq_of_isMax hm₀]
  linarith

/-- In the paramagnetic regime `0 ≤ β ≤ 1`, `cwLimPressure β = log 2`. -/
theorem cwLimPressure_of_le_one {β : ℝ} (hβ0 : 0 ≤ β) (hβ1 : β ≤ 1) :
    cwLimPressure β = Real.log 2 := by
  rw [cwLimPressure_eq_of_isMax (cwPhi_isMax_zero_of_le_one hβ0 hβ1), cwPhi_zero, add_zero]

/-- In the ferromagnetic regime `β > 1`, `cwLimPressure β = log 2 + cwPhi β (cwSpontMag β)`. -/
theorem cwLimPressure_of_one_lt {β : ℝ} (hβ : 1 < β) :
    cwLimPressure β = Real.log 2 + cwPhi β (cwSpontMag β) :=
  cwLimPressure_eq_of_isMax (cwPhi_isMax_spontMag hβ)

/-- Non-vacuity and phase-transition witness: at the critical point `β = 1`, `cwSpontMag 1 = 0`
and `cwLimPressure 1 = log 2`; in the ferromagnetic phase `β = 2`, `cwSpontMag 2 ∈ (0, 1)` and
`cwLimPressure 2 > log 2`. -/
private example :
    cwSpontMag 1 = 0 ∧ cwLimPressure 1 = Real.log 2 ∧
      0 < cwSpontMag 2 ∧ cwSpontMag 2 < 1 ∧ Real.log 2 < cwLimPressure 2 := by
  have h2 : (1 : ℝ) < 2 := by norm_num
  have hmem := cwSpontMag_mem_Ioo h2
  have hlt : cwPhi 2 0 < cwPhi 2 (cwSpontMag 2) :=
    cwPhi_lt_at_spontMag h2 (by simpa using hmem.1.ne)
  rw [cwPhi_zero] at hlt
  refine ⟨cwSpontMag_eq_zero_of_le_one le_rfl, cwLimPressure_of_le_one zero_le_one le_rfl,
    hmem.1, hmem.2, ?_⟩
  rw [cwLimPressure_of_one_lt h2]
  linarith

end Cslib.MachineLearning.Hopfield.Classical
