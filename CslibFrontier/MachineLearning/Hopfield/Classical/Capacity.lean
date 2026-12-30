/-
Copyright (c) 2026 Google LLC. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Will Oursler
-/

module
-- upstream: candidate

public import CslibFrontier.Init
public import CslibFrontier.MachineLearning.Hopfield.Classical.Dynamics
public import Mathlib.Algebra.BigOperators.Expect
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.InformationTheory.Hamming
import CslibFrontier.Foundations.Data.Finset.Expect
import CslibFrontier.Probability.BitString.Rademacher
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# MPRV (1987) storage capacity and one-step error correction for classical Hopfield networks

Formalizes the finite-`N` and asymptotic storage-capacity achievability bounds of McEliece,
Posner, Rodemich, and Venkatesh [McEliece1987] for classical binary Hopfield networks under both
zero-diagonal (`hebbianZeroDiag`) and with-diagonal (`hebbianCoupling`) Hebbian couplings, with
zero thresholds and uniform i.i.d. Rademacher patterns `ξ : Fin M → Fin N → Bool` (averaged via
`Fintype.expect` `𝔼`):

* **Crosstalk sub-Gaussian tail (`expect_crosstalk_ge_le`):** for `m ≥ 1` interfering patterns,
  `N ≥ 2`, and `t ≥ 0`, `ℙ(crosstalk s τ i η ≥ t) ≤ exp (-t² / (2 m (N - 1)))`, proved directly
  from `Cslib.BitString.expect_exp_mul_sum_mul_signVal_le` and a sign-flipping bijection.
* **Finite-`N` stability & recovery bounds:** `mprv_neuron_error_prob_le`,
  `mprv_single_stability_prob_le`, `mprv_all_stability_prob_le`,
  `mprv_single_recovery_prob_le`, `mprv_all_recovery_prob_le`.
* **Asymptotic thresholds (`[McEliece1987]`):**
  - Single-pattern one-step recovery from Hamming radius `ρ N` (`0 ≤ ρ < 1/2`) and exact stability
    for `M(N) ≤ C (1 - 2ρ)² N / log N` with `C < 1/2` (`mprv_single_recovery_tendsto_zero`,
    `mprv_single_stability_tendsto_zero`).
  - All-pattern simultaneous one-step recovery and exact stability for
    `M(N) ≤ C (1 - 2ρ)² N / log N` with `C < 1/4` (`mprv_all_recovery_tendsto_zero`,
    `mprv_all_stability_tendsto_zero`).

## Main definitions

* `Cslib.MachineLearning.Hopfield.Classical.spinOverlap`: inner product
  `∑ j, signVal (x j) * signVal (τ j)` between two binary spin configurations.
* `Cslib.MachineLearning.Hopfield.Classical.crosstalk`: off-diagonal interference from `m`
  other patterns on neuron `i`.

## Main results

* `Cslib.MachineLearning.Hopfield.Classical.expect_crosstalk_ge_le`: finite-`N` sub-Gaussian
  tail bound for crosstalk.
* `Cslib.MachineLearning.Hopfield.Classical.mprv_single_stability_prob_le`,
  `Cslib.MachineLearning.Hopfield.Classical.mprv_all_stability_prob_le`: finite-`N` single- and
  all-pattern stability error bounds.
* `Cslib.MachineLearning.Hopfield.Classical.mprv_single_recovery_tendsto_zero`,
  `Cslib.MachineLearning.Hopfield.Classical.mprv_single_stability_tendsto_zero`: `C < 1/2`
  single-pattern capacity.
* `Cslib.MachineLearning.Hopfield.Classical.mprv_all_recovery_tendsto_zero`,
  `Cslib.MachineLearning.Hopfield.Classical.mprv_all_stability_tendsto_zero`: `C < 1/4`
  all-pattern simultaneous capacity.

## References

* [R. J. McEliece, E. C. Posner, E. R. Rodemich, and S. S. Venkatesh, *The capacity of the
  Hopfield associative memory*][McEliece1987], IEEE Trans. Inform. Theory 33(4), 461–482.
-/

public noncomputable section

namespace Cslib.MachineLearning.Hopfield.Classical

open Cslib.BitString Filter
open scoped BigOperators Topology

/-! ### Spin overlap and off-diagonal crosstalk -/

/-- Spin overlap `∑ j, signVal (x j) * signVal (τ j)` between two binary configurations. -/
def spinOverlap {N : ℕ} (x τ : Fin N → Bool) : ℝ :=
  ∑ j : Fin N, signVal (x j) * signVal (τ j)

/-- Defining formula for `spinOverlap`. -/
theorem spinOverlap_def {N : ℕ} (x τ : Fin N → Bool) :
    spinOverlap x τ = ∑ j : Fin N, signVal (x j) * signVal (τ j) := by
  rw [spinOverlap]

/-- Self-overlap of any `N`-spin configuration equals `N`. -/
@[simp]
theorem spinOverlap_self {N : ℕ} (x : Fin N → Bool) :
    spinOverlap x x = (N : ℝ) := by
  simp [spinOverlap_def, signVal_mul_self]

/-- Exact relation `spinOverlap x τ = N - 2 * hammingDist x τ`. -/
theorem spinOverlap_eq_sub_two_hammingDist {N : ℕ} (x τ : Fin N → Bool) :
    spinOverlap x τ = (N : ℝ) - 2 * (hammingDist x τ : ℝ) := by
  rw [spinOverlap_def, hammingDist, Finset.card_filter, Nat.cast_sum]
  have hterm (j : Fin N) :
      signVal (x j) * signVal (τ j) = 1 - 2 * ((if x j ≠ τ j then 1 else 0 : ℕ) : ℝ) := by
    cases x j <;> cases τ j <;> norm_num
  simp_rw [hterm, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one, ← Finset.mul_sum]

/-- Off-diagonal crosstalk from `m` interfering patterns `η : Fin m → Fin N → Bool` against
target sign `s` at neuron `i` and probe `τ`:
`∑ ν, (-signVal s * signVal (η ν i)) * ∑ j ≠ i, signVal (η ν j) * signVal (τ j)`. -/
def crosstalk {m N : ℕ} (s : Bool) (τ : Fin N → Bool) (i : Fin N)
    (η : Fin m → Fin N → Bool) : ℝ :=
  ∑ ν : Fin m, (-signVal s * signVal (η ν i)) *
    ∑ j ∈ Finset.univ.erase i, signVal (η ν j) * signVal (τ j)

/-- Defining formula for `crosstalk`. -/
theorem crosstalk_def {m N : ℕ} (s : Bool) (τ : Fin N → Bool) (i : Fin N)
    (η : Fin m → Fin N → Bool) :
    crosstalk s τ i η = ∑ ν : Fin m, (-signVal s * signVal (η ν i)) *
      ∑ j ∈ Finset.univ.erase i, signVal (η ν j) * signVal (τ j) := by
  rw [crosstalk]

/-! ### Finite uniform-expectation helpers -/

private theorem expect_indicator_nonneg {α : Type*} [Fintype α] (P : α → Prop)
    [DecidablePred P] :
    0 ≤ 𝔼 x : α, if P x then (1 : ℝ) else 0 :=
  Finset.expect_nonneg fun x _ => by split_ifs <;> norm_num

private theorem expect_indicator_mono {α : Type*} [Fintype α] {P Q : α → Prop}
    [DecidablePred P] [DecidablePred Q] (h : ∀ x, P x → Q x) :
    (𝔼 x : α, if P x then (1 : ℝ) else 0) ≤ 𝔼 x : α, if Q x then (1 : ℝ) else 0 :=
  Finset.expect_le_expect fun x _ => by
    by_cases hp : P x
    · simp [hp, h x hp]
    · simp only [hp, ↓reduceIte]; split_ifs <;> norm_num

private theorem expect_indicator_exists_le {α ι : Type*} [Fintype α] [Fintype ι]
    (P : ι → α → Prop) [∀ i, DecidablePred (P i)] [DecidablePred fun x => ∃ i, P i x] :
    (𝔼 x : α, if ∃ i, P i x then (1 : ℝ) else 0) ≤
      ∑ i : ι, 𝔼 x : α, if P i x then (1 : ℝ) else 0 := by
  rw [← Finset.expect_sum_comm]
  refine Finset.expect_le_expect fun x _ => ?_
  by_cases h : ∃ i, P i x
  · obtain ⟨i₀, hi₀⟩ := h
    rw [ite_eq_left ⟨i₀, hi₀⟩]
    calc (1 : ℝ) = if P i₀ x then 1 else 0 := by rw [ite_eq_left hi₀]
      _ ≤ ∑ i : ι, if P i x then (1 : ℝ) else 0 :=
        Finset.single_le_sum (f := fun i => if P i x then (1 : ℝ) else 0)
          (fun i _ => by split_ifs <;> norm_num) (Finset.mem_univ i₀)
  · rw [ite_eq_right h]
    exact Finset.sum_nonneg fun i _ => by split_ifs <;> norm_num

private theorem expect_prod_rows {m N : ℕ} (f : Fin m → (Fin N → Bool) → ℝ) :
    (𝔼 η : Fin m → Fin N → Bool, ∏ ν : Fin m, f ν (η ν)) =
      ∏ ν : Fin m, 𝔼 y : Fin N → Bool, f ν y := by
  induction m with
  | zero => simp [Fintype.expect_eq_sum_div_card]
  | succ m ih =>
    rw [Fin.expect_univ_cons, Fin.prod_univ_succ]
    simp_rw [Fin.prod_univ_succ, Fin.cons_zero, Fin.cons_succ]
    simp_rw [← Finset.mul_expect, ih]
    rw [← Finset.expect_mul]

private theorem expect_insertNth_le {m N : ℕ} (μ : Fin (m + 1))
    (P : (Fin (m + 1) → Fin N → Bool) → Prop) [DecidablePred P]
    {B : ℝ} (hB : ∀ x : Fin N → Bool,
      (𝔼 η : Fin m → Fin N → Bool, if P (μ.insertNth x η) then (1 : ℝ) else 0) ≤ B) :
    (𝔼 ξ : Fin (m + 1) → Fin N → Bool, if P ξ then (1 : ℝ) else 0) ≤ B := by
  let e : ((Fin N → Bool) × (Fin m → Fin N → Bool)) ≃ (Fin (m + 1) → Fin N → Bool) :=
    { toFun := fun p => μ.insertNth p.1 p.2
      invFun := fun ξ => (ξ μ, fun j => ξ (μ.succAbove j))
      left_inv := fun ⟨x, η⟩ => by ext <;> simp
      right_inv := fun ξ => by
        funext ν
        refine Fin.succAboveCases μ ?_ ?_ ν <;> simp }
  have h1 : (𝔼 ξ : Fin (m + 1) → Fin N → Bool, if P ξ then (1 : ℝ) else 0) =
      𝔼 p : (Fin N → Bool) × (Fin m → Fin N → Bool),
        if P (μ.insertNth p.1 p.2) then (1 : ℝ) else 0 :=
    (Fintype.expect_equiv e _ _ (fun _ => rfl)).symm
  rw [h1, Fintype.expect_prod_type]
  calc (𝔼 x : Fin N → Bool, 𝔼 η : Fin m → Fin N → Bool,
          if P (μ.insertNth x η) then (1 : ℝ) else 0)
      ≤ 𝔼 _x : Fin N → Bool, B := Finset.expect_le_expect fun x _ => hB x
    _ = B := Finset.expect_const Finset.univ_nonempty _

private theorem expect_subgaussian_tail {α : Type*} [Fintype α]
    (X : α → ℝ) {v : ℝ} (hv : 0 < v)
    (hmgf : ∀ lam : ℝ, 0 ≤ lam → (𝔼 x : α, Real.exp (lam * X x)) ≤ Real.exp (lam ^ 2 * v / 2))
    {t : ℝ} (ht : 0 ≤ t) :
    (𝔼 x : α, if t ≤ X x then (1 : ℝ) else 0) ≤ Real.exp (-(t ^ 2) / (2 * v)) := by
  classical
  let lam : ℝ := t / v
  have hlam : 0 ≤ lam := div_nonneg ht hv.le
  have hmarkov : Real.exp (lam * t) * (𝔼 x : α, if t ≤ X x then (1 : ℝ) else 0) ≤
      𝔼 x : α, Real.exp (lam * X x) := by
    rw [Finset.mul_expect]
    refine Finset.expect_le_expect fun x _ => ?_
    split_ifs with hx
    · rw [mul_one]
      exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hx hlam)
    · rw [mul_zero]
      exact (Real.exp_pos _).le
  have h1 : Real.exp (lam * t) * (𝔼 x : α, if t ≤ X x then (1 : ℝ) else 0) ≤
      Real.exp (lam ^ 2 * v / 2) := hmarkov.trans (hmgf lam hlam)
  rw [← le_div_iff₀' (Real.exp_pos _), ← Real.exp_sub] at h1
  refine h1.trans_eq ?_
  congr 1
  dsimp only [lam]
  field_simp [hv.ne']
  ring

/-! ### Crosstalk sub-Gaussian tail and signal-plus-crosstalk decompositions -/

/-- Single-row MGF bound for the off-diagonal crosstalk: for fixed `s`, `τ`, `i`, the `N - 1`
off-diagonal terms are jointly i.i.d. Rademacher under uniform `y : Fin N → Bool`. -/
theorem crosstalk_row_mgf_le {N : ℕ} (s : Bool) (τ : Fin N → Bool) (i : Fin N) (lam : ℝ) :
    (𝔼 y : Fin N → Bool,
      Real.exp (lam * ((-signVal s * signVal (y i)) *
        ∑ j ∈ Finset.univ.erase i, signVal (y j) * signVal (τ j)))) ≤
      Real.exp (lam ^ 2 * ((N - 1 : ℕ) : ℝ) / 2) := by
  let e : (Fin N → Bool) ≃ (Fin N → Bool) :=
    { toFun := fun y j => if j = i then y i else (!s ^^ (y i ^^ τ j)) ^^ y j
      invFun := fun y j => if j = i then y i else (!s ^^ (y i ^^ τ j)) ^^ y j
      left_inv := fun y => by
        funext j; by_cases hj : j = i
        · simp [hj]
        · simp only [↓reduceIte, hj]
          cases s <;> cases y i <;> cases τ j <;> cases y j <;> rfl
      right_inv := fun y => by
        funext j; by_cases hj : j = i
        · simp [hj]
        · simp only [↓reduceIte, hj]
          cases s <;> cases y i <;> cases τ j <;> cases y j <;> rfl }
  rw [← Fintype.expect_equiv e
    (fun y => Real.exp (lam * ((-signVal s * signVal (e y i)) *
      ∑ j ∈ Finset.univ.erase i, signVal (e y j) * signVal (τ j))))
    (fun y => Real.exp (lam * ((-signVal s * signVal (y i)) *
      ∑ j ∈ Finset.univ.erase i, signVal (y j) * signVal (τ j))))
    (fun _ => rfl)]
  let u : Fin N → ℝ := fun j => if j = i then 0 else 1
  have hrew (y : Fin N → Bool) :
      (-signVal s * signVal (e y i)) *
        (∑ j ∈ Finset.univ.erase i, signVal (e y j) * signVal (τ j)) =
      ∑ j : Fin N, u j * signVal (y j) := by
    rw [Finset.mul_sum, ← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
    simp only [u, ↓reduceIte, zero_mul, zero_add]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hji : j ≠ i := Finset.ne_of_mem_erase hj
    simp only [e, Equiv.coe_fn_mk, ↓reduceIte, hji, signVal_xor, signVal_not, one_mul]
    have hs := signVal_sq s
    have hy := signVal_sq (y i)
    have ht := signVal_sq (τ j)
    calc (-signVal s * signVal (y i)) *
          (-signVal s * (signVal (y i) * signVal (τ j)) * signVal (y j) * signVal (τ j))
        = signVal s ^ 2 * signVal (y i) ^ 2 * signVal (τ j) ^ 2 * signVal (y j) := by ring
      _ = signVal (y j) := by rw [hs, hy, ht]; ring
  simp_rw [hrew]
  refine (expect_exp_mul_sum_mul_signVal_le u lam).trans_eq ?_
  congr 2
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
  have hsum : ∑ j ∈ Finset.univ.erase i, u j ^ 2 = ((N - 1 : ℕ) : ℝ) := by
    have h1 : ∀ j ∈ Finset.univ.erase i, u j ^ 2 = (1 : ℝ) := fun j hj => by
      simp [u, Finset.ne_of_mem_erase hj]
    rw [Finset.sum_congr rfl h1, Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ i),
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  rw [hsum]
  simp [u]

/-- **Non-asymptotic crosstalk sub-Gaussian tail bound:** for `m ≥ 1` i.i.d. uniform binary
interfering patterns, `N ≥ 2`, and `t ≥ 0`,
`ℙ(crosstalk s τ i η ≥ t) ≤ exp (-t² / (2 m (N - 1)))`. -/
theorem expect_crosstalk_ge_le {m N : ℕ} (hm : 0 < m) (hN : 2 ≤ N)
    (s : Bool) (τ : Fin N → Bool) (i : Fin N) {t : ℝ} (ht : 0 ≤ t) :
    (𝔼 η : Fin m → Fin N → Bool, if t ≤ crosstalk s τ i η then (1 : ℝ) else 0) ≤
      Real.exp (-(t ^ 2) / (2 * ((m : ℝ) * ((N - 1 : ℕ) : ℝ)))) := by
  have hv : 0 < (m : ℝ) * ((N - 1 : ℕ) : ℝ) :=
    mul_pos (Nat.cast_pos.mpr hm) (Nat.cast_pos.mpr (by omega))
  refine expect_subgaussian_tail _ hv (fun lam _ => ?_) ht
  have hfac (η : Fin m → Fin N → Bool) :
      Real.exp (lam * crosstalk s τ i η) =
        ∏ ν : Fin m, Real.exp (lam * ((-signVal s * signVal (η ν i)) *
          ∑ j ∈ Finset.univ.erase i, signVal (η ν j) * signVal (τ j))) := by
    rw [crosstalk_def, Finset.mul_sum, Real.exp_sum]
  simp_rw [hfac]
  rw [expect_prod_rows (fun _ y =>
    Real.exp (lam * ((-signVal s * signVal (y i)) *
      ∑ j ∈ Finset.univ.erase i, signVal (y j) * signVal (τ j))))]
  calc ∏ _ν : Fin m, 𝔼 y : Fin N → Bool,
          Real.exp (lam * ((-signVal s * signVal (y i)) *
            ∑ j ∈ Finset.univ.erase i, signVal (y j) * signVal (τ j)))
      ≤ ∏ _ν : Fin m, Real.exp (lam ^ 2 * ((N - 1 : ℕ) : ℝ) / 2) :=
        Finset.prod_le_prod₀ (fun _ _ => Finset.expect_nonneg fun _ _ => (Real.exp_pos _).le)
          (fun _ _ => crosstalk_row_mgf_le s τ i lam)
    _ = Real.exp (lam ^ 2 * ((m : ℝ) * ((N - 1 : ℕ) : ℝ)) / 2) := by
        rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin, ← Real.exp_natCast_mul]
        congr 1; ring

/-- Signal-plus-crosstalk decomposition for the zero-diagonal Hebbian local field. -/
theorem signVal_mul_localField_hebbianZeroDiag_insertNth {m N : ℕ} (μ : Fin (m + 1))
    (x τ : Fin N → Bool) (η : Fin m → Fin N → Bool) (i : Fin N) :
    signVal (x i) * localField (hebbianZeroDiag (μ.insertNth x η)) τ i =
      (spinOverlap x τ - signVal (x i) * signVal (τ i)) - crosstalk (x i) τ i η := by
  rw [localField_def, spinOverlap_def, crosstalk_def,
    ← Finset.add_sum_erase _ _ (Finset.mem_univ i), hebbianZeroDiag_diag, zero_mul, zero_add]
  let ξ : Fin (m + 1) → Fin N → Bool := μ.insertNth x η
  have h1 : (∑ j ∈ Finset.univ.erase i, hebbianZeroDiag ξ i j * signVal (τ j)) =
      ∑ ν : Fin (m + 1), signVal (ξ ν i) *
        ∑ j ∈ Finset.univ.erase i, signVal (ξ ν j) * signVal (τ j) := by
    calc _ = ∑ j ∈ Finset.univ.erase i, ∑ ν : Fin (m + 1),
              signVal (ξ ν i) * (signVal (ξ ν j) * signVal (τ j)) := by
            refine Finset.sum_congr rfl fun j hj => ?_
            have hij : i ≠ j := (Finset.ne_of_mem_erase hj).symm
            simp only [hebbianZeroDiag_apply, hij, ↓reduceIte, Finset.sum_mul]
            exact Finset.sum_congr rfl fun ν _ => by ring
      _ = _ := by
            rw [Finset.sum_comm]
            exact Finset.sum_congr rfl fun ν _ => (Finset.mul_sum _ _ _).symm
  dsimp only [ξ] at h1
  rw [h1, Fin.sum_univ_succAbove _ μ, Fin.insertNth_apply_same]
  simp_rw [Fin.insertNth_apply_succAbove]
  rw [mul_add, ← mul_assoc, ← sq, signVal_sq, one_mul, Finset.mul_sum]
  have hov : (∑ j : Fin N, signVal (x j) * signVal (τ j)) - signVal (x i) * signVal (τ i) =
      ∑ j ∈ Finset.univ.erase i, signVal (x j) * signVal (τ j) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]; ring
  rw [hov, sub_eq_add_neg, ← Finset.sum_neg_distrib]
  congr 1
  exact Finset.sum_congr rfl fun ν _ => by ring

/-- Signal-plus-crosstalk decomposition for the with-diagonal Hebbian local field. -/
theorem signVal_mul_localField_hebbianCoupling_insertNth {m N : ℕ} (μ : Fin (m + 1))
    (x τ : Fin N → Bool) (η : Fin m → Fin N → Bool) (i : Fin N) :
    signVal (x i) * localField (hebbianCoupling (μ.insertNth x η)) τ i =
      (spinOverlap x τ + (m : ℝ) * (signVal (x i) * signVal (τ i))) - crosstalk (x i) τ i η := by
  have hrel : localField (hebbianCoupling (μ.insertNth x η)) τ i =
      localField (hebbianZeroDiag (μ.insertNth x η)) τ i +
        ((m + 1 : ℕ) : ℝ) * signVal (τ i) := by
    rw [localField_def, localField_def, ← Finset.add_sum_erase _ _ (Finset.mem_univ i),
      ← Finset.add_sum_erase _ _ (Finset.mem_univ i),
      hebbianCoupling_diag, hebbianZeroDiag_diag, zero_mul, zero_add, Fintype.card_fin]
    have hrest :
        (∑ j ∈ Finset.univ.erase i, hebbianCoupling (μ.insertNth x η) i j * signVal (τ j)) =
        ∑ j ∈ Finset.univ.erase i, hebbianZeroDiag (μ.insertNth x η) i j * signVal (τ j) := by
      refine Finset.sum_congr rfl fun j hj => ?_
      simp [hebbianZeroDiag_apply, hebbianCoupling_apply, (Finset.ne_of_mem_erase hj).symm]
    rw [hrest, add_comm]
  rw [hrel, mul_add, signVal_mul_localField_hebbianZeroDiag_insertNth]
  push_cast; ring

/-! ### Finite-`N` MPRV stability and one-step recovery bounds -/

/-- Finite-`N` single-neuron one-step recovery error bound under zero-diagonal (`withDiag = false`)
or with-diagonal (`withDiag = true`) Hebbian couplings, for any probe map `g` depending only on
`ξ μ` with deterministic signal lower bound `t ≥ 0`. -/
theorem mprv_neuron_error_prob_le {M N : ℕ} (hM : 2 ≤ M) (hN : 2 ≤ N)
    (withDiag : Bool) (μ : Fin M) (i : Fin N)
    (g : (Fin N → Bool) → (Fin N → Bool)) {t : ℝ} (ht : 0 ≤ t)
    (hsig : ∀ x : Fin N → Bool,
      t ≤ if withDiag then
            spinOverlap x (g x) + ((M - 1 : ℕ) : ℝ) * (signVal (x i) * signVal (g x i))
          else
            spinOverlap x (g x) - signVal (x i) * signVal (g x i)) :
    (𝔼 ξ : Fin M → Fin N → Bool,
      if syncStep (if withDiag then hebbianCoupling ξ else hebbianZeroDiag ξ) 0
          (g (ξ μ)) i ≠ ξ μ i then (1 : ℝ) else 0) ≤
      Real.exp (-(t ^ 2) / (2 * (((M - 1 : ℕ) : ℝ) * ((N - 1 : ℕ) : ℝ)))) := by
  obtain ⟨m, rfl⟩ : ∃ m, M = m + 1 := ⟨M - 1, by omega⟩
  have hm : 0 < m := by omega
  refine expect_insertNth_le μ _ fun x => ?_
  refine (expect_indicator_mono ?_).trans (expect_crosstalk_ge_le hm hN (x i) (g x) i ht)
  intro η hη
  simp only [Fin.insertNth_apply_same] at hη
  have hle : signVal (x i) *
      localField (if withDiag then hebbianCoupling (μ.insertNth x η)
        else hebbianZeroDiag (μ.insertNth x η)) (g x) i ≤ 0 := by
    by_contra hpos
    push Not at hpos
    rw [syncStep_apply, updateAt_def] at hη
    exact hη (signRound_eq_of_mul_pos (by simpa [Pi.zero_apply] using hpos))
  have hs := hsig x
  cases withDiag
  · simp only [Bool.false_eq_true, ↓reduceIte] at hle hs
    rw [signVal_mul_localField_hebbianZeroDiag_insertNth] at hle
    linarith
  · simp only [↓reduceIte, Nat.add_sub_cancel] at hle hs
    rw [signVal_mul_localField_hebbianCoupling_insertNth] at hle
    linarith

/-- **Finite-`N` single-pattern exact stability bound ([McEliece1987]):** for `M ≥ 2`, `N ≥ 2`,
any pattern index `μ : Fin M`, and both zero-diagonal and with-diagonal Hebbian couplings,
`ℙ(∃ i, T_i(ξ^μ) ≠ ξ^μ_i) ≤ N * exp (-(N - 1) / (2 (M - 1)))`. -/
theorem mprv_single_stability_prob_le {M N : ℕ} (hM : 2 ≤ M) (hN : 2 ≤ N)
    (withDiag : Bool) (μ : Fin M) :
    (𝔼 ξ : Fin M → Fin N → Bool,
      if ∃ i : Fin N, syncStep (if withDiag then hebbianCoupling ξ else hebbianZeroDiag ξ) 0
          (ξ μ) i ≠ ξ μ i then (1 : ℝ) else 0) ≤
      (N : ℝ) * Real.exp (-((N - 1 : ℕ) : ℝ) / (2 * ((M - 1 : ℕ) : ℝ))) := by
  refine (expect_indicator_exists_le _).trans ?_
  have hN1 : (0 : ℝ) < ((N - 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
  have hM1 : (0 : ℝ) < ((M - 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
  have hterm (i : Fin N) :
      (𝔼 ξ : Fin M → Fin N → Bool,
        if syncStep (if withDiag then hebbianCoupling ξ else hebbianZeroDiag ξ) 0
            (ξ μ) i ≠ ξ μ i then (1 : ℝ) else 0) ≤
        Real.exp (-((N - 1 : ℕ) : ℝ) / (2 * ((M - 1 : ℕ) : ℝ))) := by
    refine (mprv_neuron_error_prob_le hM hN withDiag μ i id hN1.le fun x => ?_).trans_eq ?_
    · simp only [id_eq, spinOverlap_self, signVal_mul_self, mul_one]
      have hcast : ((N - 1 : ℕ) : ℝ) = (N : ℝ) - 1 := by
        rw [Nat.cast_sub (by omega : 1 ≤ N), Nat.cast_one]
      cases withDiag <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> linarith
    · congr 1; field_simp [hN1.ne', hM1.ne']
  calc ∑ i : Fin N, _ ≤ ∑ _i : Fin N,
          Real.exp (-((N - 1 : ℕ) : ℝ) / (2 * ((M - 1 : ℕ) : ℝ))) :=
        Finset.sum_le_sum fun i _ => hterm i
    _ = (N : ℝ) * Real.exp (-((N - 1 : ℕ) : ℝ) / (2 * ((M - 1 : ℕ) : ℝ))) := by simp

/-- **Finite-`N` all-pattern simultaneous stability bound ([McEliece1987]):** for `M ≥ 2`, `N ≥ 2`,
`ℙ(∃ μ i, T_i(ξ^μ) ≠ ξ^μ_i) ≤ M * N * exp (-(N - 1) / (2 (M - 1)))`. -/
theorem mprv_all_stability_prob_le {M N : ℕ} (hM : 2 ≤ M) (hN : 2 ≤ N) (withDiag : Bool) :
    (𝔼 ξ : Fin M → Fin N → Bool,
      if ∃ (μ : Fin M) (i : Fin N),
          syncStep (if withDiag then hebbianCoupling ξ else hebbianZeroDiag ξ) 0
            (ξ μ) i ≠ ξ μ i then (1 : ℝ) else 0) ≤
      (M : ℝ) * (N : ℝ) * Real.exp (-((N - 1 : ℕ) : ℝ) / (2 * ((M - 1 : ℕ) : ℝ))) := by
  refine (expect_indicator_exists_le _).trans ?_
  calc ∑ μ : Fin M, _ ≤ ∑ _μ : Fin M,
          (N : ℝ) * Real.exp (-((N - 1 : ℕ) : ℝ) / (2 * ((M - 1 : ℕ) : ℝ))) :=
        Finset.sum_le_sum fun μ _ => mprv_single_stability_prob_le hM hN withDiag μ
    _ = _ := by simp [mul_assoc]

/-- Finite-`N` single-pattern one-step synchronous recovery bound from Hamming radius `ρ * N`, for
any fixed corruption map `g` depending only on `ξ μ`. Also holds for `M = 1` (probability `0`
once `(1 - 2 ρ) * N > 1`). -/
theorem mprv_single_recovery_prob_le {M N : ℕ} (hN : 2 ≤ N) (withDiag : Bool)
    (μ : Fin M) {ρ : ℝ} (g : (Fin N → Bool) → (Fin N → Bool))
    (hg : ∀ x, (hammingDist x (g x) : ℝ) ≤ ρ * (N : ℝ))
    (hpos : 0 < (1 - 2 * ρ) * (N : ℝ) - (M : ℝ)) :
    (𝔼 ξ : Fin M → Fin N → Bool,
      if ∃ i : Fin N, syncStep (if withDiag then hebbianCoupling ξ else hebbianZeroDiag ξ) 0
          (g (ξ μ)) i ≠ ξ μ i then (1 : ℝ) else 0) ≤
      if M ≤ 1 then 0
      else (N : ℝ) * Real.exp (-(((1 - 2 * ρ) * (N : ℝ) - (M : ℝ)) ^ 2) /
        (2 * (((M - 1 : ℕ) : ℝ) * ((N - 1 : ℕ) : ℝ)))) := by
  have hM1 : 1 ≤ M := Nat.succ_le_of_lt μ.pos
  have hsig (i : Fin N) (x : Fin N → Bool) :
      (1 - 2 * ρ) * (N : ℝ) - (M : ℝ) ≤
        if withDiag then
          spinOverlap x (g x) + ((M - 1 : ℕ) : ℝ) * (signVal (x i) * signVal (g x i))
        else
          spinOverlap x (g x) - signVal (x i) * signVal (g x i) := by
    have hov : (1 - 2 * ρ) * (N : ℝ) ≤ spinOverlap x (g x) := by
      rw [spinOverlap_eq_sub_two_hammingDist]; linarith [hg x]
    have hprod : |signVal (x i) * signVal (g x i)| = 1 := by
      rw [abs_mul, abs_signVal, abs_signVal, mul_one]
    have hlo : -1 ≤ signVal (x i) * signVal (g x i) := (abs_le.mp hprod.le).1
    have hhi : signVal (x i) * signVal (g x i) ≤ 1 := (abs_le.mp hprod.le).2
    have hMc : ((M - 1 : ℕ) : ℝ) = (M : ℝ) - 1 := by rw [Nat.cast_sub hM1, Nat.cast_one]
    have hMge : (1 : ℝ) ≤ (M : ℝ) := by exact_mod_cast hM1
    cases withDiag
    · simp only [Bool.false_eq_true, ↓reduceIte]; linarith
    · simp only [↓reduceIte, hMc]; nlinarith
  by_cases hMle : M ≤ 1
  · simp only [hMle, ↓reduceIte]
    have hMeq : M = 1 := by omega
    subst hMeq
    have hzero (ξ : Fin 1 → Fin N → Bool) :
        (if ∃ i : Fin N, syncStep (if withDiag then hebbianCoupling ξ else hebbianZeroDiag ξ) 0
            (g (ξ μ)) i ≠ ξ μ i then (1 : ℝ) else 0) = 0 := by
      rw [ite_eq_right]; push Not; intro i
      have hμ0 : μ = 0 := Subsingleton.elim μ 0
      subst hμ0
      have hξeq : ξ = (0 : Fin 1).insertNth (ξ 0) Fin.elim0 := by
        funext ν j; fin_cases ν; simp
      rw [syncStep_apply, updateAt_def]
      refine signRound_eq_of_mul_pos ?_
      simp only [Pi.zero_apply, sub_zero]
      have hs := hsig i (ξ 0)
      cases withDiag
      · simp only [Bool.false_eq_true, ↓reduceIte] at hs ⊢
        have hloc := signVal_mul_localField_hebbianZeroDiag_insertNth (0 : Fin 1) (ξ 0) (g (ξ 0))
          Fin.elim0 i
        rw [← hξeq] at hloc
        rw [hloc, crosstalk_def, Finset.univ_eq_empty, Finset.sum_empty, sub_zero]
        linarith
      · simp only [↓reduceIte] at hs ⊢
        have hloc := signVal_mul_localField_hebbianCoupling_insertNth (0 : Fin 1) (ξ 0) (g (ξ 0))
          Fin.elim0 i
        rw [← hξeq] at hloc
        rw [hloc, crosstalk_def, Finset.univ_eq_empty, Finset.sum_empty, sub_zero]
        simp only [Nat.cast_zero, zero_mul, add_zero, Nat.sub_self] at hs ⊢
        linarith
    simp [hzero]
  · simp only [hMle, ↓reduceIte]
    have hM2 : 2 ≤ M := by omega
    refine (expect_indicator_exists_le _).trans ?_
    calc ∑ i : Fin N, _ ≤ ∑ _i : Fin N,
            Real.exp (-(((1 - 2 * ρ) * (N : ℝ) - (M : ℝ)) ^ 2) /
              (2 * (((M - 1 : ℕ) : ℝ) * ((N - 1 : ℕ) : ℝ)))) :=
          Finset.sum_le_sum fun i _ =>
            mprv_neuron_error_prob_le hM2 hN withDiag μ i g hpos.le (hsig i)
      _ = _ := by simp

/-- Finite-`N` all-pattern one-step synchronous recovery bound from Hamming radius `ρ * N`, for
any fixed family of corruption maps `g μ` depending only on `ξ μ`. -/
theorem mprv_all_recovery_prob_le {M N : ℕ} (hN : 2 ≤ N) (withDiag : Bool)
    {ρ : ℝ} (g : Fin M → (Fin N → Bool) → (Fin N → Bool))
    (hg : ∀ μ x, (hammingDist x (g μ x) : ℝ) ≤ ρ * (N : ℝ))
    (hpos : 0 < (1 - 2 * ρ) * (N : ℝ) - (M : ℝ)) :
    (𝔼 ξ : Fin M → Fin N → Bool,
      if ∃ (μ : Fin M) (i : Fin N),
          syncStep (if withDiag then hebbianCoupling ξ else hebbianZeroDiag ξ) 0
            (g μ (ξ μ)) i ≠ ξ μ i then (1 : ℝ) else 0) ≤
      if M ≤ 1 then 0
      else (M : ℝ) * (N : ℝ) * Real.exp (-(((1 - 2 * ρ) * (N : ℝ) - (M : ℝ)) ^ 2) /
        (2 * (((M - 1 : ℕ) : ℝ) * ((N - 1 : ℕ) : ℝ)))) := by
  refine (expect_indicator_exists_le _).trans ?_
  calc ∑ μ : Fin M, _ ≤ ∑ _μ : Fin M,
          (if M ≤ 1 then (0 : ℝ)
           else (N : ℝ) * Real.exp (-(((1 - 2 * ρ) * (N : ℝ) - (M : ℝ)) ^ 2) /
             (2 * (((M - 1 : ℕ) : ℝ) * ((N - 1 : ℕ) : ℝ))))) :=
        Finset.sum_le_sum fun μ _ =>
          mprv_single_recovery_prob_le hN withDiag μ (g μ) (hg μ) hpos
    _ = _ := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        by_cases hMle : M ≤ 1 <;> simp [hMle, mul_assoc]

/-! ### Asymptotic MPRV capacity thresholds (`C < 1/2` and `C < 1/4`) -/

private theorem tendsto_log_natCast_atTop :
    Tendsto (fun N : ℕ => Real.log (N : ℝ)) atTop atTop :=
  Real.tendsto_log_atTop.comp tendsto_natCast_atTop_atTop

private theorem tendsto_exp_neg_mul_log_natCast {γ : ℝ} (hγ : 0 < γ) :
    Tendsto (fun N : ℕ => Real.exp (-γ * Real.log (N : ℝ))) atTop (𝓝 0) :=
  Real.tendsto_exp_atBot.comp
    (tendsto_log_natCast_atTop.const_mul_atTop_of_neg (neg_lt_zero.mpr hγ))

/-- Asymptotic exponent lower bound shared by single-pattern (`C < 1/2`) and all-pattern
(`C < 1/4`) MPRV recovery theorems. -/
theorem mprv_exponent_eventually_ge {C ρ κ : ℝ} (hC : 0 < C) (hρ1 : ρ < 1 / 2)
    (hκ : κ < 1 / (2 * C)) {M : ℕ → ℕ}
    (hM : ∀ᶠ N in atTop, (M N : ℝ) ≤ C * (1 - 2 * ρ) ^ 2 * (N : ℝ) / Real.log (N : ℝ)) :
    ∀ᶠ N in atTop, 2 ≤ N ∧ (M N : ℝ) ≤ (N : ℝ) ∧
      0 < (1 - 2 * ρ) * (N : ℝ) - (M N : ℝ) ∧
      (2 ≤ M N →
        κ * Real.log (N : ℝ) ≤
          ((1 - 2 * ρ) * (N : ℝ) - (M N : ℝ)) ^ 2 /
            (2 * (((M N - 1 : ℕ) : ℝ) * ((N - 1 : ℕ) : ℝ)))) := by
  set s : ℝ := 1 - 2 * ρ
  have hs : 0 < s := by dsimp only [s]; linarith
  have h2Cκ : 2 * C * κ < 1 := by
    rwa [lt_div_iff₀ (by positivity : 0 < 2 * C), mul_comm] at hκ
  set r : ℝ := max 0 (2 * C * κ)
  have hr_lt : r < 1 := max_lt zero_lt_one h2Cκ
  have hr_nn : 0 ≤ r := le_max_left _ _
  set δ : ℝ := (1 - Real.sqrt r) / 2
  have hsr_lt : Real.sqrt r < 1 := by
    rw [← Real.sqrt_one]; exact Real.sqrt_lt_sqrt hr_nn hr_lt
  have hδ_pos : 0 < δ := by dsimp only [δ]; linarith
  have h1δ_sq : 2 * C * κ ≤ (1 - δ) ^ 2 := by
    have hge : Real.sqrt r ≤ 1 - δ := by dsimp only [δ]; linarith
    calc 2 * C * κ ≤ r := le_max_right _ _
      _ = (Real.sqrt r) ^ 2 := (Real.sq_sqrt hr_nn).symm
      _ ≤ (1 - δ) ^ 2 := pow_le_pow_left₀ (Real.sqrt_nonneg r) hge 2
  have hlog_big : ∀ᶠ N : ℕ in atTop,
      max 1 (max (C * s ^ 2) (C * s / δ)) ≤ Real.log (N : ℝ) :=
    tendsto_log_natCast_atTop.eventually (eventually_ge_atTop _)
  filter_upwards [eventually_ge_atTop 2, hM, hlog_big] with N hN2 hMN hlog
  have hlog1 : 1 ≤ Real.log (N : ℝ) := (le_max_left _ _).trans hlog
  have hlog_pos : 0 < Real.log (N : ℝ) := by linarith
  have hlog_cs2 : C * s ^ 2 ≤ Real.log (N : ℝ) :=
    (le_max_left _ _).trans ((le_max_right _ _).trans hlog)
  have hlog_csd : C * s / δ ≤ Real.log (N : ℝ) :=
    (le_max_right _ _).trans ((le_max_right _ _).trans hlog)
  have hNpos : (0 : ℝ) < N := Nat.cast_pos.mpr (by omega)
  have hM_le_N : (M N : ℝ) ≤ (N : ℝ) := by
    refine hMN.trans ?_; rw [div_le_iff₀ hlog_pos]; nlinarith
  have hM_le_δsN : (M N : ℝ) ≤ δ * s * (N : ℝ) := by
    refine hMN.trans ?_; rw [div_le_iff₀ hlog_pos]
    have hcs : C * s ≤ δ * Real.log (N : ℝ) := by
      have := (div_le_iff₀ hδ_pos).mp hlog_csd; linarith
    calc C * s ^ 2 * (N : ℝ) = (C * s) * (s * (N : ℝ)) := by ring
      _ ≤ (δ * Real.log (N : ℝ)) * (s * (N : ℝ)) :=
          mul_le_mul_of_nonneg_right hcs (mul_nonneg hs.le hNpos.le)
      _ = δ * s * (N : ℝ) * Real.log (N : ℝ) := by ring
  have hsig_ge : (1 - δ) * s * (N : ℝ) ≤ s * (N : ℝ) - (M N : ℝ) := by linarith
  have hsig_pos : 0 < s * (N : ℝ) - (M N : ℝ) := by
    have : 0 < (1 - δ) * s * (N : ℝ) := by
      have : 0 < 1 - δ := by dsimp only [δ]; linarith [Real.sqrt_nonneg r]
      positivity
    linarith
  refine ⟨hN2, hM_le_N, hsig_pos, fun hM2 => ?_⟩
  have hM1_pos : (0 : ℝ) < ((M N - 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
  have hN1_pos : (0 : ℝ) < ((N - 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
  have hM1_le : ((M N - 1 : ℕ) : ℝ) ≤ (M N : ℝ) := by exact_mod_cast Nat.sub_le (M N) 1
  have hN1_le : ((N - 1 : ℕ) : ℝ) ≤ (N : ℝ) := by exact_mod_cast Nat.sub_le N 1
  have hden_pos : 0 < 2 * (((M N - 1 : ℕ) : ℝ) * ((N - 1 : ℕ) : ℝ)) := by positivity
  have hden_le : 2 * (((M N - 1 : ℕ) : ℝ) * ((N - 1 : ℕ) : ℝ)) ≤
      2 * (C * s ^ 2 * (N : ℝ) / Real.log (N : ℝ)) * (N : ℝ) := by
    have h1 := hM1_le.trans hMN; nlinarith
  rw [le_div_iff₀ hden_pos]
  have hnum_ge : (1 - δ) ^ 2 * s ^ 2 * (N : ℝ) ^ 2 ≤ (s * (N : ℝ) - (M N : ℝ)) ^ 2 := by
    have h1δ : 0 ≤ 1 - δ := by dsimp only [δ]; linarith [Real.sqrt_nonneg r]
    calc (1 - δ) ^ 2 * s ^ 2 * (N : ℝ) ^ 2
        = ((1 - δ) * s * (N : ℝ)) ^ 2 := by ring
      _ ≤ (s * (N : ℝ) - (M N : ℝ)) ^ 2 := pow_le_pow_left₀ (by positivity) hsig_ge 2
  by_cases hκ0 : 0 ≤ κ
  · calc κ * Real.log (N : ℝ) * (2 * (((M N - 1 : ℕ) : ℝ) * ((N - 1 : ℕ) : ℝ)))
        ≤ κ * Real.log (N : ℝ) * (2 * (C * s ^ 2 * (N : ℝ) / Real.log (N : ℝ)) * (N : ℝ)) :=
          mul_le_mul_of_nonneg_left hden_le (mul_nonneg hκ0 hlog_pos.le)
      _ = (2 * C * κ) * s ^ 2 * (N : ℝ) ^ 2 := by field_simp [hlog_pos.ne']
      _ ≤ (1 - δ) ^ 2 * s ^ 2 * (N : ℝ) ^ 2 :=
          mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_right h1δ_sq (sq_nonneg s)) (sq_nonneg (N : ℝ))
      _ ≤ (s * (N : ℝ) - (M N : ℝ)) ^ 2 := hnum_ge
  · push Not at hκ0
    have : κ * Real.log (N : ℝ) * (2 * (((M N - 1 : ℕ) : ℝ) * ((N - 1 : ℕ) : ℝ))) ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg
        (mul_nonpos_of_nonpos_of_nonneg hκ0.le hlog_pos.le) hden_pos.le
    exact this.trans (sq_nonneg _)

/-- **MPRV (1987) single-pattern one-step error correction (`C < 1/2`, [McEliece1987]):** for
`0 ≤ ρ < 1/2`, `0 < C < 1/2`, `M(N) ≤ C (1 - 2ρ)² N / log N` eventually, any pattern index
`μ : ∀ N, Fin (M N)`, and any corruption map `g N` depending only on `ξ (μ N)` within Hamming
radius `ρ N`, the probability that one synchronous step fails to recover `ξ (μ N)` vanishes as
`N → ∞` (for both zero-diagonal and with-diagonal Hebbian rules). -/
theorem mprv_single_recovery_tendsto_zero {C ρ : ℝ} (hC0 : 0 < C) (hC : C < 1 / 2)
    (_hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1 / 2) (withDiag : Bool) {M : ℕ → ℕ}
    (hM : ∀ᶠ N in atTop, (M N : ℝ) ≤ C * (1 - 2 * ρ) ^ 2 * (N : ℝ) / Real.log (N : ℝ))
    (μ : ∀ N, Fin (M N))
    (g : ∀ N, (Fin N → Bool) → (Fin N → Bool))
    (hg : ∀ N x, (hammingDist x (g N x) : ℝ) ≤ ρ * (N : ℝ)) :
    Tendsto (fun N : ℕ =>
      𝔼 ξ : Fin (M N) → Fin N → Bool,
        if ∃ i : Fin N, syncStep (if withDiag then hebbianCoupling ξ else hebbianZeroDiag ξ) 0
            (g N (ξ (μ N))) i ≠ ξ (μ N) i then (1 : ℝ) else 0) atTop (𝓝 0) := by
  have h1 : 1 < 1 / (2 * C) := by rw [lt_div_iff₀ (by positivity)]; linarith
  set κ : ℝ := (1 + 1 / (2 * C)) / 2
  have hκ1 : 1 < κ := by dsimp only [κ]; linarith
  have hκlt : κ < 1 / (2 * C) := by dsimp only [κ]; linarith
  refine squeeze_zero' (Eventually.of_forall fun _ => expect_indicator_nonneg _) ?_
    (tendsto_exp_neg_mul_log_natCast (sub_pos.mpr hκ1))
  filter_upwards [mprv_exponent_eventually_ge hC0 hρ1 hκlt hM] with N ⟨hN2, _, hsig, hexp⟩
  refine (mprv_single_recovery_prob_le hN2 withDiag (μ N) (g N) (hg N) hsig).trans ?_
  by_cases hMle : M N ≤ 1
  · simp only [hMle, ↓reduceIte]; exact (Real.exp_pos _).le
  · simp only [hMle, ↓reduceIte]
    have hNpos : (0 : ℝ) < N := Nat.cast_pos.mpr (by omega)
    have hle := hexp (by omega)
    calc (N : ℝ) * Real.exp (-(((1 - 2 * ρ) * (N : ℝ) - (M N : ℝ)) ^ 2) /
            (2 * (((M N - 1 : ℕ) : ℝ) * ((N - 1 : ℕ) : ℝ))))
        ≤ (N : ℝ) * Real.exp (-(κ * Real.log (N : ℝ))) := by
          refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) hNpos.le
          rw [neg_div]; linarith
      _ = Real.exp (-(κ - 1) * Real.log (N : ℝ)) := by
          conv_lhs => lhs; rw [← Real.exp_log hNpos]
          rw [← Real.exp_add]; congr 1; ring

/-- **MPRV (1987) single-pattern exact stability (`C < 1/2`, [McEliece1987]):** for `0 < C < 1/2`,
`M(N) ≤ C N / log N` eventually, and any `μ : ∀ N, Fin (M N)`,
`ℙ(∃ i, T_i(ξ^{μ_N}) ≠ ξ^{μ_N}_i) → 0`. -/
theorem mprv_single_stability_tendsto_zero {C : ℝ} (hC0 : 0 < C) (hC : C < 1 / 2)
    (withDiag : Bool) {M : ℕ → ℕ}
    (hM : ∀ᶠ N in atTop, (M N : ℝ) ≤ C * (N : ℝ) / Real.log (N : ℝ))
    (μ : ∀ N, Fin (M N)) :
    Tendsto (fun N : ℕ =>
      𝔼 ξ : Fin (M N) → Fin N → Bool,
        if ∃ i : Fin N, syncStep (if withDiag then hebbianCoupling ξ else hebbianZeroDiag ξ) 0
            (ξ (μ N)) i ≠ ξ (μ N) i then (1 : ℝ) else 0) atTop (𝓝 0) :=
  mprv_single_recovery_tendsto_zero hC0 hC le_rfl (by norm_num) withDiag
    (by simpa using hM) μ (fun _ => id) (fun _ x => by simp)

/-- **MPRV (1987) all-pattern one-step error correction (`C < 1/4`, [McEliece1987]):** for
`0 ≤ ρ < 1/2`, `0 < C < 1/4`, `M(N) ≤ C (1 - 2ρ)² N / log N` eventually, and any corruption maps
`g N μ` depending only on `ξ μ` within Hamming radius `ρ N`, the probability that *any* pattern
fails exact recovery in one synchronous step vanishes as `N → ∞`. -/
theorem mprv_all_recovery_tendsto_zero {C ρ : ℝ} (hC0 : 0 < C) (hC : C < 1 / 4)
    (_hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1 / 2) (withDiag : Bool) {M : ℕ → ℕ}
    (hM : ∀ᶠ N in atTop, (M N : ℝ) ≤ C * (1 - 2 * ρ) ^ 2 * (N : ℝ) / Real.log (N : ℝ))
    (g : ∀ N, Fin (M N) → (Fin N → Bool) → (Fin N → Bool))
    (hg : ∀ N μ x, (hammingDist x (g N μ x) : ℝ) ≤ ρ * (N : ℝ)) :
    Tendsto (fun N : ℕ =>
      𝔼 ξ : Fin (M N) → Fin N → Bool,
        if ∃ (μ : Fin (M N)) (i : Fin N),
            syncStep (if withDiag then hebbianCoupling ξ else hebbianZeroDiag ξ) 0
              (g N μ (ξ μ)) i ≠ ξ μ i then (1 : ℝ) else 0) atTop (𝓝 0) := by
  have h2 : 2 < 1 / (2 * C) := by rw [lt_div_iff₀ (by positivity)]; linarith
  set κ : ℝ := (2 + 1 / (2 * C)) / 2
  have hκ2 : 2 < κ := by dsimp only [κ]; linarith
  have hκlt : κ < 1 / (2 * C) := by dsimp only [κ]; linarith
  refine squeeze_zero' (Eventually.of_forall fun _ => expect_indicator_nonneg _) ?_
    (tendsto_exp_neg_mul_log_natCast (sub_pos.mpr hκ2))
  filter_upwards [mprv_exponent_eventually_ge hC0 hρ1 hκlt hM] with N ⟨hN2, hMN, hsig, hexp⟩
  refine (mprv_all_recovery_prob_le hN2 withDiag (g N) (hg N) hsig).trans ?_
  by_cases hMle : M N ≤ 1
  · simp only [hMle, ↓reduceIte]; exact (Real.exp_pos _).le
  · simp only [hMle, ↓reduceIte]
    have hNpos : (0 : ℝ) < N := Nat.cast_pos.mpr (by omega)
    have hle := hexp (by omega)
    calc (M N : ℝ) * (N : ℝ) * Real.exp (-(((1 - 2 * ρ) * (N : ℝ) - (M N : ℝ)) ^ 2) /
            (2 * (((M N - 1 : ℕ) : ℝ) * ((N - 1 : ℕ) : ℝ))))
        ≤ (N : ℝ) * (N : ℝ) * Real.exp (-(κ * Real.log (N : ℝ))) := by
          refine mul_le_mul (mul_le_mul_of_nonneg_right hMN hNpos.le)
            (Real.exp_le_exp.mpr (by rw [neg_div]; linarith)) (Real.exp_pos _).le (by positivity)
      _ = Real.exp (-(κ - 2) * Real.log (N : ℝ)) := by
          conv_lhs => lhs; rw [← Real.exp_log hNpos, ← Real.exp_add]
          rw [← Real.exp_add]; congr 1; ring

/-- **MPRV (1987) all-pattern simultaneous exact stability (`C < 1/4`, [McEliece1987]):** for
`0 < C < 1/4` and `M(N) ≤ C N / log N` eventually, `ℙ(∃ μ i, T_i(ξ^μ) ≠ ξ^μ_i) → 0`. -/
theorem mprv_all_stability_tendsto_zero {C : ℝ} (hC0 : 0 < C) (hC : C < 1 / 4)
    (withDiag : Bool) {M : ℕ → ℕ}
    (hM : ∀ᶠ N in atTop, (M N : ℝ) ≤ C * (N : ℝ) / Real.log (N : ℝ)) :
    Tendsto (fun N : ℕ =>
      𝔼 ξ : Fin (M N) → Fin N → Bool,
        if ∃ (μ : Fin (M N)) (i : Fin N),
            syncStep (if withDiag then hebbianCoupling ξ else hebbianZeroDiag ξ) 0
              (ξ μ) i ≠ ξ μ i then (1 : ℝ) else 0) atTop (𝓝 0) :=
  mprv_all_recovery_tendsto_zero hC0 hC le_rfl (by norm_num) withDiag
    (by simpa using hM) (fun _ _ => id) (fun _ _ x => by simp)

/-! ### Non-vacuity witness -/

/-- Witness: for `M = 2`, `N = 4`, the finite-`N` single-pattern stability error probability is
bounded above by `4 * exp (-3 / 2) < 1`. -/
private example :
    (𝔼 ξ : Fin 2 → Fin 4 → Bool,
      if ∃ i : Fin 4, syncStep (hebbianZeroDiag ξ) 0 (ξ 0) i ≠ ξ 0 i
        then (1 : ℝ) else 0) ≤
      (4 : ℝ) * Real.exp (-(3 : ℝ) / 2) := by
  simpa using mprv_single_stability_prob_le (M := 2) (N := 4) (by norm_num) (by norm_num) false 0

end Cslib.MachineLearning.Hopfield.Classical
