/-
Copyright (c) 2026 Google LLC. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Will Oursler
-/

module
-- upstream: candidate

public import CslibFrontier.Init
public import CslibFrontier.Probability.BitString.Rademacher
public import Mathlib.Algebra.BigOperators.Expect
public import Mathlib.Data.Nat.Factorial.DoubleFactorial
import CslibFrontier.Foundations.Analysis.SpecialFunctions.ExpLogQuadratic
import CslibFrontier.Foundations.Analysis.SpecialFunctions.Hyperbolic
import CslibFrontier.Foundations.Data.Finset.Expect
import CslibFrontier.Probability.BitString.Rademacher.Tail
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# MGF bounds for powers of Rademacher sums

Moment-generating-function bounds for polynomial powers of uniform i.i.d. Rademacher sums
`∑ j : Fin N, signVal (η j)` (averaged via `Fintype.expect` `𝔼`):

* `Cslib.BitString.expect_exp_neg_signVal_mul_pow_le`: symmetrization bound
  `𝔼[exp (-t * η_i * (∑_j η_j)^k)] ≤ 𝔼[cosh (t * (∑_j η_j)^k)]` for all `k : ℕ`, `i : Fin N`,
  and `t ≥ 0` (exact equality for even `k` by global negation; pairing `η` with `η` flipped at `i`
  for odd `k`).
* `Cslib.BitString.expect_cosh_rademacher_pow_le`: truncated `cosh` MGF bound
  `𝔼[cosh (t * (∑_j η_j)^k)] ≤ exp (t^2 * N^k * (2 k - 1)‼ / 2 + (t^2 * B^(2 k) / 2)^2 +
  2 * exp (t * N^k - B^2 / (2 * N)))`, combining sub-Gaussian tails with the even-moment bound
  `expect_sum_signVal_even_pow_le`.
-/

public noncomputable section

namespace Cslib.BitString

open scoped BigOperators Nat

/-- **Symmetrized MGF bound for `η_i * (∑_j η_j)^k`:** for every `k : ℕ`, `i : Fin N`,
and `t ≥ 0`, `𝔼[exp (-t * η_i * (∑_j η_j)^k)] ≤ 𝔼[cosh (t * (∑_j η_j)^k)]`.
Note that `η_i` is *not* independent of `∑_j η_j`: for even `k` this is an equality by global
negation `η ↦ !η`, while for odd `k` it holds by pairing `η` with `Function.update η i (!η i)`
and using monotonicity of `x ↦ x^k` and `Real.exp` together with `t ≥ 0`. -/
theorem expect_exp_neg_signVal_mul_pow_le {N : ℕ} (k : ℕ) (i : Fin N)
    {t : ℝ} (ht : 0 ≤ t) :
    (𝔼 η : Fin N → Bool,
      Real.exp (-t * signVal (η i) * (∑ j : Fin N, signVal (η j)) ^ k)) ≤
    𝔼 η : Fin N → Bool, Real.cosh (t * (∑ j : Fin N, signVal (η j)) ^ k) := by
  rcases Nat.even_or_odd k with hk | hk
  · have hflip :
        (𝔼 η : Fin N → Bool,
          Real.exp (-t * signVal (η i) * (∑ j : Fin N, signVal (η j)) ^ k)) =
        𝔼 η : Fin N → Bool,
          Real.exp (t * signVal (η i) * (∑ j : Fin N, signVal (η j)) ^ k) := by
      rw [← Fintype.expect_comp_not (fun η : Fin N → Bool =>
        Real.exp (-t * signVal (η i) * (∑ j : Fin N, signVal (η j)) ^ k))]
      refine Finset.expect_congr rfl fun η _ => ?_
      have hS : (∑ j : Fin N, signVal (!η j)) = -∑ j : Fin N, signVal (η j) := by
        simp [signVal_not, Finset.sum_neg_distrib]
      rw [hS, signVal_not, hk.neg_pow]
      congr 1
      ring
    have havg :
        (𝔼 η : Fin N → Bool,
          Real.exp (-t * signVal (η i) * (∑ j : Fin N, signVal (η j)) ^ k)) =
        𝔼 η : Fin N → Bool,
          (1 / 2 : ℝ) *
            (Real.exp (-t * signVal (η i) * (∑ j : Fin N, signVal (η j)) ^ k) +
              Real.exp (t * signVal (η i) * (∑ j : Fin N, signVal (η j)) ^ k)) := by
      rw [← Finset.mul_expect, Finset.expect_add_distrib, ← hflip]
      ring
    rw [havg]
    refine le_of_eq (Finset.expect_congr rfl fun η _ => ?_)
    rw [Real.cosh_eq]
    cases η i
    · simp only [signVal_false, mul_one, neg_mul]
      ring
    · simp only [signVal_true, mul_neg, mul_one, neg_neg, neg_mul]
      ring
  · let flipI : Equiv.Perm (Fin N → Bool) :=
      Function.Involutive.toPerm (fun η => Function.update η i (!η i)) fun η => by
        ext j
        by_cases hj : j = i
        · subst hj
          simp
        · simp [hj]
    have hpair_eq (f : (Fin N → Bool) → ℝ) :
        2 * (𝔼 η : Fin N → Bool, f η) = 𝔼 η : Fin N → Bool, (f η + f (flipI η)) := by
      rw [Finset.expect_add_distrib, Fintype.expect_equiv flipI _ f (fun _ => rfl)]
      ring
    have h2 :
        2 * (𝔼 η : Fin N → Bool,
          Real.exp (-t * signVal (η i) * (∑ j : Fin N, signVal (η j)) ^ k)) ≤
        2 * (𝔼 η : Fin N → Bool, Real.cosh (t * (∑ j : Fin N, signVal (η j)) ^ k)) := by
      rw [hpair_eq, hpair_eq]
      refine Finset.expect_le_expect fun η _ => ?_
      set S : ℝ := ∑ j ∈ Finset.univ.erase i, signVal (η j)
      have hS1 : (∑ j : Fin N, signVal (η j)) = S + signVal (η i) := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), add_comm]
      have hflip_i : flipI η i = !η i := by
        change Function.update η i (!η i) i = !η i
        exact Function.update_self i (!η i) η
      have hflip_ne : ∀ {j}, j ≠ i → flipI η j = η j := fun hj => by
        change Function.update η i (!η i) _ = η _
        exact Function.update_of_ne hj (!η i) η
      have hS2 : (∑ j : Fin N, signVal (flipI η j)) = S - signVal (η i) := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), hflip_i, signVal_not]
        have hrest : (∑ j ∈ Finset.univ.erase i, signVal (flipI η j)) = S :=
          Finset.sum_congr rfl fun j hj => by rw [hflip_ne (Finset.ne_of_mem_erase hj)]
        rw [hrest]
        ring
      have hcore : Real.exp (-(t * (S + 1) ^ k)) + Real.exp (t * (S - 1) ^ k) ≤
          Real.cosh (t * (S + 1) ^ k) + Real.cosh (t * (S - 1) ^ k) := by
        have hle : t * (S - 1) ^ k ≤ t * (S + 1) ^ k :=
          mul_le_mul_of_nonneg_left (hk.strictMono_pow.monotone (by linarith)) ht
        have h1 : Real.exp (t * (S - 1) ^ k) ≤ Real.exp (t * (S + 1) ^ k) :=
          Real.exp_le_exp.mpr hle
        have h2 : Real.exp (-(t * (S + 1) ^ k)) ≤ Real.exp (-(t * (S - 1) ^ k)) :=
          Real.exp_le_exp.mpr (neg_le_neg hle)
        rw [Real.cosh_eq, Real.cosh_eq]
        linarith
      rw [hS1, hS2, hflip_i, signVal_not]
      cases η i
      · simp only [signVal_false, mul_one, mul_neg, neg_mul, neg_neg]
        simpa [neg_mul] using hcore
      · simp only [signVal_true, neg_neg, mul_one, mul_neg, neg_mul, sub_neg_eq_add]
        rw [show S + -1 = S - 1 by ring, add_comm (Real.exp _), add_comm (Real.cosh _)]
        simpa [neg_mul] using hcore
    linarith

private theorem abs_sum_signVal_le {N : ℕ} (η : Fin N → Bool) :
    |∑ j : Fin N, signVal (η j)| ≤ (N : ℝ) := by
  calc |∑ j : Fin N, signVal (η j)|
      ≤ ∑ j : Fin N, |signVal (η j)| := Finset.abs_sum_le_sum_abs _ _
    _ = (N : ℝ) := by simp

private theorem cosh_mul_pow_le_exp {N : ℕ} (k : ℕ) {t : ℝ} (ht : 0 ≤ t) (η : Fin N → Bool) :
    Real.cosh (t * (∑ j : Fin N, signVal (η j)) ^ k) ≤ Real.exp (t * (N : ℝ) ^ k) := by
  refine (Cslib.ForMathlib.Real.cosh_le_exp_abs _).trans (Real.exp_le_exp.mpr ?_)
  rw [abs_mul, abs_of_nonneg ht, abs_pow]
  exact mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (abs_nonneg _) (abs_sum_signVal_le η) k) ht

private theorem pow_two_mul_le_of_abs_lt {a b : ℝ} (h : |a| < |b|) (k : ℕ) :
    a ^ (2 * k) ≤ b ^ (2 * k) := by
  rw [pow_mul, pow_mul, ← sq_abs a, ← sq_abs b]
  exact pow_le_pow_left₀ (sq_nonneg _) (pow_le_pow_left₀ (abs_nonneg _) h.le 2) k

private theorem cosh_mul_pow_le_split {N : ℕ} (k : ℕ) {t B : ℝ}
    (ht : 0 ≤ t) (hu : t ^ 2 * B ^ (2 * k) / 2 ≤ 1) (η : Fin N → Bool) :
    Real.cosh (t * (∑ j : Fin N, signVal (η j)) ^ k) ≤
      (1 + (t ^ 2 / 2) * (∑ j : Fin N, signVal (η j)) ^ (2 * k) +
          (t ^ 2 * B ^ (2 * k) / 2) ^ 2) +
        Real.exp (t * (N : ℝ) ^ k) *
          (if |B| ≤ |∑ j : Fin N, signVal (η j)| then (1 : ℝ) else 0) := by
  set umax : ℝ := t ^ 2 * B ^ (2 * k) / 2
  by_cases hge : |B| ≤ |∑ j : Fin N, signVal (η j)|
  · simp only [hge, ↓reduceIte, mul_one]
    have h1 := cosh_mul_pow_le_exp k ht η
    have hpow0 : 0 ≤ (∑ j : Fin N, signVal (η j)) ^ (2 * k) := by
      rw [pow_mul]
      positivity
    have hnn : 0 ≤ 1 + (t ^ 2 / 2) * (∑ j : Fin N, signVal (η j)) ^ (2 * k) + umax ^ 2 := by
      positivity
    linarith
  · simp only [hge, ↓reduceIte, mul_zero, add_zero]
    set u : ℝ := (t * (∑ j : Fin N, signVal (η j)) ^ k) ^ 2 / 2
    have hu0 : 0 ≤ u := by
      dsimp only [u]
      positivity
    have hu_eq : u = (t ^ 2 / 2) * (∑ j : Fin N, signVal (η j)) ^ (2 * k) := by
      dsimp only [u]
      rw [mul_pow, ← pow_mul, mul_comm k 2]
      ring
    have hu_le : u ≤ umax := by
      rw [hu_eq]
      dsimp only [umax]
      linarith [mul_le_mul_of_nonneg_left
        (pow_two_mul_le_of_abs_lt (lt_of_not_ge hge) k) (by positivity : 0 ≤ t ^ 2 / 2)]
    have hexp_u := Cslib.ForMathlib.Real.exp_neg_le_one_sub_add_sq (y := -u)
      (by linarith [hu_le.trans hu])
    simp only [neg_neg, sub_neg_eq_add, neg_sq] at hexp_u
    have hsq : u ^ 2 ≤ umax ^ 2 := pow_le_pow_left₀ hu0 hu_le 2
    linarith [Real.cosh_le_exp_half_sq (t * (∑ j : Fin N, signVal (η j)) ^ k)]

/-- **Truncated `cosh` MGF bound for powers of Rademacher sums:** for any `N, k : ℕ`, `t ≥ 0`,
and truncation parameter `B : ℝ`,
`𝔼[cosh (t * (∑_j η_j)^k)] ≤ exp (t^2 * N^k * (2 k - 1)‼ / 2 + (t^2 * B^(2 k) / 2)^2 +
2 * exp (t * N^k - B^2 / (2 * N)))`. -/
theorem expect_cosh_rademacher_pow_le {N : ℕ} (k : ℕ) {t B : ℝ} (ht : 0 ≤ t) :
    (𝔼 η : Fin N → Bool, Real.cosh (t * (∑ j : Fin N, signVal (η j)) ^ k)) ≤
      Real.exp (t ^ 2 * (N : ℝ) ^ k * ((2 * k - 1)‼ : ℝ) / 2 +
        (t ^ 2 * B ^ (2 * k) / 2) ^ 2 +
        2 * Real.exp (t * (N : ℝ) ^ k - B ^ 2 / (2 * (N : ℝ)))) := by
  classical
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · cases k with
    | zero =>
      simp only [Finset.univ_eq_empty, Finset.sum_empty, pow_zero, mul_one,
        Finset.expect_const Finset.univ_nonempty, Nat.cast_zero, mul_zero, Nat.zero_sub,
        Nat.doubleFactorial, Nat.cast_one]
      refine (Real.cosh_le_exp_half_sq t).trans (Real.exp_le_exp.mpr ?_)
      linarith [sq_nonneg (t ^ 2 / 2), Real.exp_pos (t - B ^ 2 / 0)]
    | succ k =>
      simp only [Finset.univ_eq_empty, Finset.sum_empty, zero_pow (Nat.succ_ne_zero k),
        mul_zero, Real.cosh_zero, Finset.expect_const Finset.univ_nonempty]
      exact Real.one_le_exp (by positivity)
  have hNpos : (0 : ℝ) < N := Nat.cast_pos.mpr hN
  have htail_p :
      (𝔼 η : Fin N → Bool, if |B| ≤ |∑ j : Fin N, signVal (η j)| then (1 : ℝ) else 0) ≤
      2 * Real.exp (-(B ^ 2) / (2 * (N : ℝ))) := by
    have h := dens_abs_sum_mul_signVal_ge_le (fun _ : Fin N => (1 : ℝ)) hNpos (by simp)
      (abs_nonneg B)
    simpa only [one_mul, ← Fintype.expect_boole, sq_abs] using h
  have ht1 : Real.exp (t * (N : ℝ) ^ k) *
      (𝔼 η : Fin N → Bool, if |B| ≤ |∑ j : Fin N, signVal (η j)| then (1 : ℝ) else 0) ≤
      2 * Real.exp (t * (N : ℝ) ^ k - B ^ 2 / (2 * (N : ℝ))) := by
    refine (mul_le_mul_of_nonneg_left htail_p (Real.exp_pos _).le).trans_eq ?_
    rw [mul_left_comm, ← Real.exp_add]
    congr 2
    ring
  by_cases hu : t ^ 2 * B ^ (2 * k) / 2 ≤ 1
  · refine ((Finset.expect_le_expect fun η _ => cosh_mul_pow_le_split k ht hu η).trans ?_).trans
      (Real.add_one_le_exp _)
    rw [Finset.expect_add_distrib, Finset.expect_add_distrib, Finset.expect_add_distrib,
      Finset.expect_const Finset.univ_nonempty, ← Finset.mul_expect,
      Finset.expect_const Finset.univ_nonempty, ← Finset.mul_expect]
    have hm1 := mul_le_mul_of_nonneg_left (expect_sum_signVal_even_pow_le N k)
      (by positivity : 0 ≤ t ^ 2 / 2)
    linarith
  · set umax : ℝ := t ^ 2 * B ^ (2 * k) / 2
    set C : ℝ := 2 * Real.exp (t * (N : ℝ) ^ k - B ^ 2 / (2 * (N : ℝ)))
    have h1 : (𝔼 η : Fin N → Bool, Real.cosh (t * (∑ j : Fin N, signVal (η j)) ^ k)) ≤
        Real.exp (umax ^ 2) + C := by
      refine (Finset.expect_le_expect (g := fun η => Real.exp (umax ^ 2) +
          Real.exp (t * (N : ℝ) ^ k) *
            (if |B| ≤ |∑ j : Fin N, signVal (η j)| then (1 : ℝ) else 0)) fun η _ => ?_).trans ?_
      · by_cases hge : |B| ≤ |∑ j : Fin N, signVal (η j)|
        · simp only [hge, ↓reduceIte, mul_one]
          linarith [cosh_mul_pow_le_exp k ht η, Real.exp_pos (umax ^ 2)]
        · simp only [hge, ↓reduceIte, mul_zero, add_zero]
          refine (Real.cosh_le_exp_half_sq _).trans (Real.exp_le_exp.mpr ?_)
          have hle : (t * (∑ j : Fin N, signVal (η j)) ^ k) ^ 2 / 2 ≤ umax := by
            rw [mul_pow, ← pow_mul, mul_comm k 2]
            dsimp only [umax]
            nlinarith [pow_two_mul_le_of_abs_lt (lt_of_not_ge hge) k, sq_nonneg t]
          nlinarith [lt_of_not_ge hu]
      · rw [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty,
          ← Finset.mul_expect]
        linarith
    have h2 : Real.exp (umax ^ 2) + C ≤ Real.exp (umax ^ 2 + C) := by
      rw [Real.exp_add]
      nlinarith [Real.one_le_exp (sq_nonneg umax), Real.add_one_le_exp C,
        (by positivity : 0 ≤ C)]
    refine h1.trans (h2.trans (Real.exp_le_exp.mpr ?_))
    linarith [(by positivity : 0 ≤ t ^ 2 * (N : ℝ) ^ k * ((2 * k - 1)‼ : ℝ) / 2)]

end Cslib.BitString
