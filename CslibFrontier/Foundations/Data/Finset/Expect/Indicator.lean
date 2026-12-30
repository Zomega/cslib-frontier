/-
Copyright (c) 2026 Google LLC. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Will Oursler
-/

module
-- upstream: candidate

public import CslibFrontier.Init
public import Mathlib.Algebra.BigOperators.Expect
public import Mathlib.Data.Fintype.Pi
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Expect
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Prod

/-!
# Complement and independent-coordinate factorization for finite uniform averages

Provides low-fan-out helpers for uniform averages (`𝔼`) over finite types:

* `Cslib.ForMathlib.Fintype.expect_boole_not`: the uniform indicator average of a negated
  predicate equals `1` minus the indicator average of the predicate.
* `Cslib.ForMathlib.Fintype.expect_boole_le_one`: any uniform indicator average is at most `1`.
* `Cslib.ForMathlib.Fintype.expect_prod_coord_eq_pow`: the uniform average of a product over
  `Fin n` independent coordinates factors as the `n`th power of a single-coordinate average.
-/

public section

namespace Cslib.ForMathlib.Fintype

open _root_.Finset
open scoped BigOperators

/-- Complement rule for uniform indicator averages over a nonempty finite type. -/
theorem expect_boole_not {ι 𝕜 : Type*} [Fintype ι] [Nonempty ι] [Field 𝕜] [CharZero 𝕜]
    (p : ι → Prop) [DecidablePred p] :
    (𝔼 i, if ¬p i then (1 : 𝕜) else 0) = 1 - 𝔼 i, if p i then (1 : 𝕜) else 0 := by
  have h1 : (𝔼 i, ((if ¬p i then (1 : 𝕜) else 0) + if p i then (1 : 𝕜) else 0)) = 1 := by
    have hpt (i : ι) : (if ¬p i then (1 : 𝕜) else 0) + (if p i then (1 : 𝕜) else 0) = 1 := by
      by_cases h : p i <;> simp [h]
    exact (expect_congr rfl fun i _ => hpt i).trans (expect_const univ_nonempty 1)
  rw [expect_add_distrib] at h1
  exact eq_sub_of_add_eq h1

/-- Any uniform indicator average over a nonempty finite type is at most `1`. -/
theorem expect_boole_le_one {ι 𝕜 : Type*} [Fintype ι] [Nonempty ι]
    [Semifield 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]
    (p : ι → Prop) [DecidablePred p] :
    (𝔼 i, if p i then (1 : 𝕜) else 0) ≤ 1 :=
  (expect_le_expect fun _ _ => by split_ifs <;> norm_num).trans_eq (expect_const univ_nonempty 1)

/-- Independent-coordinate factorization for uniform averages over `ι → Fin n → α`. -/
theorem expect_prod_coord_eq_pow {ι α 𝕜 : Type*} [Fintype ι] [DecidableEq ι] [Fintype α]
    [Field 𝕜] [CharZero 𝕜] {n : ℕ} (g : (ι → α) → 𝕜) :
    (𝔼 f : ι → Fin n → α, ∏ j : Fin n, g (fun i => f i j)) = (𝔼 s : ι → α, g s) ^ n := by
  let e : (Fin n → ι → α) ≃ (ι → Fin n → α) :=
    (Equiv.curry _ _ _).symm.trans
      ((Equiv.arrowCongr (Equiv.prodComm _ _) (Equiv.refl _)).trans (Equiv.curry _ _ _))
  rw [← Fintype.expect_equiv e (fun f' => ∏ j : Fin n, g (f' j))
    (fun f => ∏ j : Fin n, g (fun i => f i j)) (fun _ => rfl),
    Fintype.expect_eq_sum_div_card, Fintype.expect_eq_sum_div_card,
    ← Fintype.prod_sum (f := fun (_ : Fin n) (s : ι → α) => g s),
    prod_const, card_univ, Fintype.card_fin, div_pow]
  congr 1
  simp [← pow_mul]

end Cslib.ForMathlib.Fintype
