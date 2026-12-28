/-
Copyright (c) 2026 Google LLC. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Will Oursler
-/

module
-- upstream: local-only (tests)

public import CslibFrontier.Init
import CslibFrontier.MachineLearning.Hopfield.Modern.Basic
import Mathlib.Tactic.NormNum

/-!
# Tests for modern continuous Hopfield networks

Boundary witness exercising `CslibFrontier.MachineLearning.Hopfield.Modern.Basic`:

* Energy-bound sharpness (`energy_gt_two_mul_sq_of_norm_gt`): confirms `energy β X ξ ≤ 2 * ‖X‖ ^ 2`
  fails without the norm bound `‖ξ‖ ≤ ‖X‖` (omitted in the main-text prose of Ramsauer et al.,
  Section 2; implied by Lemma A1's convex-hull hypothesis).
-/

set_option linter.privateModule false

open Cslib.ForMathlib Cslib.MachineLearning.Hopfield.Modern

namespace CslibFrontierTests.MachineLearning.Hopfield

/-! ### Energy-bound sharpness witness -/

/-- Boundary witness: `energy β X ξ ≤ 2 * ‖X‖ ^ 2` fails without the norm bound `‖ξ‖ ≤ ‖X‖`. -/
theorem energy_gt_two_mul_sq_of_norm_gt :
    let X : Fin 1 → ℝ := fun _ => 1
    2 * ‖X‖ ^ 2 < energy 1 X 4 := by
  intro X
  have hX : ‖X‖ = 1 := by
    refine le_antisymm ((pi_norm_le_iff_of_nonneg zero_le_one).mpr fun _ => by simp [X]) ?_
    simp [X]
  rw [energy_def, tempLogSumExp_def, hX]
  simp only [X, Fin.sum_univ_one, Fintype.card_fin, Nat.cast_one, Real.log_one, one_mul, inv_one,
    mul_zero, add_zero, RCLike.inner_apply, conj_trivial, mul_one, Real.log_exp, Real.norm_ofNat]
  norm_num

end CslibFrontierTests.MachineLearning.Hopfield
