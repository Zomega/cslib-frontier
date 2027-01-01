/-
Copyright (c) 2026 Abdulrahman Diaa. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Abdulrahman Diaa
-/

module
-- upstream: candidate (Mathlib, `Mathlib/Data/Nat/Factorial/DoubleFactorial.lean`)

public import CslibFrontier.Init
public import Mathlib.Data.Nat.Factorial.DoubleFactorial

/-!
# Double-factorial identities

Elementary identities relating factorials and odd double factorials.

## Main results

* `Cslib.ForMathlib.factorial_two_mul_eq`: `(2 * n)! = 2 ^ n * n ! * (2 * n - 1)‼`.
-/

public section

open scoped Nat

namespace Cslib.ForMathlib

/-- Factorization of `(2 * n)!` into powers of `2`, `n!`, and the odd double factorial
`(2 * n - 1)‼`. -/
theorem factorial_two_mul_eq :
    ∀ n : ℕ, (2 * n)! = 2 ^ n * n ! * (2 * n - 1)‼
  | 0 => rfl
  | k + 1 => by
    rw [show 2 * (k + 1) = (2 * k + 1) + 1 by omega, Nat.factorial_eq_mul_doubleFactorial,
      show 2 * k + 1 + 1 = 2 * (k + 1) by omega, Nat.doubleFactorial_two_mul,
      show 2 * (k + 1) - 1 = 2 * k + 1 by omega]

end Cslib.ForMathlib
