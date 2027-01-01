/-
Copyright (c) 2026 Google LLC. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Will Oursler
-/

module
-- upstream: candidate

public import CslibFrontier.Init
public import CslibFrontier.MachineLearning.Kernel.RandomMatrix.Basic
public import CslibFrontier.Probability.RandomMatrix.StieltjesConcentration
public import Mathlib.Probability.Distributions.Gaussian.Multivariate
import CslibFrontier.Foundations.LinearAlgebra.Matrix.EuclideanOpNorm
import CslibFrontier.Foundations.Probability.Gaussian.LipschitzConcentration
import CslibFrontier.Foundations.Probability.Gaussian.Multivariate
import CslibFrontier.Foundations.Probability.Gaussian.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Nonlinear Kernel Random Matrices: Centering Stability, Unrenormalized RBF, and Gaussian Sharpness

Probabilistic centering-transfer bounds, characteristic-polynomial empirical spectral measures for
(possibly non-symmetric) one- and two-sided centered matrices, deterministic collapse bounds for
unrenormalized Gaussian RBF kernel matrices, and Gaussian Lipschitz concentration constant
sharpness, building on `CslibFrontier.MachineLearning.Kernel.RandomMatrix.Basic` and following
[ElKaroui2010] (background framing only; no specific theorem number or locator claimed):

1. **Probabilistic centering transfer and affine-kernel collapse**: in-probability and almost-sure
   `L²` operator-norm transfer for `centeredMat a b M = H^a M H^b`
   (`l2_opNorm_centeredMat_sub_in_prob`, `l2_opNorm_centeredMat_sub_ae`), plus the algebraic
   annihilation of the rank-one all-ones term in affine-plus-rank-one linearizations under one- or
   two-sided centering (`centeredMat_add_onesMat_add_smul_one`).
2. **Real-root empirical spectral measure (`charpolyEsd`)**: averages Dirac masses over
   `A.charpoly.roots` with algebraic multiplicity, agrees with the eigenvalue Dirac average on real
   symmetric matrices (`charpolyEsd_eq_dirac_sum_eigenvalues`), is invariant across one- and
   two-sided centering (`charpolyEsd_centeredMat_eq`), and bridges directly to
   `Cslib.Probability.RandomMatrix.empiricalStieltjes`
   (`stieltjes_charpolyEsd_eq_empiricalStieltjes`, `stieltjes_charpolyEsd_centeredMat_eq`,
   `norm_stieltjes_charpolyEsd_centeredMat_le`).
3. **Unrenormalized Gaussian RBF kernel matrix**: `unnormRbfKernelMat` (`exp(-‖x_i - x_j‖₂²)`) is
   real symmetric and satisfies the deterministic collapse bound
   `‖unnormRbfKernelMat x - 1‖ ≤ n * exp(-t)` whenever all distinct pairs have squared distance at
   least `t` (`l2_opNorm_unnormRbfKernelMat_sub_one_le`).
4. **Gaussian Lipschitz concentration constant sharpness**: on any finite-dimensional real inner
   product space `E` with a unit vector `u`, the `1`-Lipschitz projection `x ↦ ⟪u, x⟫` has exact
   median `0` under `stdGaussian E` and violates `C * exp(-c * t²)` for every exponent `c > 1 / 2`,
   every prefactor `C`, and every center `m` (`stdGaussian_lipschitz_tail_gt_exp_of_gt_half`),
   matched by the sharp `c = 1 / 2` upper bound `2 * exp(-(1 / 2) * t²)` for every `1`-Lipschitz
   function (`stdGaussian_lipschitz_two_sided_tail_le`).

## Main definitions

* `Cslib.MachineLearning.Kernel.RandomMatrix.charpolyEsd`: real-root empirical spectral measure
  formed from `A.charpoly.roots`.
* `Cslib.MachineLearning.Kernel.RandomMatrix.unnormRbfKernelMat`: unrenormalized Gaussian RBF
  kernel matrix `M_{ij} = exp(-∑_a (x_i a - x_j a)²)`.

## Main results

* `Cslib.MachineLearning.Kernel.RandomMatrix.l2_opNorm_centeredMat_sub_in_prob`,
  `Cslib.MachineLearning.Kernel.RandomMatrix.l2_opNorm_centeredMat_sub_ae`,
  `Cslib.MachineLearning.Kernel.RandomMatrix.centeredMat_add_onesMat_add_smul_one`: probabilistic
  operator-norm contractivity and rank-one annihilation under centering.
* `Cslib.MachineLearning.Kernel.RandomMatrix.charpolyEsd_eq_dirac_sum_eigenvalues`,
  `Cslib.MachineLearning.Kernel.RandomMatrix.isProbabilityMeasure_charpolyEsd`,
  `Cslib.MachineLearning.Kernel.RandomMatrix.charpolyEsd_centeredMat_eq`,
  `Cslib.MachineLearning.Kernel.RandomMatrix.stieltjes_charpolyEsd_centeredMat_eq`,
  `Cslib.MachineLearning.Kernel.RandomMatrix.norm_stieltjes_charpolyEsd_centeredMat_le`:
  spectral-measure invariance and Stieltjes-transform bridge for centered matrices.
* `Cslib.MachineLearning.Kernel.RandomMatrix.l2_opNorm_unnormRbfKernelMat_sub_one_le`:
  deterministic operator-norm collapse bound for `unnormRbfKernelMat`.
* `Cslib.MachineLearning.Kernel.RandomMatrix.stdGaussian_lipschitz_tail_gt_exp_of_gt_half`,
  `Cslib.MachineLearning.Kernel.RandomMatrix.stdGaussian_lipschitz_two_sided_tail_le`: sharpness of
  the `1 / 2` Gaussian Lipschitz concentration exponent.

## References

* [N. El Karoui, *The spectrum of kernel random matrices*][ElKaroui2010]
-/

public noncomputable section

namespace Cslib.MachineLearning.Kernel.RandomMatrix

open Filter MeasureTheory ProbabilityTheory Matrix Finset
open scoped BigOperators ENNReal Matrix.Norms.L2Operator NNReal RealInnerProductSpace Topology

/-! ### Part 1: Probabilistic centering transfer and affine-kernel collapse -/

section CenteringTransfer

/-- In-probability `L²` operator-norm transfer under one- or two-sided centering: if
`‖M_k - K_k‖ → 0` in probability under a finite measure `P`, then
`‖centeredMat a b (M_k) - centeredMat a b (K_k)‖ → 0` in probability for all `a, b : ℕ`. No
measurability of `M_k, K_k` is assumed, so `P.real` denotes outer measure. -/
theorem l2_opNorm_centeredMat_sub_in_prob {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    [IsFiniteMeasure P] {d : ℕ → ℕ} (a b : ℕ)
    {M K : ∀ k, Ω → Matrix (Fin (d k)) (Fin (d k)) ℝ}
    (h : ∀ ε : ℝ, 0 < ε →
      Tendsto (fun k => P.real {ω | ε ≤ ‖M k ω - K k ω‖}) atTop (𝓝 0)) :
    ∀ ε : ℝ, 0 < ε →
      Tendsto (fun k => P.real {ω | ε ≤ ‖centeredMat a b (M k ω) - centeredMat a b (K k ω)‖})
        atTop (𝓝 0) :=
  fun ε hε =>
    squeeze_zero (fun _ => measureReal_nonneg)
      (fun k => measureReal_mono fun ω hω =>
        le_trans hω (l2_opNorm_centeredMat_sub_le a b (M k ω) (K k ω)))
      (h ε hε)

/-- Almost-sure `L²` operator-norm transfer under one- or two-sided centering: if `‖M_k - K_k‖ → 0`
`P`-a.s., then `‖centeredMat a b (M_k) - centeredMat a b (K_k)‖ → 0` `P`-a.s. for all `a, b : ℕ`.
-/
theorem l2_opNorm_centeredMat_sub_ae {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}
    {d : ℕ → ℕ} (a b : ℕ)
    {M K : ∀ k, Ω → Matrix (Fin (d k)) (Fin (d k)) ℝ}
    (h : ∀ᵐ ω ∂P, Tendsto (fun k => ‖M k ω - K k ω‖) atTop (𝓝 0)) :
    ∀ᵐ ω ∂P,
      Tendsto (fun k => ‖centeredMat a b (M k ω) - centeredMat a b (K k ω)‖) atTop (𝓝 0) := by
  filter_upwards [h] with ω hω
  exact squeeze_zero (fun _ => norm_nonneg _)
    (fun k => l2_opNorm_centeredMat_sub_le a b (M k ω) (K k ω)) hω

/-- Centering any affine-plus-rank-one matrix `α • onesMat n + β • G + γ • 1` on either side
(`1 ≤ a ∨ 1 ≤ b`) annihilates the `onesMat n` term and collapses the identity term to
`γ • centeringMat n`. -/
theorem centeredMat_add_onesMat_add_smul_one {n a b : ℕ} (hab : 1 ≤ a ∨ 1 ≤ b)
    (α β γ : ℝ) (G : Matrix (Fin n) (Fin n) ℝ) :
    centeredMat a b (α • onesMat n + β • G + γ • (1 : Matrix (Fin n) (Fin n) ℝ)) =
      β • centeredMat a b G + γ • centeringMat n := by
  have hones : centeringMat n ^ a * onesMat n * centeringMat n ^ b = 0 := by
    rcases hab with ha | hb
    · rw [centeringMat_pow_eq n ha, centeringMat_mul_onesMat, Matrix.zero_mul]
    · rw [centeringMat_pow_eq n hb, Matrix.mul_assoc, onesMat_mul_centeringMat, Matrix.mul_zero]
  have hone : centeringMat n ^ a * (1 : Matrix (Fin n) (Fin n) ℝ) * centeringMat n ^ b =
      centeringMat n := by
    rw [Matrix.mul_one, ← pow_add, centeringMat_pow_eq n (by omega)]
  simp only [centeredMat_def, Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul,
    Matrix.smul_mul, hones, hone, smul_zero, zero_add]

end CenteringTransfer

/-! ### Part 2: Characteristic-polynomial empirical spectral measure and Stieltjes bridge -/

section CharpolyEsd

/-- Real-root empirical spectral measure of a (possibly non-symmetric) `n × n` real matrix `A`,
formed by averaging Dirac masses over `A.charpoly.roots` counted with algebraic multiplicity.
Intended for `0 < n` and real-splitting `A.charpoly` (where it is a probability measure); at
`n = 0` it returns the zero measure, and when `A.charpoly` has non-real roots it is a
sub-probability measure of total mass `A.charpoly.roots.card / n`. -/
def charpolyEsd {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) : Measure ℝ :=
  (n : ℝ≥0∞)⁻¹ • (A.charpoly.roots.map Measure.dirac).sum

theorem charpolyEsd_def {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) :
    charpolyEsd A = (n : ℝ≥0∞)⁻¹ • (A.charpoly.roots.map Measure.dirac).sum := by
  rw [charpolyEsd]

private theorem sum_map_dirac_univ (s : Multiset ℝ) :
    (s.map Measure.dirac).sum Set.univ = (s.card : ℝ≥0∞) := by
  induction s using Multiset.induction_on with
  | zero => simp
  | cons a s ih =>
    rw [Multiset.map_cons, Multiset.sum_cons, FunLike.coe_add, Pi.add_apply, ih]
    simp [add_comm]

/-- For every real symmetric matrix `A`, `charpolyEsd A` equals the uniform average of Dirac masses
at `hA.eigenvalues`. -/
theorem charpolyEsd_eq_dirac_sum_eigenvalues {n : ℕ} {A : Matrix (Fin n) (Fin n) ℝ}
    (hA : A.IsHermitian) :
    charpolyEsd A = (n : ℝ≥0∞)⁻¹ • ∑ i : Fin n, Measure.dirac (hA.eigenvalues i) := by
  rw [charpolyEsd_def]
  congr 1
  rw [hA.roots_charpoly_eq_eigenvalues, Multiset.map_map]
  simp only [Function.comp_def, RCLike.ofReal_real_eq_id, id_eq]
  rfl

/-- `charpolyEsd A` is a probability measure whenever `0 < n` and `A.charpoly` has `n` real roots
counted with algebraic multiplicity. -/
theorem isProbabilityMeasure_charpolyEsd {n : ℕ} (hn : 0 < n)
    {A : Matrix (Fin n) (Fin n) ℝ} (hcard : A.charpoly.roots.card = n) :
    IsProbabilityMeasure (charpolyEsd A) := by
  refine ⟨?_⟩
  rw [charpolyEsd_def, FunLike.coe_smul, Pi.smul_apply, smul_eq_mul, sum_map_dirac_univ, hcard,
    ENNReal.inv_mul_cancel (Nat.cast_ne_zero.mpr hn.ne') (ENNReal.natCast_ne_top n)]

/-- Characteristic-polynomial ESD invariance across one- and two-sided centering: whenever
`1 ≤ a ∨ 1 ≤ b`, `charpolyEsd (centeredMat a b M) = charpolyEsd (centeredMat 1 1 M)` for every
real matrix `M` (without assuming `M` is symmetric). -/
theorem charpolyEsd_centeredMat_eq {n a b : ℕ} (hab : 1 ≤ a ∨ 1 ≤ b)
    (M : Matrix (Fin n) (Fin n) ℝ) :
    charpolyEsd (centeredMat a b M) = charpolyEsd (centeredMat 1 1 M) := by
  simp only [charpolyEsd_def, charpoly_centeredMat_eq hab M]

/-- For `0 < n`, every real symmetric `M`, and all `a, b : ℕ` (including non-symmetric one-sided
centering), `charpolyEsd (centeredMat a b M)` is a probability measure. -/
theorem isProbabilityMeasure_charpolyEsd_centeredMat {n : ℕ} (hn : 0 < n) (a b : ℕ)
    {M : Matrix (Fin n) (Fin n) ℝ} (hM : M.IsHermitian) :
    IsProbabilityMeasure (charpolyEsd (centeredMat a b M)) :=
  isProbabilityMeasure_charpolyEsd hn (splits_charpoly_centeredMat a b hM).2

/-- Bochner integration against `charpolyEsd A` for a real symmetric matrix `A` is the empirical
average over `hA.eigenvalues`. -/
theorem integral_charpolyEsd_eq_avg_eigenvalues {n : ℕ} {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] [CompleteSpace E] {A : Matrix (Fin n) (Fin n) ℝ} (hA : A.IsHermitian)
    (f : ℝ → E) :
    ∫ x, f x ∂(charpolyEsd A) = (n : ℝ)⁻¹ • ∑ i : Fin n, f (hA.eigenvalues i) := by
  rw [charpolyEsd_eq_dirac_sum_eigenvalues hA, integral_smul_measure, ENNReal.toReal_inv,
    ENNReal.toReal_natCast]
  congr 1
  have hsum : ∀ s : Finset (Fin n),
      Integrable f (∑ i ∈ s, Measure.dirac (hA.eigenvalues i)) ∧
      ∫ x, f x ∂(∑ i ∈ s, Measure.dirac (hA.eigenvalues i)) = ∑ i ∈ s, f (hA.eigenvalues i) := by
    intro s
    induction s using Finset.cons_induction with
    | empty => exact ⟨by simp [integrable_zero_measure], by simp⟩
    | cons a s _ ih =>
      rw [Finset.sum_cons, Finset.sum_cons]
      exact ⟨(integrable_dirac eNorm_lt_top).add_measure ih.1, by
        rw [integral_add_measure (integrable_dirac eNorm_lt_top) ih.1, integral_dirac, ih.2]⟩
  exact (hsum Finset.univ).2

/-- The Cauchy-kernel integral against `charpolyEsd A` of a real symmetric matrix agrees with
`Cslib.Probability.RandomMatrix.empiricalStieltjes hA.eigenvalues`. -/
theorem stieltjes_charpolyEsd_eq_empiricalStieltjes {n : ℕ} {A : Matrix (Fin n) (Fin n) ℝ}
    (hA : A.IsHermitian) (z : ℂ) :
    ∫ x, ((x : ℂ) - z)⁻¹ ∂(charpolyEsd A) =
      Cslib.Probability.RandomMatrix.empiricalStieltjes hA.eigenvalues z := by
  rw [integral_charpolyEsd_eq_avg_eigenvalues hA,
    Cslib.Probability.RandomMatrix.empiricalStieltjes, Complex.real_smul,
    Complex.ofReal_inv, Complex.ofReal_natCast]

/-- For any real symmetric `M` and one- or two-sided centering (`1 ≤ a ∨ 1 ≤ b`), the Stieltjes
integral of `charpolyEsd (centeredMat a b M)` coincides with the empirical Stieltjes transform of
the symmetric double-centered matrix `centeredMat 1 1 M`. -/
theorem stieltjes_charpolyEsd_centeredMat_eq {n a b : ℕ} (hab : 1 ≤ a ∨ 1 ≤ b)
    {M : Matrix (Fin n) (Fin n) ℝ} (hM : M.IsHermitian) (z : ℂ) :
    ∫ x, ((x : ℂ) - z)⁻¹ ∂(charpolyEsd (centeredMat a b M)) =
      Cslib.Probability.RandomMatrix.empiricalStieltjes
        (isHermitian_centeredMat 1 hM).eigenvalues z := by
  rw [charpolyEsd_centeredMat_eq hab M,
    stieltjes_charpolyEsd_eq_empiricalStieltjes (isHermitian_centeredMat 1 hM) z]

/-- Upper-half-plane Stieltjes bound `‖∫ (x - z)⁻¹ d charpolyEsd(H^a M H^b)‖ ≤ z.im⁻¹` for any
real symmetric `M` and all `a, b : ℕ`. -/
theorem norm_stieltjes_charpolyEsd_centeredMat_le {n : ℕ} (a b : ℕ)
    {M : Matrix (Fin n) (Fin n) ℝ} (hM : M.IsHermitian) {z : ℂ} (hz : 0 < z.im) :
    ‖∫ x, ((x : ℂ) - z)⁻¹ ∂(charpolyEsd (centeredMat a b M))‖ ≤ z.im⁻¹ := by
  by_cases hab : 1 ≤ a ∨ 1 ≤ b
  · rw [stieltjes_charpolyEsd_centeredMat_eq hab hM z]
    exact Cslib.Probability.RandomMatrix.norm_empiricalStieltjes_le _ hz
  · have ha : a = 0 := by omega
    have hb : b = 0 := by omega
    subst ha hb
    rw [centeredMat_zero_zero, stieltjes_charpolyEsd_eq_empiricalStieltjes hM z]
    exact Cslib.Probability.RandomMatrix.norm_empiricalStieltjes_le _ hz

end CharpolyEsd

/-! ### Part 3: Unrenormalized Gaussian RBF kernel matrix -/

section UnnormRbf

/-- Unrenormalized `n × n` Gaussian RBF kernel matrix `M_{ij} = exp(-‖x_i - x_j‖₂²)`. At `p = 0`,
every squared distance is `0` and `unnormRbfKernelMat x = onesMat n`. -/
def unnormRbfKernelMat {n p : ℕ} (x : Fin n → Fin p → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => Real.exp (-(∑ a : Fin p, (x i a - x j a) ^ 2))

@[simp]
theorem unnormRbfKernelMat_apply {n p : ℕ} (x : Fin n → Fin p → ℝ) (i j : Fin n) :
    unnormRbfKernelMat x i j = Real.exp (-(∑ a : Fin p, (x i a - x j a) ^ 2)) := by
  rw [unnormRbfKernelMat, Matrix.of_apply]

theorem isHermitian_unnormRbfKernelMat {n p : ℕ} (x : Fin n → Fin p → ℝ) :
    (unnormRbfKernelMat x).IsHermitian := by
  ext i j
  simp only [Matrix.conjTranspose_apply, unnormRbfKernelMat_apply, star_trivial]
  congr 2
  exact Finset.sum_congr rfl fun a _ => by ring

/-- Deterministic `L²` operator-norm collapse bound for `unnormRbfKernelMat x - 1`: if every
distinct pair satisfies `t ≤ ∑ a, (x i a - x j a) ^ 2`, then
`‖unnormRbfKernelMat x - 1‖ ≤ n * exp(-t)`. -/
theorem l2_opNorm_unnormRbfKernelMat_sub_one_le {n p : ℕ} {x : Fin n → Fin p → ℝ} {t : ℝ}
    (ht : ∀ i j : Fin n, i ≠ j → t ≤ ∑ a : Fin p, (x i a - x j a) ^ 2) :
    ‖unnormRbfKernelMat x - 1‖ ≤ (n : ℝ) * Real.exp (-t) := by
  rw [← Matrix.l2_opNorm_toEuclideanCLM]
  have h := Matrix.opNorm_toEuclideanCLM_le_of_abs_entry
    (E := unnormRbfKernelMat x - 1) (b := Real.exp (-t)) fun i j => by
      by_cases hij : i = j
      · subst hij
        simp [Real.exp_nonneg]
      · simp only [Matrix.sub_apply, unnormRbfKernelMat_apply, Matrix.one_apply_ne hij,
          sub_zero, abs_of_pos (Real.exp_pos _)]
        exact Real.exp_le_exp.mpr (neg_le_neg (ht i j hij))
  rwa [Fintype.card_fin] at h

end UnnormRbf

/-! ### Part 4: Gaussian Lipschitz concentration constant sharpness -/

section GaussianConcSharpness

private theorem gaussianReal_std_median_zero :
    (gaussianReal 0 1).real (Set.Iic 0) = 1 / 2 ∧
      (gaussianReal 0 1).real (Set.Ici 0) = 1 / 2 := by
  have hsym : (gaussianReal 0 1).real (Set.Iic 0) = (gaussianReal 0 1).real (Set.Ici 0) := by
    simp only [Measure.real]
    congr 1
    conv_lhs => rw [← ProbabilityTheory.gaussianReal_zero_map_neg 1]
    rw [Measure.map_apply measurable_neg measurableSet_Iic]
    congr 1
    ext x
    simp
  have : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal one_ne_zero
  have hIci : (gaussianReal 0 1).real (Set.Ici 0) = (gaussianReal 0 1).real (Set.Ioi 0) := by
    have hu : Set.Ici (0 : ℝ) = {0} ∪ Set.Ioi 0 := by
      ext x
      simp [le_iff_eq_or_lt, eq_comm]
    rw [hu, measureReal_union (by simp) measurableSet_Ioi]
    simp [Measure.real]
  have hsum : (gaussianReal 0 1).real (Set.Iic 0) + (gaussianReal 0 1).real (Set.Ioi 0) = 1 := by
    rw [← measureReal_union (Set.Iic_disjoint_Ioi le_rfl) measurableSet_Ioi,
      Set.Iic_union_Ioi, probReal_univ]
  exact ⟨by linarith, by linarith⟩

private theorem gaussianReal_std_two_sided_tail_ge (m : ℝ) {t : ℝ} (ht : 0 ≤ t) :
    (√(2 * Real.pi))⁻¹ * Real.exp (-(t + |m| + 1) ^ 2 / 2) ≤
      (gaussianReal 0 1).real {z : ℝ | t < |z - m|} := by
  set u : ℝ := t + |m|
  have hu : 0 ≤ u := add_nonneg ht (abs_nonneg m)
  have hsub : Set.Ioo u (u + 1) ⊆ {z : ℝ | t < |z - m|} := fun z hz => by
    simp only [Set.mem_Ioo, Set.mem_ofPred_eq] at hz ⊢
    linarith [le_abs_self m, le_abs_self (z - m)]
  set c₀ : ℝ := (√(2 * Real.pi))⁻¹ * Real.exp (-(u + 1) ^ 2 / 2)
  have hc₀_nn : 0 ≤ c₀ := by positivity
  have hle_enn : ENNReal.ofReal c₀ ≤ gaussianReal 0 1 (Set.Ioo u (u + 1)) := by
    rw [gaussianReal_apply 0 one_ne_zero]
    calc ENNReal.ofReal c₀
        = ∫⁻ _ in Set.Ioo u (u + 1), ENNReal.ofReal c₀ := by
          rw [setLIntegral_const, Real.volume_Ioo, add_sub_cancel_left,
            ENNReal.ofReal_one, mul_one]
      _ ≤ ∫⁻ z in Set.Ioo u (u + 1), gaussianPDF 0 1 z := by
          refine setLIntegral_mono' measurableSet_Ioo fun z hz => ?_
          rw [gaussianPDF]
          refine ENNReal.ofReal_le_ofReal ?_
          simp only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero, c₀]
          refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (by positivity)
          have hz0 : 0 < z := lt_of_le_of_lt hu hz.1
          nlinarith [hz.2]
  rw [← ENNReal.toReal_ofReal hc₀_nn]
  exact ENNReal.toReal_mono (measure_ne_top _ _) (hle_enn.trans (measure_mono hsub))

private theorem exists_exp_neg_mul_sq_lt_gaussianReal_tail {c : ℝ} (hc : 1 / 2 < c) (C m : ℝ) :
    ∃ T : ℝ, 0 < T ∧ ∀ t : ℝ, T ≤ t →
      C * Real.exp (-c * t ^ 2) < (gaussianReal 0 1).real {z : ℝ | t < |z - m|} := by
  set a : ℝ := c - 1 / 2
  have ha : 0 < a := sub_pos.mpr hc
  set b : ℝ := |m| + 1
  set s2p : ℝ := √(2 * Real.pi)
  have hs2p : 0 < s2p := Real.sqrt_pos.mpr (by positivity)
  set M₀ : ℝ := max C 1 * s2p + 1
  refine ⟨max 1 (max (2 * b / a) ((b ^ 2 + 2 * M₀) / a)),
    lt_of_lt_of_le one_pos (le_max_left _ _), fun t ht => ?_⟩
  have ht1 : 1 ≤ t := (le_max_left _ _).trans ht
  have htb : 2 * b ≤ t * a :=
    (div_le_iff₀ ha).mp (((le_max_left _ _).trans (le_max_right _ _)).trans ht)
  have htM : b ^ 2 + 2 * M₀ ≤ t * a :=
    (div_le_iff₀ ha).mp (((le_max_right _ _).trans (le_max_right _ _)).trans ht)
  have hexp_ineq : M₀ - c * t ^ 2 ≤ -(t + b) ^ 2 / 2 := by
    have hca : c = a + 1 / 2 := by ring
    rw [hca]
    nlinarith [sq_nonneg (t - 1)]
  have hC_lt : C < s2p⁻¹ * Real.exp M₀ := by
    rw [inv_mul_eq_div, lt_div_iff₀ hs2p]
    linarith [mul_le_mul_of_nonneg_right (le_max_left C 1) hs2p.le, Real.add_one_le_exp M₀]
  refine (mul_lt_mul_of_pos_right hC_lt (Real.exp_pos _)).trans_le ?_
  rw [mul_assoc, ← Real.exp_add, show M₀ + -c * t ^ 2 = M₀ - c * t ^ 2 by ring]
  refine (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hexp_ineq)
    (inv_nonneg.mpr hs2p.le)).trans ?_
  simpa only [s2p, b, add_assoc] using gaussianReal_std_two_sided_tail_ge m (by linarith)

/-- **Sharpness barrier for Gaussian Lipschitz concentration (`c > 1 / 2` fails):** on any
finite-dimensional real inner product space `E` with a unit vector `u`, the `1`-Lipschitz
projection `F x = ⟪u, x⟫` has exact median `0` under `stdGaussian E`, yet for every exponent
`c > 1 / 2`, every prefactor `C : ℝ`, and every center `m : ℝ`, the two-sided tail strictly exceeds
`C * exp(-c * t²)` for all sufficiently large `t`. In particular, omitting the factor `1 / 2` (as in
`c = 1 / ‖I_p‖ = 1`) yields a false Gaussian Lipschitz concentration bound. -/
theorem stdGaussian_lipschitz_tail_gt_exp_of_gt_half {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]
    {u : E} (hu : ‖u‖ = 1) {c : ℝ} (hc : 1 / 2 < c) :
    let F : E → ℝ := fun x => ⟪u, x⟫
    LipschitzWith 1 F ∧
    ((stdGaussian E).real {x : E | F x ≤ 0} = 1 / 2 ∧
      (stdGaussian E).real {x : E | 0 ≤ F x} = 1 / 2) ∧
    ∀ C m : ℝ, ∃ T : ℝ, 0 < T ∧ ∀ t : ℝ, T ≤ t →
      C * Real.exp (-c * t ^ 2) < (stdGaussian E).real {x : E | t < |F x - m|} := by
  intro F
  have hFm : Measurable F := (innerSL ℝ u).continuous.measurable
  have hFmap : (stdGaussian E).map F = gaussianReal 0 1 :=
    ProbabilityTheory.stdGaussian_map_inner_unit hu
  have hFlip : LipschitzWith 1 F := by
    refine LipschitzWith.of_dist_le_mul fun x y => ?_
    rw [NNReal.coe_one, one_mul, Real.dist_eq, dist_eq_norm, ← inner_sub_right]
    simpa [hu] using abs_real_inner_le_norm u (x - y)
  have hmed : (stdGaussian E).real {x : E | F x ≤ 0} = 1 / 2 ∧
      (stdGaussian E).real {x : E | 0 ≤ F x} = 1 / 2 := by
    obtain ⟨h1, h2⟩ := gaussianReal_std_median_zero
    constructor
    · rw [← h1, ← hFmap, Measure.real, Measure.real, Measure.map_apply hFm measurableSet_Iic]
      rfl
    · rw [← h2, ← hFmap, Measure.real, Measure.real, Measure.map_apply hFm measurableSet_Ici]
      rfl
  refine ⟨hFlip, hmed, fun C m => ?_⟩
  obtain ⟨T, hT, htail⟩ := exists_exp_neg_mul_sq_lt_gaussianReal_tail hc C m
  refine ⟨T, hT, fun t ht => ?_⟩
  have hsm : MeasurableSet {z : ℝ | t < |z - m|} :=
    measurableSet_lt measurable_const
      (continuous_abs.measurable.comp (measurable_id.sub measurable_const))
  have hμ_eq : (stdGaussian E).real {x : E | t < |F x - m|} =
      (gaussianReal 0 1).real {z : ℝ | t < |z - m|} := by
    rw [← hFmap, Measure.real, Measure.real, Measure.map_apply hFm hsm]
    rfl
  rw [hμ_eq]
  exact htail t ht

/-- **Sharp companion at `c = 1 / 2`:** for every `1`-Lipschitz function `F : E → ℝ` on a
finite-dimensional real inner product space `E` and every `0 ≤ t`,
`(stdGaussian E).real {x | t ≤ |F x - ∫ y, F y ∂stdGaussian E|} ≤ 2 * exp(-(1 / 2) * t²)`. -/
theorem stdGaussian_lipschitz_two_sided_tail_le {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]
    {F : E → ℝ} (hF : LipschitzWith 1 F) {t : ℝ} (ht : 0 ≤ t) :
    (stdGaussian E).real {x : E | t ≤ |F x - ∫ y, F y ∂stdGaussian E|} ≤
      2 * Real.exp (-(1 / 2 : ℝ) * t ^ 2) := by
  set μ := stdGaussian E
  set X : E → ℝ := fun x => F x - ∫ y, F y ∂μ
  have hsg : HasSubgaussianMGF X 1 μ := by
    simpa only [one_pow] using
      Cslib.ForMathlib.ProbabilityTheory.hasSubgaussianMGF_stdGaussian hF
  have hpos := hsg.measure_ge_le ht
  have hneg := hsg.neg.measure_ge_le ht
  have hsub : {x : E | t ≤ |X x|} ⊆ {x : E | t ≤ X x} ∪ {x : E | t ≤ -X x} := fun x hx => by
    simp only [Set.mem_ofPred_eq, Set.mem_union] at hx ⊢
    exact le_abs.mp hx
  refine ((measureReal_mono hsub).trans (measureReal_union_le _ _)).trans ?_
  refine (add_le_add hpos hneg).trans_eq ?_
  rw [← two_mul]
  congr 2
  simp only [NNReal.coe_one]
  ring

end GaussianConcSharpness

/-! ### Non-vacuity witness -/

private example :
    let x : Fin 2 → Fin 2 → ℝ := fun i => Pi.single i 1
    let M : Matrix (Fin 2) (Fin 2) ℝ := unnormRbfKernelMat x
    M.IsHermitian ∧
      IsProbabilityMeasure (charpolyEsd (centeredMat 1 0 M)) ∧
      ‖M - 1‖ ≤ (2 : ℝ) * Real.exp (-2) ∧
      (stdGaussian ℝ).real {z : ℝ | 1 ≤ |z - ∫ y, y ∂stdGaussian ℝ|} ≤
        2 * Real.exp (-(1 / 2 : ℝ) * 1 ^ 2) := by
  intro x M
  have hdist : ∀ i j : Fin 2, i ≠ j → (2 : ℝ) ≤ ∑ a : Fin 2, (x i a - x j a) ^ 2 := by
    intro i j hij
    fin_cases i <;> fin_cases j <;> simp_all [x, Fin.sum_univ_two] <;> norm_num
  refine ⟨isHermitian_unnormRbfKernelMat x,
    isProbabilityMeasure_charpolyEsd_centeredMat (by omega) 1 0 (isHermitian_unnormRbfKernelMat x),
    l2_opNorm_unnormRbfKernelMat_sub_one_le hdist,
    stdGaussian_lipschitz_two_sided_tail_le (E := ℝ) LipschitzWith.id zero_le_one⟩

end Cslib.MachineLearning.Kernel.RandomMatrix
