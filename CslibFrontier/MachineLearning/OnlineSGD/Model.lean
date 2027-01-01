/-
Copyright (c) 2026 Google LLC. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Will Oursler
-/

module
-- upstream: candidate

public import CslibFrontier.Init
public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.LinearAlgebra.Matrix.PosDef
public import Mathlib.Topology.Instances.Matrix
import CslibFrontier.Foundations.LinearAlgebra.Matrix.Spectral
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Matrix.Order
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# Teacher-Student Two-Layer Networks, One-Pass SGD, and Order Parameters

Independent formulation of the deterministic finite-dimensional model and macroscopic
order-parameter state space for one-pass stochastic gradient descent (SGD) on two-layer neural
networks in the teacher-student setup, crediting [SaadSolla1995] and
[GoldtAdvaniSaxeKrzakalaZdeborova2019] for the model and order-parameter framework (no specific
theorem number or locator claimed):

* **Two-layer teacher-student model and one-pass SGD (`NetWeights`, `SgdParams`, `localField`,
  `netOutput`, `teacherLabel`, `sgdErr`, `sampleLoss`, `sgdStep`, `sgdIter`):** defines the
  student/teacher network outputs, half-squared sample loss, and one-pass SGD step with learning
  rates `ηw` and `ηv / N`, and verifies that `sgdStep` performs exact coordinate gradient descent
  on `sampleLoss` (`hasDerivAt_sampleLoss_v`, `hasDerivAt_sampleLoss_w`).
* **Macroscopic order parameters and PSD cone (`OrderIdx`, `OrderParams`, `opCov`, `IsValidOP`):**
  encodes `m = (R, Q, T, v*, v)` as a finite-index function type `OrderIdx K M → ℝ` (inheriting
  the `ℓ_∞` normed space, completeness, and Borel structure without new instances), defines the
  block covariance matrix `opCov m = [[Q, R], [Rᵀ, T]]`, and proves entrywise Cauchy–Schwarz
  bounds, conical convexity, and topological closedness of the physical PSD cone `IsValidOP`.
* **Microscopic realization and exact one-step updates (`orderParamsOf`,
  `exists_weights_of_isValidOP`, `opR_orderParamsOf_sgdStep`, `opQ_orderParamsOf_sgdStep`,
  `opV_orderParamsOf_sgdStep`):** proves that every microscopic weight pair induces a valid PSD
  order parameter, that conversely every valid `m : OrderParams K M` is realized in dimension `N`
  whenever `K + M ≤ N`, and derives the exact algebraic one-step updates of all five
  order-parameter blocks under `sgdStep`.

## Main definitions

* `Cslib.MachineLearning.OnlineSGD.NetWeights`: weights `(v, w)` of a two-layer network with `K`
  hidden units and input dimension `N`.
* `Cslib.MachineLearning.OnlineSGD.SgdParams`: hyperparameters `(ηw, ηv, σ)` of one-pass SGD.
* `Cslib.MachineLearning.OnlineSGD.localField`, `Cslib.MachineLearning.OnlineSGD.netOutput`,
  `Cslib.MachineLearning.OnlineSGD.teacherLabel`, `Cslib.MachineLearning.OnlineSGD.sampleLoss`:
  pre-activations, network outputs, noisy teacher labels, and half-squared sample loss.
* `Cslib.MachineLearning.OnlineSGD.sgdStep`, `Cslib.MachineLearning.OnlineSGD.sgdIter`:
  single-step and iterated one-pass SGD updates.
* `Cslib.MachineLearning.OnlineSGD.OrderParams`, `Cslib.MachineLearning.OnlineSGD.opCov`,
  `Cslib.MachineLearning.OnlineSGD.IsValidOP`: macroscopic order-parameter state space, block
  covariance matrix, and physical PSD cone.
* `Cslib.MachineLearning.OnlineSGD.orderParamsOf`: microscopic-to-macroscopic order-parameter map.

## Main results

* `Cslib.MachineLearning.OnlineSGD.hasDerivAt_sampleLoss_v`,
  `Cslib.MachineLearning.OnlineSGD.hasDerivAt_sampleLoss_w`: exact sample-loss partial derivatives
  matching `sgdStep`.
* `Cslib.MachineLearning.OnlineSGD.isClosed_isValidOP`,
  `Cslib.MachineLearning.OnlineSGD.IsValidOP.add_smul`,
  `Cslib.MachineLearning.OnlineSGD.IsValidOP.norm_le_of_diag`: closedness, conical convexity, and
  diagonal control of the physical PSD cone.
* `Cslib.MachineLearning.OnlineSGD.isValidOP_orderParamsOf`,
  `Cslib.MachineLearning.OnlineSGD.exists_weights_of_isValidOP`: exact correspondence between
  `IsValidOP` and microscopic realizations for `K + M ≤ N`.
* `Cslib.MachineLearning.OnlineSGD.opR_orderParamsOf_sgdStep`,
  `Cslib.MachineLearning.OnlineSGD.opQ_orderParamsOf_sgdStep`,
  `Cslib.MachineLearning.OnlineSGD.opV_orderParamsOf_sgdStep`: exact algebraic one-step updates of
  the order parameters under `sgdStep`.

## References

* [D. Saad and S. A. Solla, *On-line learning in soft committee machines*][SaadSolla1995],
  Phys. Rev. E 52(4), 4225–4243.
* [S. Goldt, M. S. Advani, A. M. Saxe, F. Krzakala, and L. Zdeborová, *Dynamics of stochastic
  gradient descent for two-layer neural networks in the teacher-student
  setup*][GoldtAdvaniSaxeKrzakalaZdeborova2019], NeurIPS 32, 6979–6989.
-/

public noncomputable section

namespace Cslib.MachineLearning.OnlineSGD

open Matrix
open scoped BigOperators

/-! ## 1. Teacher-Student Two-Layer Networks and One-Pass SGD -/

section TeacherStudentAndSGD

/-- Weights `(v, w)` of a two-layer neural network with `K` hidden units and input dimension `N`.
Total for all `K N : ℕ` (when `K = 0` or `N = 0`, the corresponding coordinate spaces are
singletons). -/
@[ext]
structure NetWeights (K N : ℕ) where
  /-- Second-layer readout weights `v_k`. -/
  v : Fin K → ℝ
  /-- First-layer weight vectors `w_k ∈ ℝ^N`. -/
  w : Fin K → Fin N → ℝ

/-- Hyperparameters `(ηw, ηv, σ)` of one-pass teacher-student SGD: first-layer learning rate `ηw`,
second-layer learning rate `ηv` (applied with scaling `1 / N`), and additive output-noise scale
`σ`. Total on all `ℝ³` (negative `ηw` or `ηv` performs gradient ascent; negative `σ` flips the
sign of the additive noise). -/
structure SgdParams where
  /-- First-layer learning rate `η_w`. -/
  ηw : ℝ
  /-- Second-layer learning rate `η_v` (applied as `η_v / N`). -/
  ηv : ℝ
  /-- Additive output-noise scale `σ`. -/
  σ : ℝ

/-- Local field (pre-activation) `w ⬝ᵥ x / √N` of a hidden unit with weight vector `w` on input
`x`. Intended domain: `N ≥ 1` (at `N = 0`, `Real.sqrt 0 = 0` and `0 / 0 = 0`). -/
def localField {N : ℕ} (w x : Fin N → ℝ) : ℝ :=
  (w ⬝ᵥ x) / Real.sqrt (N : ℝ)

/-- Defining equation of `localField`. -/
theorem localField_def {N : ℕ} (w x : Fin N → ℝ) :
    localField w x = (w ⬝ᵥ x) / Real.sqrt (N : ℝ) := by rfl

/-- Two-layer network output `φ(x, θ) = ∑ k, θ.v k * g (localField (θ.w k) x)`. When `K = 0`,
returns `0`; when `N = 0`, every local field is `0`. -/
def netOutput {K N : ℕ} (g : ℝ → ℝ) (θ : NetWeights K N) (x : Fin N → ℝ) : ℝ :=
  ∑ k : Fin K, θ.v k * g (localField (θ.w k) x)

/-- Defining equation of `netOutput`. -/
theorem netOutput_def {K N : ℕ} (g : ℝ → ℝ) (θ : NetWeights K N) (x : Fin N → ℝ) :
    netOutput g θ x = ∑ k : Fin K, θ.v k * g (localField (θ.w k) x) := by rfl

/-- Noisy teacher label `y = φ(x, θ*) + σ * ζ`. -/
def teacherLabel {M N : ℕ} (g : ℝ → ℝ) (θStar : NetWeights M N) (σ : ℝ)
    (x : Fin N → ℝ) (ζ : ℝ) : ℝ :=
  netOutput g θStar x + σ * ζ

/-- Defining equation of `teacherLabel`. -/
theorem teacherLabel_def {M N : ℕ} (g : ℝ → ℝ) (θStar : NetWeights M N) (σ : ℝ)
    (x : Fin N → ℝ) (ζ : ℝ) :
    teacherLabel g θStar σ x ζ = netOutput g θStar x + σ * ζ := by rfl

/-- Noisy SGD prediction error `Δ = φ(x, θ) - φ(x, θ*) - σ * ζ`. -/
def sgdErr {K M N : ℕ} (g : ℝ → ℝ) (θ : NetWeights K N) (θStar : NetWeights M N) (σ : ℝ)
    (x : Fin N → ℝ) (ζ : ℝ) : ℝ :=
  netOutput g θ x - netOutput g θStar x - σ * ζ

/-- Defining equation of `sgdErr`. -/
theorem sgdErr_def {K M N : ℕ} (g : ℝ → ℝ) (θ : NetWeights K N) (θStar : NetWeights M N) (σ : ℝ)
    (x : Fin N → ℝ) (ζ : ℝ) :
    sgdErr g θ θStar σ x ζ = netOutput g θ x - netOutput g θStar x - σ * ζ := by rfl

/-- Half-squared single-sample loss `(1 / 2) * (φ(x, θ) - y)²`. -/
def sampleLoss {K N : ℕ} (g : ℝ → ℝ) (θ : NetWeights K N) (x : Fin N → ℝ) (y : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (netOutput g θ x - y) ^ 2

/-- Defining equation of `sampleLoss`. -/
theorem sampleLoss_def {K N : ℕ} (g : ℝ → ℝ) (θ : NetWeights K N) (x : Fin N → ℝ) (y : ℝ) :
    sampleLoss g θ x y = (1 / 2 : ℝ) * (netOutput g θ x - y) ^ 2 := by rfl

/-- One-pass SGD update `(v', w')` parameterized by an activation `g` and its derivative (or weak
derivative) `g'`:
`v'_k = v_k - (ηv / N) * g(λ_k) * Δ` and `w'_{k,a} = w_{k,a} - (ηw / √N) * v_k * g'(λ_k) * Δ * x_a`.
When `N = 0`, division by `0` returns `0` in `ℝ`, leaving `θ` unchanged. -/
def sgdStep {K M N : ℕ} (g g' : ℝ → ℝ) (p : SgdParams) (θStar : NetWeights M N)
    (θ : NetWeights K N) (x : Fin N → ℝ) (ζ : ℝ) : NetWeights K N :=
  let Δ := sgdErr g θ θStar p.σ x ζ
  { v := fun k => θ.v k - (p.ηv / (N : ℝ)) * g (localField (θ.w k) x) * Δ
    w := fun k a => θ.w k a -
      (p.ηw / Real.sqrt (N : ℝ)) * θ.v k * g' (localField (θ.w k) x) * Δ * x a }

/-- Second-layer weight update formula for `sgdStep`. -/
theorem sgdStep_v {K M N : ℕ} (g g' : ℝ → ℝ) (p : SgdParams) (θStar : NetWeights M N)
    (θ : NetWeights K N) (x : Fin N → ℝ) (ζ : ℝ) (k : Fin K) :
    (sgdStep g g' p θStar θ x ζ).v k =
      θ.v k - (p.ηv / (N : ℝ)) * g (localField (θ.w k) x) * sgdErr g θ θStar p.σ x ζ := by rfl

/-- First-layer weight update formula for `sgdStep`. -/
theorem sgdStep_w {K M N : ℕ} (g g' : ℝ → ℝ) (p : SgdParams) (θStar : NetWeights M N)
    (θ : NetWeights K N) (x : Fin N → ℝ) (ζ : ℝ) (k : Fin K) (a : Fin N) :
    (sgdStep g g' p θStar θ x ζ).w k a =
      θ.w k a - (p.ηw / Real.sqrt (N : ℝ)) * θ.v k * g' (localField (θ.w k) x) *
        sgdErr g θ θStar p.σ x ζ * x a := by rfl

/-- Iterated one-pass SGD trajectory `θ^μ` starting at `θ₀` and applying sample `(x s, ζ s)` at
step `s = 0, 1, ..., μ - 1`. -/
def sgdIter {K M N : ℕ} (g g' : ℝ → ℝ) (p : SgdParams) (θStar : NetWeights M N)
    (θ₀ : NetWeights K N) (x : ℕ → Fin N → ℝ) (ζ : ℕ → ℝ) : ℕ → NetWeights K N
  | 0 => θ₀
  | μ + 1 => sgdStep g g' p θStar (sgdIter g g' p θStar θ₀ x ζ μ) (x μ) (ζ μ)

/-- Base case `sgdIter ... 0 = θ₀`. -/
@[simp] theorem sgdIter_zero {K M N : ℕ} (g g' : ℝ → ℝ) (p : SgdParams) (θStar : NetWeights M N)
    (θ₀ : NetWeights K N) (x : ℕ → Fin N → ℝ) (ζ : ℕ → ℝ) :
    sgdIter g g' p θStar θ₀ x ζ 0 = θ₀ := by rfl

/-- Step case of `sgdIter`. -/
@[simp] theorem sgdIter_succ {K M N : ℕ} (g g' : ℝ → ℝ) (p : SgdParams) (θStar : NetWeights M N)
    (θ₀ : NetWeights K N) (x : ℕ → Fin N → ℝ) (ζ : ℕ → ℝ) (μ : ℕ) :
    sgdIter g g' p θStar θ₀ x ζ (μ + 1) =
      sgdStep g g' p θStar (sgdIter g g' p θStar θ₀ x ζ μ) (x μ) (ζ μ) := by rfl

/-- When `ηv = 0` (first-layer-only training, as in soft committee machines), `sgdStep` leaves the
second-layer weights `v` unchanged. -/
theorem sgdStep_v_of_etaV_zero {K M N : ℕ} (g g' : ℝ → ℝ) {p : SgdParams} (hp : p.ηv = 0)
    (θStar : NetWeights M N) (θ : NetWeights K N) (x : Fin N → ℝ) (ζ : ℝ) :
    (sgdStep g g' p θStar θ x ζ).v = θ.v := by
  ext k
  simp [sgdStep, hp]

/-- Coordinate derivative of `sampleLoss` with respect to `v_k`, confirming that the `v`-update of
`sgdStep` is exact gradient descent with learning rate `ηv / N`. -/
theorem hasDerivAt_sampleLoss_v {K N : ℕ} (g : ℝ → ℝ) (θ : NetWeights K N)
    (x : Fin N → ℝ) (y : ℝ) (k : Fin K) :
    HasDerivAt (fun t : ℝ => sampleLoss g { v := Function.update θ.v k t, w := θ.w } x y)
      (g (localField (θ.w k) x) * (netOutput g θ x - y)) (θ.v k) := by
  have hsum : HasDerivAt
      (fun t : ℝ => ∑ j : Fin K, Function.update θ.v k t j * g (localField (θ.w j) x))
      (∑ j : Fin K, if j = k then g (localField (θ.w j) x) else 0) (θ.v k) := by
    refine HasDerivAt.fun_sum fun j _ => ?_
    by_cases hj : j = k
    · subst hj
      simpa [Function.update_self] using
        (hasDerivAt_id (θ.v j)).mul_const (g (localField (θ.w j) x))
    · simp only [Function.update_of_ne hj, hj, ↓reduceIte]
      exact hasDerivAt_const (θ.v k) _
  simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte] at hsum
  have hsub : HasDerivAt
      (fun t : ℝ => netOutput g { v := Function.update θ.v k t, w := θ.w } x - y)
      (g (localField (θ.w k) x)) (θ.v k) := hsum.sub_const y
  have hpow := (hsub.pow 2).const_mul (1 / 2 : ℝ)
  refine hpow.congr_deriv ?_
  simp only [Function.update_eq_self, Nat.cast_ofNat, Nat.add_one_sub_one, pow_one]
  ring

/-- Coordinate derivative of `sampleLoss` with respect to `w_{k,a}`, requiring differentiability of
`g` only at the pre-activation `localField (θ.w k) x`, confirming that the `w`-update of `sgdStep`
is exact gradient descent with learning rate `ηw`. -/
theorem hasDerivAt_sampleLoss_w {K N : ℕ} {g g' : ℝ → ℝ} (θ : NetWeights K N)
    (x : Fin N → ℝ) (y : ℝ) (k : Fin K) (a : Fin N)
    (hg : HasDerivAt g (g' (localField (θ.w k) x)) (localField (θ.w k) x)) :
    HasDerivAt
      (fun t : ℝ => sampleLoss g
        { v := θ.v, w := Function.update θ.w k (Function.update (θ.w k) a t) } x y)
      ((1 / Real.sqrt (N : ℝ)) * θ.v k * g' (localField (θ.w k) x) *
        (netOutput g θ x - y) * x a) (θ.w k a) := by
  have hlf : HasDerivAt (fun t : ℝ => localField (Function.update (θ.w k) a t) x)
      (x a / Real.sqrt (N : ℝ)) (θ.w k a) := by
    have hdot : HasDerivAt (fun t : ℝ => ∑ b : Fin N, Function.update (θ.w k) a t b * x b)
        (∑ b : Fin N, if b = a then x b else 0) (θ.w k a) := by
      refine HasDerivAt.fun_sum fun b _ => ?_
      by_cases hb : b = a
      · subst hb
        simpa [Function.update_self] using (hasDerivAt_id (θ.w k b)).mul_const (x b)
      · simp only [Function.update_of_ne hb, hb, ↓reduceIte]
        exact hasDerivAt_const (θ.w k a) _
    simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte] at hdot
    exact hdot.div_const (Real.sqrt (N : ℝ))
  have hsum : HasDerivAt
      (fun t : ℝ => ∑ j : Fin K, θ.v j *
        g (localField (Function.update θ.w k (Function.update (θ.w k) a t) j) x))
      (∑ j : Fin K, if j = k then
        θ.v j * (g' (localField (θ.w j) x) * (x a / Real.sqrt (N : ℝ))) else 0) (θ.w k a) := by
    refine HasDerivAt.fun_sum fun j _ => ?_
    by_cases hj : j = k
    · subst hj
      simp only [Function.update_self, ↓reduceIte]
      have hg' : HasDerivAt g (g' (localField (θ.w j) x))
          (localField (Function.update (θ.w j) a (θ.w j a)) x) := by
        simpa only [Function.update_eq_self] using hg
      exact (hg'.comp (θ.w j a) hlf).const_mul (θ.v j)
    · simp only [Function.update_of_ne hj, hj, ↓reduceIte]
      exact hasDerivAt_const (θ.w k a) _
  simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte] at hsum
  have hsub : HasDerivAt
      (fun t : ℝ =>
        netOutput g { v := θ.v, w := Function.update θ.w k (Function.update (θ.w k) a t) } x - y)
      (θ.v k * (g' (localField (θ.w k) x) * (x a / Real.sqrt (N : ℝ)))) (θ.w k a) :=
    hsum.sub_const y
  have hpow := (hsub.pow 2).const_mul (1 / 2 : ℝ)
  refine hpow.congr_deriv ?_
  simp only [Function.update_eq_self, Nat.cast_ofNat, Nat.add_one_sub_one, pow_one]
  ring

/-- Embedding of a student unit index `i : Fin K` into the joint local-field index `Fin (K + M)`. -/
def studIdx {K : ℕ} (M : ℕ) (i : Fin K) : Fin (K + M) := i.castAdd M

/-- Defining equation of `studIdx`. -/
theorem studIdx_def {K : ℕ} (M : ℕ) (i : Fin K) : studIdx M i = i.castAdd M := by rfl

/-- Embedding of a teacher unit index `n : Fin M` into the joint local-field index `Fin (K + M)`. -/
def teachIdx (K : ℕ) {M : ℕ} (n : Fin M) : Fin (K + M) := n.natAdd K

/-- Defining equation of `teachIdx`. -/
theorem teachIdx_def (K : ℕ) {M : ℕ} (n : Fin M) : teachIdx K n = n.natAdd K := by rfl

/-- Stacked `(K + M) × N` rescaled weight matrix with student rows `w_i / √N` and teacher rows
`w*_n / √N`. -/
def stackedWeightMat {K M N : ℕ} (θ : NetWeights K N) (θStar : NetWeights M N) :
    Matrix (Fin (K + M)) (Fin N) ℝ :=
  Matrix.of fun a j =>
    Fin.addCases (motive := fun _ => ℝ)
      (fun i => θ.w i j / Real.sqrt (N : ℝ))
      (fun n => θStar.w n j / Real.sqrt (N : ℝ))
      a

/-- Student row entry of `stackedWeightMat`. -/
@[simp] theorem stackedWeightMat_stud {K M N : ℕ} (θ : NetWeights K N) (θStar : NetWeights M N)
    (i : Fin K) (j : Fin N) :
    stackedWeightMat θ θStar (studIdx M i) j = θ.w i j / Real.sqrt (N : ℝ) := by
  simp [stackedWeightMat, studIdx]

/-- Teacher row entry of `stackedWeightMat`. -/
@[simp] theorem stackedWeightMat_teach {K M N : ℕ} (θ : NetWeights K N) (θStar : NetWeights M N)
    (n : Fin M) (j : Fin N) :
    stackedWeightMat θ θStar (teachIdx K n) j = θStar.w n j / Real.sqrt (N : ℝ) := by
  simp [stackedWeightMat, teachIdx]

/-- Joint local-field vector `(λ, ρ) ∈ ℝ^{K+M}` for input `x`. -/
def localFieldVec {K M N : ℕ} (θ : NetWeights K N) (θStar : NetWeights M N)
    (x : Fin N → ℝ) : Fin (K + M) → ℝ :=
  Fin.addCases (motive := fun _ => ℝ)
    (fun i => localField (θ.w i) x)
    (fun n => localField (θStar.w n) x)

/-- Student coordinate of `localFieldVec`. -/
@[simp] theorem localFieldVec_stud {K M N : ℕ} (θ : NetWeights K N) (θStar : NetWeights M N)
    (x : Fin N → ℝ) (i : Fin K) :
    localFieldVec θ θStar x (studIdx M i) = localField (θ.w i) x := by
  simp [localFieldVec, studIdx]

/-- Teacher coordinate of `localFieldVec`. -/
@[simp] theorem localFieldVec_teach {K M N : ℕ} (θ : NetWeights K N) (θStar : NetWeights M N)
    (x : Fin N → ℝ) (n : Fin M) :
    localFieldVec θ θStar x (teachIdx K n) = localField (θStar.w n) x := by
  simp [localFieldVec, teachIdx]

/-- `localFieldVec θ θ* x = stackedWeightMat θ θ* *ᵥ x`. -/
theorem localFieldVec_eq_mulVec {K M N : ℕ} (θ : NetWeights K N) (θStar : NetWeights M N)
    (x : Fin N → ℝ) :
    localFieldVec θ θStar x = stackedWeightMat θ θStar *ᵥ x := by
  ext a
  refine Fin.addCases (fun i => ?_) (fun n => ?_) a
  · simp [localFieldVec, stackedWeightMat, Matrix.mulVec, dotProduct, localField,
      Finset.sum_div, div_mul_eq_mul_div]
  · simp [localFieldVec, stackedWeightMat, Matrix.mulVec, dotProduct, localField,
      Finset.sum_div, div_mul_eq_mul_div]

end TeacherStudentAndSGD

/-! ## 2. Order Parameters, Block Covariance, and the Physical PSD Cone -/

section OrderParameters

/-- Finite index type for the five blocks of the macroscopic state `m = (R, Q, T, v*, v)`:
`R : K × M`, `Q : K × K`, `T : M × M`, `v* : M`, `v : K`. -/
abbrev OrderIdx (K M : ℕ) : Type :=
  (Fin K × Fin M) ⊕ (Fin K × Fin K) ⊕ (Fin M × Fin M) ⊕ Fin M ⊕ Fin K

/-- Macroscopic order-parameter vector `m = (R, Q, T, v*, v)`, encoded as `OrderIdx K M → ℝ` so
that `NormedAddCommGroup` (with `ℓ_∞` max-entry norm `‖m‖`), `NormedSpace ℝ`, `CompleteSpace`,
and `TopologicalSpace` are inherited with zero new instances. -/
abbrev OrderParams (K M : ℕ) : Type := OrderIdx K M → ℝ

/-- Assemble an `OrderParams K M` from its five blocks `(R, Q, T, vStar, v)`. -/
def mkOrderParams {K M : ℕ}
    (R : Matrix (Fin K) (Fin M) ℝ) (Q : Matrix (Fin K) (Fin K) ℝ)
    (T : Matrix (Fin M) (Fin M) ℝ) (vStar : Fin M → ℝ) (v : Fin K → ℝ) :
    OrderParams K M :=
  Sum.elim (fun p => R p.1 p.2) <|
    Sum.elim (fun p => Q p.1 p.2) <|
      Sum.elim (fun p => T p.1 p.2) <|
        Sum.elim vStar v

/-- Teacher-student overlap block `R : Matrix (Fin K) (Fin M) ℝ` of `m`. -/
def opR {K M : ℕ} (m : OrderParams K M) : Matrix (Fin K) (Fin M) ℝ :=
  Matrix.of fun i n => m (Sum.inl (i, n))

/-- Student-student overlap block `Q : Matrix (Fin K) (Fin K) ℝ` of `m`. -/
def opQ {K M : ℕ} (m : OrderParams K M) : Matrix (Fin K) (Fin K) ℝ :=
  Matrix.of fun i k => m (Sum.inr (Sum.inl (i, k)))

/-- Teacher-teacher overlap block `T : Matrix (Fin M) (Fin M) ℝ` of `m`. -/
def opT {K M : ℕ} (m : OrderParams K M) : Matrix (Fin M) (Fin M) ℝ :=
  Matrix.of fun n l => m (Sum.inr (Sum.inr (Sum.inl (n, l))))

/-- Teacher second-layer weight block `v* : Fin M → ℝ` of `m`. -/
def opVStar {K M : ℕ} (m : OrderParams K M) : Fin M → ℝ :=
  fun n => m (Sum.inr (Sum.inr (Sum.inr (Sum.inl n))))

/-- Student second-layer weight block `v : Fin K → ℝ` of `m`. -/
def opV {K M : ℕ} (m : OrderParams K M) : Fin K → ℝ :=
  fun i => m (Sum.inr (Sum.inr (Sum.inr (Sum.inr i))))

/-- Projection `opR` of `mkOrderParams`. -/
@[simp] theorem opR_mk {K M : ℕ} (R : Matrix (Fin K) (Fin M) ℝ) (Q : Matrix (Fin K) (Fin K) ℝ)
    (T : Matrix (Fin M) (Fin M) ℝ) (vStar : Fin M → ℝ) (v : Fin K → ℝ) :
    opR (mkOrderParams R Q T vStar v) = R := by rfl

/-- Projection `opQ` of `mkOrderParams`. -/
@[simp] theorem opQ_mk {K M : ℕ} (R : Matrix (Fin K) (Fin M) ℝ) (Q : Matrix (Fin K) (Fin K) ℝ)
    (T : Matrix (Fin M) (Fin M) ℝ) (vStar : Fin M → ℝ) (v : Fin K → ℝ) :
    opQ (mkOrderParams R Q T vStar v) = Q := by rfl

/-- Projection `opT` of `mkOrderParams`. -/
@[simp] theorem opT_mk {K M : ℕ} (R : Matrix (Fin K) (Fin M) ℝ) (Q : Matrix (Fin K) (Fin K) ℝ)
    (T : Matrix (Fin M) (Fin M) ℝ) (vStar : Fin M → ℝ) (v : Fin K → ℝ) :
    opT (mkOrderParams R Q T vStar v) = T := by rfl

/-- Projection `opVStar` of `mkOrderParams`. -/
@[simp] theorem opVStar_mk {K M : ℕ} (R : Matrix (Fin K) (Fin M) ℝ) (Q : Matrix (Fin K) (Fin K) ℝ)
    (T : Matrix (Fin M) (Fin M) ℝ) (vStar : Fin M → ℝ) (v : Fin K → ℝ) :
    opVStar (mkOrderParams R Q T vStar v) = vStar := by rfl

/-- Projection `opV` of `mkOrderParams`. -/
@[simp] theorem opV_mk {K M : ℕ} (R : Matrix (Fin K) (Fin M) ℝ) (Q : Matrix (Fin K) (Fin K) ℝ)
    (T : Matrix (Fin M) (Fin M) ℝ) (vStar : Fin M → ℝ) (v : Fin K → ℝ) :
    opV (mkOrderParams R Q T vStar v) = v := by rfl

/-- Extensionality of `OrderParams` by its five blocks. -/
theorem orderParams_ext {K M : ℕ} {m₁ m₂ : OrderParams K M}
    (hR : opR m₁ = opR m₂) (hQ : opQ m₁ = opQ m₂) (hT : opT m₁ = opT m₂)
    (hvS : opVStar m₁ = opVStar m₂) (hv : opV m₁ = opV m₂) : m₁ = m₂ := by
  ext idx
  rcases idx with ⟨i, n⟩ | ⟨i, k⟩ | ⟨n, l⟩ | n | i
  · exact congrFun (congrFun hR i) n
  · exact congrFun (congrFun hQ i) k
  · exact congrFun (congrFun hT n) l
  · exact congrFun hvS n
  · exact congrFun hv i

/-- Blockwise characterization of `‖m‖ ≤ B` (for `0 ≤ B`) on `OrderParams K M`. -/
theorem norm_orderParams_le_iff {K M : ℕ} {m : OrderParams K M} {B : ℝ} (hB : 0 ≤ B) :
    ‖m‖ ≤ B ↔
      (∀ i n, |opR m i n| ≤ B) ∧ (∀ i k, |opQ m i k| ≤ B) ∧
      (∀ n l, |opT m n l| ≤ B) ∧ (∀ n, |opVStar m n| ≤ B) ∧ (∀ i, |opV m i| ≤ B) := by
  rw [pi_norm_le_iff_of_nonneg hB]
  constructor
  · intro h
    refine ⟨fun i n => ?_, fun i k => ?_, fun n l => ?_, fun n => ?_, fun i => ?_⟩
    · simpa [opR, Real.norm_eq_abs] using h (Sum.inl (i, n))
    · simpa [opQ, Real.norm_eq_abs] using h (Sum.inr (Sum.inl (i, k)))
    · simpa [opT, Real.norm_eq_abs] using h (Sum.inr (Sum.inr (Sum.inl (n, l))))
    · simpa [opVStar, Real.norm_eq_abs] using h (Sum.inr (Sum.inr (Sum.inr (Sum.inl n))))
    · simpa [opV, Real.norm_eq_abs] using h (Sum.inr (Sum.inr (Sum.inr (Sum.inr i))))
  · rintro ⟨hR, hQ, hT, hvS, hv⟩ idx
    rw [Real.norm_eq_abs]
    rcases idx with ⟨i, n⟩ | ⟨i, k⟩ | ⟨n, l⟩ | n | i
    · exact hR i n
    · exact hQ i k
    · exact hT n l
    · exact hvS n
    · exact hv i

/-- Joint `(K + M) × (K + M)` block covariance matrix `C(m) = [[Q, R], [Rᵀ, T]]` of the student
and teacher local fields `(λ, ρ)`. -/
def opCov {K M : ℕ} (m : OrderParams K M) : Matrix (Fin (K + M)) (Fin (K + M)) ℝ :=
  Matrix.of fun a b =>
    Fin.addCases (motive := fun _ => ℝ)
      (fun i => Fin.addCases (motive := fun _ => ℝ) (fun k => opQ m i k) (fun n => opR m i n) b)
      (fun n => Fin.addCases (motive := fun _ => ℝ) (fun k => opR m k n) (fun l => opT m n l) b)
      a

/-- Student-student block of `opCov`. -/
@[simp] theorem opCov_stud_stud {K M : ℕ} (m : OrderParams K M) (i k : Fin K) :
    opCov m (studIdx M i) (studIdx M k) = opQ m i k := by
  simp [opCov, studIdx]

/-- Student-teacher block of `opCov`. -/
@[simp] theorem opCov_stud_teach {K M : ℕ} (m : OrderParams K M) (i : Fin K) (n : Fin M) :
    opCov m (studIdx M i) (teachIdx K n) = opR m i n := by
  simp [opCov, studIdx, teachIdx]

/-- Teacher-student block of `opCov`. -/
@[simp] theorem opCov_teach_stud {K M : ℕ} (m : OrderParams K M) (n : Fin M) (k : Fin K) :
    opCov m (teachIdx K n) (studIdx M k) = opR m k n := by
  simp [opCov, studIdx, teachIdx]

/-- Teacher-teacher block of `opCov`. -/
@[simp] theorem opCov_teach_teach {K M : ℕ} (m : OrderParams K M) (n l : Fin M) :
    opCov m (teachIdx K n) (teachIdx K l) = opT m n l := by
  simp [opCov, teachIdx]

/-- `opCov` is linear: `opCov (a • m₁ + b • m₂) = a • opCov m₁ + b • opCov m₂`. -/
theorem opCov_add_smul {K M : ℕ} (a b : ℝ) (m₁ m₂ : OrderParams K M) :
    opCov (a • m₁ + b • m₂) = a • opCov m₁ + b • opCov m₂ := by
  ext i j
  refine Fin.addCases (fun r => ?_) (fun r => ?_) i <;>
    refine Fin.addCases (fun c => ?_) (fun c => ?_) j <;>
    simp [opCov, opQ, opR, opT]

/-- `opCov 0 = 0`. -/
@[simp] theorem opCov_zero (K M : ℕ) : opCov (0 : OrderParams K M) = 0 := by
  simpa using opCov_add_smul 0 0 (0 : OrderParams K M) 0

/-- `opCov` is continuous in `m`. -/
theorem continuous_opCov (K M : ℕ) : Continuous (opCov (K := K) (M := M)) := by
  refine continuous_pi fun a => continuous_pi fun b => ?_
  refine Fin.addCases (fun i => ?_) (fun n => ?_) a <;>
    refine Fin.addCases (fun k => ?_) (fun l => ?_) b
  · simpa [opCov, opQ] using continuous_apply (Sum.inr (Sum.inl (i, k)) : OrderIdx K M)
  · simpa [opCov, opR] using continuous_apply (Sum.inl (i, l) : OrderIdx K M)
  · simpa [opCov, opR] using continuous_apply (Sum.inl (k, n) : OrderIdx K M)
  · simpa [opCov, opT] using
      continuous_apply (Sum.inr (Sum.inr (Sum.inl (n, l))) : OrderIdx K M)

/-- Predicate asserting that `m : OrderParams K M` lies in the physical PSD cone
`C(m) = [[Q, R], [Rᵀ, T]] ⪰ 0` (which in particular implies symmetry of `Q` and `T`). -/
def IsValidOP {K M : ℕ} (m : OrderParams K M) : Prop :=
  (opCov m).PosSemidef

/-- Defining equivalence of `IsValidOP`. -/
theorem isValidOP_iff {K M : ℕ} (m : OrderParams K M) :
    IsValidOP m ↔ (opCov m).PosSemidef := by rfl

/-- `0` is a valid order parameter. -/
theorem isValidOP_zero (K M : ℕ) : IsValidOP (0 : OrderParams K M) := by
  rw [IsValidOP, opCov_zero]
  exact Matrix.PosSemidef.zero

/-- Symmetry of `opQ m` for valid `m`. -/
theorem IsValidOP.opQ_symm {K M : ℕ} {m : OrderParams K M} (hm : IsValidOP m) (i k : Fin K) :
    opQ m i k = opQ m k i := by
  have h := congrFun (congrFun hm.isHermitian.eq (studIdx M k)) (studIdx M i)
  simpa [Matrix.conjTranspose_apply] using h

/-- Symmetry of `opT m` for valid `m`. -/
theorem IsValidOP.opT_symm {K M : ℕ} {m : OrderParams K M} (hm : IsValidOP m) (n l : Fin M) :
    opT m n l = opT m l n := by
  have h := congrFun (congrFun hm.isHermitian.eq (teachIdx K l)) (teachIdx K n)
  simpa [Matrix.conjTranspose_apply] using h

/-- Nonnegativity of `opQ m i i` for valid `m`. -/
theorem IsValidOP.opQ_diag_nonneg {K M : ℕ} {m : OrderParams K M} (hm : IsValidOP m) (i : Fin K) :
    0 ≤ opQ m i i := by
  simpa using hm.diag_nonneg (i := studIdx M i)

/-- Nonnegativity of `opT m n n` for valid `m`. -/
theorem IsValidOP.opT_diag_nonneg {K M : ℕ} {m : OrderParams K M} (hm : IsValidOP m) (n : Fin M) :
    0 ≤ opT m n n := by
  simpa using hm.diag_nonneg (i := teachIdx K n)

private lemma abs_opCov_le_sqrt_mul {K M : ℕ} {m : OrderParams K M} (hm : IsValidOP m)
    (a b : Fin (K + M)) :
    |opCov m a b| ≤ Real.sqrt (opCov m a a * opCov m b b) := by
  have h := hm.norm_apply_le_sqrt_mul_sqrt a b
  rw [Real.norm_eq_abs, RCLike.re_to_real, RCLike.re_to_real,
    ← Real.sqrt_mul (hm.diag_nonneg (i := a))] at h
  exact h

/-- Cauchy–Schwarz bound on `opQ m i k` for valid `m`. -/
theorem IsValidOP.abs_opQ_le {K M : ℕ} {m : OrderParams K M} (hm : IsValidOP m) (i k : Fin K) :
    |opQ m i k| ≤ Real.sqrt (opQ m i i * opQ m k k) := by
  simpa using abs_opCov_le_sqrt_mul hm (studIdx M i) (studIdx M k)

/-- Cauchy–Schwarz bound on `opR m i n` for valid `m`. -/
theorem IsValidOP.abs_opR_le {K M : ℕ} {m : OrderParams K M} (hm : IsValidOP m)
    (i : Fin K) (n : Fin M) :
    |opR m i n| ≤ Real.sqrt (opQ m i i * opT m n n) := by
  simpa using abs_opCov_le_sqrt_mul hm (studIdx M i) (teachIdx K n)

/-- Cauchy–Schwarz bound on `opT m n l` for valid `m`. -/
theorem IsValidOP.abs_opT_le {K M : ℕ} {m : OrderParams K M} (hm : IsValidOP m) (n l : Fin M) :
    |opT m n l| ≤ Real.sqrt (opT m n n * opT m l l) := by
  simpa using abs_opCov_le_sqrt_mul hm (teachIdx K n) (teachIdx K l)

/-- For a valid `m`, `‖m‖` is controlled purely by the diagonals of `Q, T` and `v*, v`. -/
theorem IsValidOP.norm_le_of_diag {K M : ℕ} {m : OrderParams K M} (hm : IsValidOP m)
    {B : ℝ} (hB : 0 ≤ B)
    (hQ : ∀ i, opQ m i i ≤ B) (hT : ∀ n, opT m n n ≤ B)
    (hvS : ∀ n, |opVStar m n| ≤ B) (hv : ∀ i, |opV m i| ≤ B) :
    ‖m‖ ≤ B := by
  have hsqrt {x y : ℝ} (hy : 0 ≤ y) (hxB : x ≤ B) (hyB : y ≤ B) : Real.sqrt (x * y) ≤ B :=
    (Real.sqrt_le_sqrt (mul_le_mul hxB hyB hy hB)).trans (by rw [Real.sqrt_mul_self hB])
  refine (norm_orderParams_le_iff hB).mpr ⟨fun i n => ?_, fun i k => ?_, fun n l => ?_, hvS, hv⟩
  · exact (hm.abs_opR_le i n).trans (hsqrt (hm.opT_diag_nonneg n) (hQ i) (hT n))
  · exact (hm.abs_opQ_le i k).trans (hsqrt (hm.opQ_diag_nonneg k) (hQ i) (hQ k))
  · exact (hm.abs_opT_le n l).trans (hsqrt (hm.opT_diag_nonneg l) (hT n) (hT l))

/-- The valid PSD cone `{m | IsValidOP m}` is closed under nonnegative linear combinations. -/
theorem IsValidOP.add_smul {K M : ℕ} {m₁ m₂ : OrderParams K M}
    (h₁ : IsValidOP m₁) (h₂ : IsValidOP m₂) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    IsValidOP (a • m₁ + b • m₂) := by
  rw [IsValidOP, opCov_add_smul]
  exact (h₁.smul ha).add (h₂.smul hb)

/-- The valid PSD cone `{m | IsValidOP m}` is closed in `OrderParams K M`. -/
theorem isClosed_isValidOP (K M : ℕ) : IsClosed {m : OrderParams K M | IsValidOP m} :=
  isClosed_setOfPred_posSemidef.preimage (continuous_opCov K M)

end OrderParameters

/-! ## 3. Microscopic Realization and Exact One-Step Updates -/

section MicroscopicAndUpdates

/-- Macroscopic order parameters `m = (R, Q, T, v*, v)` associated to microscopic student weights
`θ` and teacher weights `θ*`:
`Q_{ik} = w_i ⬝ᵥ w_k / N`, `R_{in} = w_i ⬝ᵥ w*_n / N`, `T_{nm} = w*_n ⬝ᵥ w*_m / N`.
At `N = 0`, division by `0` gives `R = 0`, `Q = 0`, `T = 0`, which still satisfies `IsValidOP`. -/
def orderParamsOf {K M N : ℕ} (θ : NetWeights K N) (θStar : NetWeights M N) :
    OrderParams K M :=
  mkOrderParams
    (Matrix.of fun i n => (θ.w i ⬝ᵥ θStar.w n) / (N : ℝ))
    (Matrix.of fun i k => (θ.w i ⬝ᵥ θ.w k) / (N : ℝ))
    (Matrix.of fun n l => (θStar.w n ⬝ᵥ θStar.w l) / (N : ℝ))
    θStar.v
    θ.v

/-- `opR` of `orderParamsOf`. -/
@[simp] theorem opR_orderParamsOf {K M N : ℕ} (θ : NetWeights K N) (θStar : NetWeights M N)
    (i : Fin K) (n : Fin M) :
    opR (orderParamsOf θ θStar) i n = (θ.w i ⬝ᵥ θStar.w n) / (N : ℝ) := by rfl

/-- `opQ` of `orderParamsOf`. -/
@[simp] theorem opQ_orderParamsOf {K M N : ℕ} (θ : NetWeights K N) (θStar : NetWeights M N)
    (i k : Fin K) :
    opQ (orderParamsOf θ θStar) i k = (θ.w i ⬝ᵥ θ.w k) / (N : ℝ) := by rfl

/-- `opT` of `orderParamsOf`. -/
@[simp] theorem opT_orderParamsOf {K M N : ℕ} (θ : NetWeights K N) (θStar : NetWeights M N)
    (n l : Fin M) :
    opT (orderParamsOf θ θStar) n l = (θStar.w n ⬝ᵥ θStar.w l) / (N : ℝ) := by rfl

/-- `opVStar` of `orderParamsOf`. -/
@[simp] theorem opVStar_orderParamsOf {K M N : ℕ} (θ : NetWeights K N) (θStar : NetWeights M N) :
    opVStar (orderParamsOf θ θStar) = θStar.v := by rfl

/-- `opV` of `orderParamsOf`. -/
@[simp] theorem opV_orderParamsOf {K M N : ℕ} (θ : NetWeights K N) (θStar : NetWeights M N) :
    opV (orderParamsOf θ θStar) = θ.v := by rfl

/-- The block covariance of `orderParamsOf θ θ*` equals the Gram matrix of `stackedWeightMat`. -/
theorem opCov_orderParamsOf_eq_mul_transpose {K M N : ℕ}
    (θ : NetWeights K N) (θStar : NetWeights M N) :
    stackedWeightMat θ θStar * (stackedWeightMat θ θStar)ᵀ = opCov (orderParamsOf θ θStar) := by
  have hsq : Real.sqrt (N : ℝ) * Real.sqrt (N : ℝ) = (N : ℝ) :=
    Real.mul_self_sqrt (Nat.cast_nonneg N)
  ext a b
  refine Fin.addCases (fun i => ?_) (fun n => ?_) a <;>
    refine Fin.addCases (fun k => ?_) (fun l => ?_) b <;>
    simp only [Matrix.mul_apply, Matrix.transpose_apply, stackedWeightMat, Matrix.of_apply,
      Fin.addCases_left, Fin.addCases_right, opCov, opQ_orderParamsOf, opR_orderParamsOf,
      opT_orderParamsOf, dotProduct, Finset.sum_div, div_mul_div_comm, hsq]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- `orderParamsOf θ θ*` is always a valid (PSD) order parameter, for all `K, M, N : ℕ`. -/
theorem isValidOP_orderParamsOf {K M N : ℕ} (θ : NetWeights K N) (θStar : NetWeights M N) :
    IsValidOP (orderParamsOf θ θStar) := by
  rw [IsValidOP, ← opCov_orderParamsOf_eq_mul_transpose]
  simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using
    Matrix.posSemidef_conjTranspose_mul_self (stackedWeightMat θ θStar)ᵀ

/-- Exact microscopic realization: whenever `K + M ≤ N`, every valid `m : OrderParams K M` is
realized as `orderParamsOf θ θ*` for some `θ : NetWeights K N` and `θ* : NetWeights M N`.
(When `N = 0`, `K + M ≤ 0` forces `K = M = 0`, where `OrderParams 0 0` is a singleton.) -/
theorem exists_weights_of_isValidOP {K M N : ℕ} (hKM : K + M ≤ N)
    {m : OrderParams K M} (hm : IsValidOP m) :
    ∃ (θ : NetWeights K N) (θStar : NetWeights M N), orderParamsOf θ θStar = m := by
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · have hK : K = 0 := by omega
    have hM : M = 0 := by omega
    subst hK
    subst hM
    refine ⟨⟨Fin.elim0, Fin.elim0⟩, ⟨Fin.elim0, Fin.elim0⟩, ?_⟩
    refine orderParams_ext ?_ ?_ ?_ ?_ ?_
    · exact Matrix.ext fun i => i.elim0
    · exact Matrix.ext fun i => i.elim0
    · exact Matrix.ext fun n => n.elim0
    · exact funext fun n => n.elim0
    · exact funext fun i => i.elim0
  · obtain ⟨u, hu⟩ := hm.exists_gram_vectors (Equiv.refl (Fin (K + M)))
    let pad : Fin (K + M) → Fin N → ℝ := fun a j =>
      if hj : j.val < K + M then Real.sqrt (N : ℝ) * u a ⟨j.val, hj⟩ else 0
    have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
    have hdot : ∀ a b : Fin (K + M), (pad a ⬝ᵥ pad b) / (N : ℝ) = opCov m a b := by
      intro a b
      have hsum : ∑ j : Fin N, pad a j * pad b j =
          ∑ r : Fin (K + M), (N : ℝ) * (u a r * u b r) := by
        rw [← Finset.sum_filter_add_sum_filter_not Finset.univ (fun j : Fin N => j.val < K + M)]
        have hrest : ∑ j ∈ Finset.univ.filter (fun j : Fin N => ¬ j.val < K + M),
            pad a j * pad b j = 0 :=
          Finset.sum_eq_zero fun j hj => by simp [pad, (Finset.mem_filter.mp hj).2]
        rw [hrest, add_zero]
        refine Finset.sum_bij (fun j hj => (⟨j.val, (Finset.mem_filter.mp hj).2⟩ : Fin (K + M)))
          (fun _ _ => Finset.mem_univ _) ?_ ?_ ?_
        · intro j₁ _ j₂ _ h
          exact Fin.ext (Fin.mk.inj h)
        · intro r _
          exact ⟨⟨r.val, lt_of_lt_of_le r.isLt hKM⟩,
            Finset.mem_filter.mpr ⟨Finset.mem_univ _, r.isLt⟩, rfl⟩
        · intro j hj
          have hjl : j.val < K + M := (Finset.mem_filter.mp hj).2
          simp only [pad, hjl, ↓reduceDIte]
          have hsq : Real.sqrt (N : ℝ) * Real.sqrt (N : ℝ) = (N : ℝ) :=
            Real.mul_self_sqrt hNpos.le
          calc Real.sqrt (N : ℝ) * u a ⟨j.val, hjl⟩ * (Real.sqrt (N : ℝ) * u b ⟨j.val, hjl⟩)
              = (Real.sqrt (N : ℝ) * Real.sqrt (N : ℝ)) *
                  (u a ⟨j.val, hjl⟩ * u b ⟨j.val, hjl⟩) := by ring
            _ = (N : ℝ) * (u a ⟨j.val, hjl⟩ * u b ⟨j.val, hjl⟩) := by rw [hsq]
      change (∑ j : Fin N, pad a j * pad b j) / (N : ℝ) = opCov m a b
      rw [hsum, ← Finset.mul_sum, mul_div_cancel_left₀ _ hNpos.ne']
      have hab := hu a b
      rw [EuclideanSpace.inner_eq_star_dotProduct] at hab
      simpa [dotProduct, star_trivial, mul_comm] using hab
    refine ⟨⟨opV m, fun i => pad (studIdx M i)⟩, ⟨opVStar m, fun n => pad (teachIdx K n)⟩, ?_⟩
    refine orderParams_ext ?_ ?_ ?_ rfl rfl
    · ext i n
      simpa using hdot (studIdx M i) (teachIdx K n)
    · ext i k
      simpa using hdot (studIdx M i) (studIdx M k)
    · ext n l
      simpa using hdot (teachIdx K n) (teachIdx K l)

/-- Exact algebraic one-step update of the teacher-student overlap `R` under `sgdStep`. -/
theorem opR_orderParamsOf_sgdStep {K M N : ℕ} (g g' : ℝ → ℝ) (p : SgdParams)
    (θStar : NetWeights M N) (θ : NetWeights K N) (x : Fin N → ℝ) (ζ : ℝ)
    (i : Fin K) (n : Fin M) :
    opR (orderParamsOf (sgdStep g g' p θStar θ x ζ) θStar) i n =
      opR (orderParamsOf θ θStar) i n -
        (1 / (N : ℝ)) * (p.ηw * θ.v i * sgdErr g θ θStar p.σ x ζ *
          g' (localField (θ.w i) x) * localField (θStar.w n) x) := by
  simp only [opR_orderParamsOf, sgdStep, localField, dotProduct]
  set c : ℝ := p.ηw / Real.sqrt (N : ℝ) * θ.v i *
    g' ((∑ a, θ.w i a * x a) / Real.sqrt (N : ℝ)) * sgdErr g θ θStar p.σ x ζ
  have hsum : ∑ a : Fin N, (θ.w i a - c * x a) * θStar.w n a =
      (∑ a : Fin N, θ.w i a * θStar.w n a) - c * ∑ a : Fin N, θStar.w n a * x a := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun a _ => by ring
  rw [hsum, sub_div]
  congr 1
  simp only [c]
  ring

/-- Exact algebraic one-step update of the student-student overlap `Q` under `sgdStep`, valid for
all `N : ℕ`. -/
theorem opQ_orderParamsOf_sgdStep {K M N : ℕ} (g g' : ℝ → ℝ) (p : SgdParams)
    (θStar : NetWeights M N) (θ : NetWeights K N) (x : Fin N → ℝ) (ζ : ℝ)
    (i k : Fin K) :
    opQ (orderParamsOf (sgdStep g g' p θStar θ x ζ) θStar) i k =
      opQ (orderParamsOf θ θStar) i k -
        (1 / (N : ℝ)) *
          (p.ηw * θ.v i * sgdErr g θ θStar p.σ x ζ *
              g' (localField (θ.w i) x) * localField (θ.w k) x +
            p.ηw * θ.v k * sgdErr g θ θStar p.σ x ζ *
              g' (localField (θ.w k) x) * localField (θ.w i) x) +
        (1 / (N : ℝ)) *
          (p.ηw ^ 2 * θ.v i * θ.v k * (sgdErr g θ θStar p.σ x ζ) ^ 2 *
            g' (localField (θ.w i) x) * g' (localField (θ.w k) x) *
            ((x ⬝ᵥ x) / (N : ℝ))) := by
  by_cases hN : N = 0
  · subst hN
    simp [opQ_orderParamsOf]
  have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hN)
  have hsq : Real.sqrt (N : ℝ) ^ 2 = (N : ℝ) := Real.sq_sqrt hNpos.le
  have hsq_ne : Real.sqrt (N : ℝ) ≠ 0 := (Real.sqrt_pos.mpr hNpos).ne'
  simp only [opQ_orderParamsOf, sgdStep, localField, dotProduct]
  set Δ := sgdErr g θ θStar p.σ x ζ
  set gi := g' ((∑ a, θ.w i a * x a) / Real.sqrt (N : ℝ))
  set gk := g' ((∑ a, θ.w k a * x a) / Real.sqrt (N : ℝ))
  set ci := p.ηw / Real.sqrt (N : ℝ) * θ.v i * gi * Δ
  set ck := p.ηw / Real.sqrt (N : ℝ) * θ.v k * gk * Δ
  have hsum : ∑ a : Fin N, (θ.w i a - ci * x a) * (θ.w k a - ck * x a) =
      (∑ a, θ.w i a * θ.w k a) - ci * (∑ a, θ.w k a * x a) -
        ck * (∑ a, θ.w i a * x a) + ci * ck * (∑ a, x a * x a) := by
    simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun a _ => by ring
  rw [hsum]
  simp only [ci, ck]
  field_simp [hNpos.ne', hsq_ne]
  ring_nf
  rw [hsq]
  ring

/-- The teacher-teacher overlap `T` is invariant under `sgdStep`. -/
@[simp] theorem opT_orderParamsOf_sgdStep {K M N : ℕ} (g g' : ℝ → ℝ) (p : SgdParams)
    (θStar : NetWeights M N) (θ : NetWeights K N) (x : Fin N → ℝ) (ζ : ℝ) :
    opT (orderParamsOf (sgdStep g g' p θStar θ x ζ) θStar) = opT (orderParamsOf θ θStar) := by rfl

/-- The teacher readout weights `v*` are invariant under `sgdStep`. -/
theorem opVStar_orderParamsOf_sgdStep {K M N : ℕ} (g g' : ℝ → ℝ) (p : SgdParams)
    (θStar : NetWeights M N) (θ : NetWeights K N) (x : Fin N → ℝ) (ζ : ℝ) :
    opVStar (orderParamsOf (sgdStep g g' p θStar θ x ζ) θStar) =
      opVStar (orderParamsOf θ θStar) := by rfl

/-- Exact algebraic one-step update of the student readout weights `v` under `sgdStep`. -/
theorem opV_orderParamsOf_sgdStep {K M N : ℕ} (g g' : ℝ → ℝ) (p : SgdParams)
    (θStar : NetWeights M N) (θ : NetWeights K N) (x : Fin N → ℝ) (ζ : ℝ) (i : Fin K) :
    opV (orderParamsOf (sgdStep g g' p θStar θ x ζ) θStar) i =
      opV (orderParamsOf θ θStar) i -
        (1 / (N : ℝ)) * (p.ηv * sgdErr g θ θStar p.σ x ζ * g (localField (θ.w i) x)) := by
  simp only [opV_orderParamsOf, sgdStep]
  ring

/-- Non-vacuity witness: for `K = M = 1` and `N = 2`, the identity covariance state
`m = (0, 1, 1, 1, 1)` satisfies `IsValidOP m` and admits an explicit microscopic realization
`orderParamsOf θ θ* = m`. -/
private example :
    ∃ (m : OrderParams 1 1) (θ : NetWeights 1 2) (θStar : NetWeights 1 2),
      IsValidOP m ∧ orderParamsOf θ θStar = m := by
  let m : OrderParams 1 1 := mkOrderParams 0 1 1 (fun _ => 1) (fun _ => 1)
  have hcov : opCov m = (1 : Matrix (Fin (1 + 1)) (Fin (1 + 1)) ℝ) := by
    ext a b
    fin_cases a <;> fin_cases b <;> simp [m, opCov, Fin.addCases]
  have hm : IsValidOP m := by
    rw [IsValidOP, hcov]
    exact Matrix.PosSemidef.one
  obtain ⟨θ, θStar, hθ⟩ := exists_weights_of_isValidOP (N := 2) (by omega) hm
  exact ⟨m, θ, θStar, hm, hθ⟩

end MicroscopicAndUpdates

end Cslib.MachineLearning.OnlineSGD
