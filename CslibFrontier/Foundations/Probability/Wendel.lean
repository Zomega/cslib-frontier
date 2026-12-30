/-
Copyright (c) 2026 Google LLC. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Will Oursler
-/

module
-- upstream: candidate (Mathlib)

public import CslibFrontier.Init
public import CslibFrontier.Foundations.Geometry.Schlafli
public import CslibFrontier.Foundations.Probability.SphericalMeasure
import CslibFrontier.Foundations.Probability.Gaussian.Multivariate
import Mathlib.Analysis.InnerProductSpace.Dual
import Mathlib.Analysis.InnerProductSpace.Orthogonal
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Wendel's theorem on random open hemispheres

Formalizes Wendel's theorem (1962) on the probability that `n` i.i.d. uniform points on the unit
sphere `S^{d - 1} ⊂ EuclideanSpace ℝ (Fin d)` lie in a common open hemisphere:

$$
\mathbb{P}\!\left(\exists w \in S^{d - 1},\;
  \forall i \in \{1, \dots, n\},\; \langle x_i, w \rangle > 0\right)
  = \frac{1}{2^{n - 1}} \sum_{k = 0}^{d - 1} \binom{n - 1}{k}.
$$

The proof combines:
1. Hyperplane nullity of `sphereMeasure d` (`sphereMeasure_hyperplane_eq_zero`), yielding
   almost-sure linear independence for `k ≤ d` (`sphereMeasure_pi_ae_linearIndependent`) and
   almost-sure `d`-general position for all `n` (`sphereMeasure_pi_ae_generalPosition`).
2. Sign-flip invariance of `Measure.pi (fun _ => sphereMeasure d)` together with Schläfli's
   sign-pattern count (`Cslib.ForMathlib.schlafli_card_signPatterns`).

## Main definitions

* `Cslib.ForMathlib.ProbabilityTheory.wendelProb`: Wendel's closed-form hemisphere probability
  `2^{-(n - 1)} * ∑ k ∈ Finset.range d, (n - 1).choose k`.
* `Cslib.ForMathlib.ProbabilityTheory.openHemisphereSet`: the set of `n`-tuples in
  `EuclideanSpace ℝ (Fin d)` lying strictly inside some open hemisphere `{z | 0 < ⟪z, w⟫}`.

## Main results

* `Cslib.ForMathlib.ProbabilityTheory.wendelProb_eq_one_of_le`,
  `Cslib.ForMathlib.ProbabilityTheory.wendelProb_mem_Ioo`: boundary and interior values of
  `wendelProb`.
* `Cslib.ForMathlib.ProbabilityTheory.sphereMeasure_hyperplane_eq_zero`,
  `Cslib.ForMathlib.ProbabilityTheory.sphereMeasure_pi_ae_linearIndependent`,
  `Cslib.ForMathlib.ProbabilityTheory.sphereMeasure_pi_ae_generalPosition`: hyperplane nullity,
  almost-sure linear independence, and almost-sure general position for i.i.d. spherical samples.
* `Cslib.ForMathlib.ProbabilityTheory.wendel_theorem`: Wendel's exact hemisphere probability
  theorem for all `d ≥ 1` and `n ≥ 1`.
* `Cslib.ForMathlib.ProbabilityTheory.sphereMeasure_pi_ae_openHemisphere`: almost-sure open
  hemisphere containment for `1 ≤ n ≤ d`.

## References

* J. G. Wendel, *A problem in geometric probability*, Math. Scand. 11 (1962), 109–111.
-/

open Cslib.BitString Cslib.ForMathlib MeasureTheory ProbabilityTheory Set
open scoped ENNReal RealInnerProductSpace BigOperators

public noncomputable section

namespace Cslib.ForMathlib.ProbabilityTheory

/-! ### Wendel's probability formula -/

/-- Wendel's exact open-hemisphere probability
`2^{-(n - 1)} * ∑ k ∈ Finset.range d, (Nat.choose (n - 1) k : ℝ)`. -/
def wendelProb (n d : ℕ) : ℝ :=
  ((2 : ℝ) ^ (n - 1))⁻¹ * ∑ k ∈ Finset.range d, (Nat.choose (n - 1) k : ℝ)

/-- Defining formula for `wendelProb`. -/
theorem wendelProb_def (n d : ℕ) :
    wendelProb n d = ((2 : ℝ) ^ (n - 1))⁻¹ * ∑ k ∈ Finset.range d, (Nat.choose (n - 1) k : ℝ) := by
  rw [wendelProb]

/-- When `1 ≤ n ≤ d`, `wendelProb n d = 1`. -/
theorem wendelProb_eq_one_of_le {n d : ℕ} (hn : 1 ≤ n) (hnd : n ≤ d) :
    wendelProb n d = 1 := by
  rw [wendelProb_def]
  have hsum : ∑ k ∈ Finset.range d, Nat.choose (n - 1) k = 2 ^ (n - 1) := by
    rw [← Nat.sum_range_choose (n - 1), show n - 1 + 1 = n by omega]
    symm
    refine Finset.sum_subset (Finset.range_mono hnd) fun k _ hk => ?_
    rw [Finset.mem_range, not_lt] at hk
    exact Nat.choose_eq_zero_of_lt (by omega)
  have hsumR : ∑ k ∈ Finset.range d, (Nat.choose (n - 1) k : ℝ) = (2 : ℝ) ^ (n - 1) := by
    exact_mod_cast hsum
  rw [hsumR, inv_mul_cancel₀ (by positivity)]

/-- When `1 ≤ d < n`, `wendelProb n d ∈ Set.Ioo 0 1`. -/
theorem wendelProb_mem_Ioo {n d : ℕ} (hd : 1 ≤ d) (hdn : d < n) :
    wendelProb n d ∈ Ioo (0 : ℝ) 1 := by
  rw [wendelProb_def]
  have hpow : (0 : ℝ) < (2 : ℝ) ^ (n - 1) := by positivity
  have hpos_nat : 1 ≤ ∑ k ∈ Finset.range d, Nat.choose (n - 1) k := by
    calc 1 = Nat.choose (n - 1) 0 := (Nat.choose_zero_right _).symm
      _ ≤ ∑ k ∈ Finset.range d, Nat.choose (n - 1) k :=
          Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_range.mpr hd)
  have hlt_nat : ∑ k ∈ Finset.range d, Nat.choose (n - 1) k < 2 ^ (n - 1) := by
    rw [← Nat.sum_range_choose (n - 1), show n - 1 + 1 = n by omega]
    have hsub : Finset.range d ⊆ Finset.range n := Finset.range_mono hdn.le
    have hmem : n - 1 ∈ Finset.range n := Finset.mem_range.mpr (by omega)
    have hnot : n - 1 ∉ Finset.range d := by
      rw [Finset.mem_range]
      omega
    have h1 : (∑ k ∈ Finset.range d, Nat.choose (n - 1) k) + Nat.choose (n - 1) (n - 1) =
        ∑ k ∈ insert (n - 1) (Finset.range d), Nat.choose (n - 1) k := by
      rw [Finset.sum_insert hnot, add_comm]
    have h2 : ∑ k ∈ insert (n - 1) (Finset.range d), Nat.choose (n - 1) k ≤
        ∑ k ∈ Finset.range n, Nat.choose (n - 1) k :=
      Finset.sum_le_sum_of_subset (Finset.insert_subset hmem hsub)
    rw [Nat.choose_self] at h1
    omega
  constructor
  · have : (0 : ℝ) < ∑ k ∈ Finset.range d, (Nat.choose (n - 1) k : ℝ) := by
      exact_mod_cast (show 0 < ∑ k ∈ Finset.range d, Nat.choose (n - 1) k by omega)
    exact mul_pos (inv_pos.mpr hpow) this
  · rw [inv_mul_lt_iff₀ hpow, mul_one]
    exact_mod_cast hlt_nat

/-! ### Open hemisphere event -/

/-- The set of `n`-tuples in `EuclideanSpace ℝ (Fin d)` lying strictly inside some open hemisphere
`{z | 0 < ⟪z, w⟫}` with `‖w‖ = 1`. -/
def openHemisphereSet (d n : ℕ) : Set (Fin n → EuclideanSpace ℝ (Fin d)) :=
  {x | ∃ w : EuclideanSpace ℝ (Fin d), ‖w‖ = 1 ∧ ∀ i : Fin n, 0 < ⟪x i, w⟫}

/-- Defining formula for `openHemisphereSet`. -/
theorem openHemisphereSet_def (d n : ℕ) :
    openHemisphereSet d n =
      {x | ∃ w : EuclideanSpace ℝ (Fin d), ‖w‖ = 1 ∧ ∀ i : Fin n, 0 < ⟪x i, w⟫} := by
  rw [openHemisphereSet]

/-- `openHemisphereSet d n` is open in `Fin n → EuclideanSpace ℝ (Fin d)`. -/
theorem isOpen_openHemisphereSet (d n : ℕ) : IsOpen (openHemisphereSet d n) := by
  have heq : openHemisphereSet d n =
      ⋃ w ∈ Metric.sphere (0 : EuclideanSpace ℝ (Fin d)) 1,
        ⋂ i : Fin n, {x : Fin n → EuclideanSpace ℝ (Fin d) | 0 < ⟪x i, w⟫} := by
    ext x
    simp [openHemisphereSet_def]
  rw [heq]
  exact isOpen_biUnion fun w _ => isOpen_iInter_of_finite fun i =>
    isOpen_lt continuous_const ((continuous_apply i).inner continuous_const)

/-- For `n ≥ 1`, membership in `openHemisphereSet d n` is equivalent to the existence of an
arbitrary (not necessarily unit) vector `w` with `∀ i, 0 < ⟪x i, w⟫`. -/
theorem mem_openHemisphereSet_iff {d n : ℕ} (hn : 1 ≤ n)
    {x : Fin n → EuclideanSpace ℝ (Fin d)} :
    x ∈ openHemisphereSet d n ↔ ∃ w : EuclideanSpace ℝ (Fin d), ∀ i : Fin n, 0 < ⟪x i, w⟫ := by
  rw [openHemisphereSet_def]
  constructor
  · rintro ⟨w, _, hw⟩
    exact ⟨w, hw⟩
  · rintro ⟨w, hw⟩
    have hw_ne : w ≠ 0 := by
      intro h0
      have := hw ⟨0, hn⟩
      rw [h0, inner_zero_right] at this
      exact lt_irrefl 0 this
    have hwn : 0 < ‖w‖ := norm_pos_iff.mpr hw_ne
    refine ⟨‖w‖⁻¹ • w, by simp [norm_smul, inv_mul_cancel₀ hwn.ne'], fun i => ?_⟩
    rw [real_inner_smul_right]
    exact mul_pos (inv_pos.mpr hwn) (hw i)

/-- Every linearly independent family `x : Fin n → EuclideanSpace ℝ (Fin d)` (`n ≥ 1`) lies in
`openHemisphereSet d n`. -/
theorem mem_openHemisphereSet_of_linearIndependent {d n : ℕ} (hn : 1 ≤ n)
    {x : Fin n → EuclideanSpace ℝ (Fin d)} (hx : LinearIndependent ℝ x) :
    x ∈ openHemisphereSet d n := by
  rw [mem_openHemisphereSet_iff hn]
  let S : Submodule ℝ (EuclideanSpace ℝ (Fin d)) := Submodule.span ℝ (Set.range x)
  let b : Module.Basis (Fin n) ℝ S := Module.Basis.span hx
  let fS : S →ₗ[ℝ] ℝ := b.constr ℝ (fun _ => (1 : ℝ))
  obtain ⟨f, hf⟩ := fS.exists_extend
  let fCLM : EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ := f.toContinuousLinearMap
  let w : EuclideanSpace ℝ (Fin d) := (InnerProductSpace.toDual ℝ _).symm fCLM
  refine ⟨w, fun i => ?_⟩
  have hxw : ⟪x i, w⟫ = f (x i) := by
    rw [real_inner_comm]
    change (InnerProductSpace.toDual ℝ _ w) (x i) = f (x i)
    simp [w, fCLM]
  rw [hxw]
  have hbi : (b i : EuclideanSpace ℝ (Fin d)) = x i :=
    congrArg Subtype.val (Module.Basis.span_apply hx i)
  have hfi : f (x i) = fS (b i) := by
    rw [← hbi]
    exact congrArg (fun g : S →ₗ[ℝ] ℝ => g (b i)) hf
  rw [hfi, show fS (b i) = 1 from Module.Basis.constr_basis b ℝ _ i]
  exact one_pos

/-! ### Hyperplane nullity and almost-sure general position -/

/-- Every proper hyperplane `{x | ⟪u, x⟫ = 0}` (`u ≠ 0`) has `sphereMeasure d`-measure zero. -/
theorem sphereMeasure_hyperplane_eq_zero {d : ℕ} (hd : 1 ≤ d)
    {u : EuclideanSpace ℝ (Fin d)} (hu : u ≠ 0) :
    sphereMeasure d {x | ⟪u, x⟫ = 0} = 0 := by
  have hmeas : MeasurableSet {x : EuclideanSpace ℝ (Fin d) | ⟪u, x⟫ = 0} :=
    (isClosed_eq (continuous_const.inner continuous_id) continuous_const).measurableSet
  rw [sphereMeasure_eq_map_normalizeVec, Measure.map_apply (measurable_normalizeVec d) hmeas]
  have hsub : normalizeVec ⁻¹' {x | ⟪u, x⟫ = 0} ⊆
      ({0} : Set (EuclideanSpace ℝ (Fin d))) ∪ {x | ⟪u, x⟫ ∈ ({0} : Set ℝ)} := by
    intro x hx
    by_cases hx0 : x = 0
    · exact Or.inl hx0
    · right
      simp only [mem_preimage, mem_ofPred_eq, normalizeVec, real_inner_smul_right,
        mul_eq_zero, inv_eq_zero, norm_eq_zero, hx0, false_or] at hx
      exact hx
  have h0 : stdGaussian (EuclideanSpace ℝ (Fin d)) {0} = 0 := stdGaussian_singleton_zero_eq_zero hd
  have hhyp : stdGaussian (EuclideanSpace ℝ (Fin d)) {x | ⟪u, x⟫ ∈ ({0} : Set ℝ)} = 0 :=
    nonpos_iff_eq_zero.mp (by simpa using stdGaussian_inner_mem_le hu (measurableSet_singleton 0))
  exact measure_mono_null hsub (measure_union_null h0 hhyp)

private theorem sphereMeasure_proper_submodule_eq_zero {d : ℕ} (hd : 1 ≤ d)
    {S : Submodule ℝ (EuclideanSpace ℝ (Fin d))} (hS : S ≠ ⊤) :
    sphereMeasure d (S : Set (EuclideanSpace ℝ (Fin d))) = 0 := by
  have horth : Sᗮ ≠ ⊥ := by
    intro hbot
    exact hS (by simpa [hbot] using S.orthogonal_orthogonal.symm)
  obtain ⟨u, huS, hu0⟩ := Submodule.exists_mem_ne_zero_of_ne_bot horth
  refine measure_mono_null (fun x hx => ?_) (sphereMeasure_hyperplane_eq_zero hd hu0)
  change ⟪u, x⟫ = 0
  rw [real_inner_comm]
  exact huS x hx

private theorem isOpen_linearIndependent (d m : ℕ) :
    IsOpen {x : Fin m → EuclideanSpace ℝ (Fin d) | LinearIndependent ℝ x} := by
  rw [← isClosed_compl_iff]
  let K := Metric.sphere (0 : Fin m → ℝ) 1
  have : CompactSpace K := isCompact_iff_compactSpace.mp (isCompact_sphere 0 1)
  let Z : Set (K × (Fin m → EuclideanSpace ℝ (Fin d))) :=
    {p | ∑ i : Fin m, p.1.val i • p.2 i = 0}
  have hZ : IsClosed Z := by
    have hcont : ∀ s : Finset (Fin m),
        Continuous (fun p : K × (Fin m → EuclideanSpace ℝ (Fin d)) =>
          ∑ i ∈ s, p.1.val i • p.2 i) := by
      intro s
      induction s using Finset.induction_on with
      | empty => simpa using continuous_const
      | insert a t hat ih =>
        simp_rw [Finset.sum_insert hat]
        exact (((continuous_apply a).comp (continuous_subtypeVal.comp continuous_fst)).smul
          ((continuous_apply a).comp continuous_snd)).add ih
    exact isClosed_eq (hcont Finset.univ) continuous_const
  have heq : {x : Fin m → EuclideanSpace ℝ (Fin d) | LinearIndependent ℝ x}ᶜ =
      Prod.snd '' Z := by
    ext x
    simp only [mem_compl_iff, mem_ofPred_eq, mem_image, Prod.exists, Z]
    rw [Fintype.linearIndependent_iff]
    push Not
    constructor
    · rintro ⟨c, hc, i, hi⟩
      have hcn : c ≠ 0 := fun h0 => hi (by simp [h0])
      have hnorm : 0 < ‖c‖ := norm_pos_iff.mpr hcn
      refine ⟨⟨‖c‖⁻¹ • c, by simp [K, norm_smul, inv_mul_cancel₀ hnorm.ne']⟩, x, ?_, rfl⟩
      simp only [Pi.smul_apply, smul_eq_mul, mul_smul, ← Finset.smul_sum, hc, smul_zero]
    · rintro ⟨⟨c, hcK⟩, _, hsum, rfl⟩
      have hcn : c ≠ 0 := by
        intro h0
        simp [K, h0] at hcK
      obtain ⟨i, hi⟩ := Function.ne_iff.mp hcn
      exact ⟨c, hsum, i, hi⟩
  rw [heq]
  exact isClosedMap_snd_of_compactSpace Z hZ

private theorem measurePreserving_pi_map {ι : Type*} [Fintype ι]
    {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    {μ : Measure α} {ν : Measure β} [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    {f : ι → α → β} (hf : ∀ i, MeasurePreserving (f i) μ ν) :
    MeasurePreserving (fun (x : ι → α) i => f i (x i))
      (Measure.pi fun _ : ι => μ) (Measure.pi fun _ : ι => ν) := by
  have hm : Measurable (fun (x : ι → α) i => f i (x i)) :=
    Measurable.of_eval fun i => (hf i).measurable.comp (measurable_pi_apply i)
  refine ⟨hm, (Measure.pi_eq fun s hs => ?_).symm⟩
  rw [Measure.map_apply hm (MeasurableSet.univ_pi hs)]
  have hpre : (fun (x : ι → α) i => f i (x i)) ⁻¹' Set.univ.pi s =
      Set.univ.pi (fun i => f i ⁻¹' s i) := by
    ext x
    simp
  rw [hpre, Measure.pi_pi]
  exact Finset.prod_congr rfl fun i _ => by
    rw [← Measure.map_apply (hf i).measurable (hs i), (hf i).map_eq]

private theorem measurePreserving_finSnoc {α : Type*} [MeasurableSpace α]
    (μ : Measure α) [IsProbabilityMeasure μ] (k : ℕ) :
    MeasurePreserving (fun (p : (Fin k → α) × α) => Fin.snoc p.1 p.2)
      ((Measure.pi fun _ : Fin k => μ).prod μ) (Measure.pi fun _ : Fin (k + 1) => μ) := by
  let f : (Fin k → α) × α → Fin (k + 1) → α := fun p => Fin.snoc p.1 p.2
  have hf : Measurable f :=
    Measurable.of_eval fun i => by
      refine Fin.lastCases ?_ (fun j => ?_) i
      · change Measurable fun p : (Fin k → α) × α => Fin.snoc (α := fun _ => α) p.1 p.2 (Fin.last k)
        simp only [Fin.snoc_last]
        exact measurable_snd
      · change Measurable fun p : (Fin k → α) × α => Fin.snoc (α := fun _ => α) p.1 p.2 j.castSucc
        simp only [Fin.snoc_castSucc]
        exact (measurable_pi_apply j).comp measurable_fst
  refine ⟨hf, (Measure.pi_eq fun s hs => ?_).symm⟩
  rw [Measure.map_apply hf (MeasurableSet.univ_pi hs)]
  have hpre :
      f ⁻¹' Set.univ.pi s = Set.univ.pi (fun j : Fin k => s j.castSucc) ×ˢ s (Fin.last k) := by
    ext ⟨y, v⟩
    simp only [mem_preimage, mem_univ_pi, mem_prod, f]
    constructor
    · intro h
      exact ⟨fun j => by simpa using h j.castSucc, by simpa using h (Fin.last k)⟩
    · rintro ⟨hy, hv⟩ i
      refine Fin.lastCases ?_ (fun j => ?_) i
      · simpa using hv
      · simpa using hy j
  rw [hpre, Measure.prod_prod, Measure.pi_pi, Fin.prod_univ_castSucc]

/-- For `d ≥ 1` and `k ≤ d`, `k` i.i.d. draws from `sphereMeasure d` are almost surely linearly
independent. -/
theorem sphereMeasure_pi_ae_linearIndependent {d k : ℕ} (hd : 1 ≤ d) (hkd : k ≤ d) :
    ∀ᵐ x ∂(Measure.pi fun _ : Fin k => sphereMeasure d), LinearIndependent ℝ x := by
  let E := EuclideanSpace ℝ (Fin d)
  induction k with
  | zero => exact ae_of_all _ fun _ => linearIndependent_empty_type
  | succ k ih =>
    have hmp := measurePreserving_finSnoc (sphereMeasure d) k
    have hopen : IsOpen
        {p : (Fin k → E) × E | LinearIndependent ℝ (Fin.snoc (α := fun _ => E) p.1 p.2)} := by
      have hcont : Continuous (fun p : (Fin k → E) × E => Fin.snoc (α := fun _ => E) p.1 p.2) :=
        continuous_pi fun i => by
          refine Fin.lastCases ?_ (fun j => ?_) i
          · exact continuous_snd.congr (fun _ => by simp)
          · exact ((continuous_apply j).comp continuous_fst).congr (fun _ => by simp)
      exact (isOpen_linearIndependent d (k + 1)).preimage hcont
    rw [← hmp.map_eq, ae_map_iff hmp.measurable.aemeasurable
      (isOpen_linearIndependent d (k + 1)).measurableSet]
    rw [Measure.ae_prod_iff_ae_ae hopen.measurableSet]
    filter_upwards [ih (by omega)] with y hy
    have hspan_zero : sphereMeasure d (Submodule.span ℝ (Set.range y) : Set E) = 0 := by
      refine sphereMeasure_proper_submodule_eq_zero hd fun htop => ?_
      have hle : Module.finrank ℝ (Submodule.span ℝ (Set.range y)) ≤ k := by
        classical
        exact (finrank_span_le_card (Set.range y)).trans <| by
          simpa [Set.toFinset_range] using (Finset.card_image_le (f := y) (s := Finset.univ))
      rw [htop, finrank_top, finrank_euclideanSpace, Fintype.card_fin] at hle
      omega
    have hnot : ∀ᵐ v ∂sphereMeasure d, v ∉ Submodule.span ℝ (Set.range y) := by
      simpa [ae_iff] using hspan_zero
    filter_upwards [hnot] with v hv
    rw [Fintype.linearIndependent_iff]
    intro c hc i
    have hclast : c (Fin.last k) = 0 := by
      by_contra hne0
      apply hv
      have heq : v = ∑ j : Fin k, (-(c (Fin.last k))⁻¹ * c j.castSucc) • y j := by
        rw [Fin.sum_univ_castSucc] at hc
        simp only [Fin.snoc_castSucc, Fin.snoc_last] at hc
        have h1 : c (Fin.last k) • v = -∑ j : Fin k, c j.castSucc • y j :=
          eq_neg_of_add_eq_zero_right hc
        have h2 := congrArg ((c (Fin.last k))⁻¹ • ·) h1
        rw [inv_smul_smul₀ hne0, smul_neg, Finset.smul_sum, ← Finset.sum_neg_distrib] at h2
        simpa [smul_smul, neg_mul] using h2
      rw [heq]
      exact Submodule.sum_mem _ fun j _ =>
        Submodule.smul_mem _ _ (Submodule.subset_span ⟨j, rfl⟩)
    refine Fin.lastCases hclast (fun j => ?_) i
    rw [Fin.sum_univ_castSucc, hclast, zero_smul, add_zero] at hc
    simp only [Fin.snoc_castSucc] at hc
    exact Fintype.linearIndependent_iff.mp hy (fun r => c r.castSucc) hc j

/-- For `d ≥ 1` and every `n : ℕ`, `n` i.i.d. draws from `sphereMeasure d` are almost surely in
`d`-general position. -/
theorem sphereMeasure_pi_ae_generalPosition {d : ℕ} (hd : 1 ≤ d) (n : ℕ) :
    ∀ᵐ x ∂(Measure.pi fun _ : Fin n => sphereMeasure d), InGeneralPosition d x := by
  unfold InGeneralPosition
  rw [ae_all_iff]
  intro S
  by_cases hS : S.card ≤ d
  · simp only [hS, forall_const]
    let e : Fin S.card ≃ S := (Fintype.equivFinOfCardEq (Fintype.card_coe S)).symm
    let proj : (Fin n → EuclideanSpace ℝ (Fin d)) → (Fin S.card → EuclideanSpace ℝ (Fin d)) :=
      fun x j => x (e j).val
    have hmp : MeasurePreserving proj
        (Measure.pi fun _ : Fin n => sphereMeasure d)
        (Measure.pi fun _ : Fin S.card => sphereMeasure d) := by
      have hproj_meas : Measurable proj :=
        Measurable.of_eval fun j => measurable_pi_apply (e j).val
      refine ⟨hproj_meas, (Measure.pi_eq fun s hs => ?_).symm⟩
      rw [Measure.map_apply hproj_meas (MeasurableSet.univ_pi hs)]
      let t : Fin n → Set (EuclideanSpace ℝ (Fin d)) := fun i =>
        if hi : i ∈ S then s (e.symm ⟨i, hi⟩) else Set.univ
      have hpre : proj ⁻¹' Set.univ.pi s = Set.univ.pi t := by
        ext x
        simp only [mem_preimage, mem_univ_pi, proj, t]
        constructor
        · intro hx i
          by_cases hi : i ∈ S
          · simp only [dite_eq_left hi]
            simpa using hx (e.symm ⟨i, hi⟩)
          · simp [hi]
        · intro hx j
          have h := hx (e j).val
          simpa [(e j).property] using h
      rw [hpre, Measure.pi_pi]
      have hsplit : ∏ i : Fin n, sphereMeasure d (t i) = ∏ i ∈ S, sphereMeasure d (t i) := by
        symm
        refine Finset.prod_subset (Finset.subset_univ S) fun i _ hi => ?_
        simp [t, hi]
      rw [hsplit, ← Finset.prod_coe_sort S (fun i => sphereMeasure d (t i))]
      refine Fintype.prod_equiv e.symm _ _ fun i => ?_
      simp [t, i.property]
    have hae := hmp.quasiMeasurePreserving.ae (sphereMeasure_pi_ae_linearIndependent hd hS)
    filter_upwards [hae] with x hx
    have hcomp : (fun i : S => x i.val) = proj x ∘ e.symm := by
      funext i
      simp [proj]
    rw [hcomp]
    exact hx.comp e.symm e.symm.injective
  · exact ae_of_all _ fun _ h => absurd h hS

/-! ### Wendel's theorem -/

private theorem inGeneralPosition_inner_of_inGeneralPosition {d n : ℕ}
    {x : Fin n → EuclideanSpace ℝ (Fin d)} (hx : InGeneralPosition d x) :
    InGeneralPosition d (fun i : Fin n =>
      (InnerProductSpace.toDual ℝ (EuclideanSpace ℝ (Fin d)) (x i)).toLinearMap) := by
  intro S hS
  have hli := hx S hS
  rw [Fintype.linearIndependent_iff] at hli ⊢
  intro c hc i
  refine hli c ?_ i
  have h0 : ∀ w : EuclideanSpace ℝ (Fin d), ⟪∑ j : S, c j • x j.val, w⟫ = 0 := fun w => by
    have := congrArg (fun f : EuclideanSpace ℝ (Fin d) →ₗ[ℝ] ℝ => f w) hc
    simpa [sum_inner, real_inner_smul_left, InnerProductSpace.toDual_apply_apply] using this
  exact inner_self_eq_zero.mp (h0 _)

/-- **Wendel's theorem (1962):** for all `d ≥ 1` and `n ≥ 1`, the probability that `n` i.i.d.
uniform points on `S^{d - 1}` lie in a common open hemisphere equals
`wendelProb n d = 2^{-(n - 1)} * ∑ k ∈ Finset.range d, (n - 1).choose k`. -/
theorem wendel_theorem {d n : ℕ} (hd : 1 ≤ d) (hn : 1 ≤ n) :
    ((Measure.pi fun _ : Fin n => sphereMeasure d) (openHemisphereSet d n)).toReal =
      wendelProb n d := by
  let E := EuclideanSpace ℝ (Fin d)
  let μ : Measure (Fin n → E) := Measure.pi fun _ : Fin n => sphereMeasure d
  have hH_meas : MeasurableSet (openHemisphereSet d n) :=
    (isOpen_openHemisphereSet d n).measurableSet
  let flip : (Fin n → Bool) → (Fin n → E) → (Fin n → E) :=
    fun s x i => signVal (s i) • x i
  have hflip_one (b : Bool) :
      MeasurePreserving (fun z : E => signVal b • z) (sphereMeasure d) (sphereMeasure d) := by
    cases b with
    | false =>
      simp only [signVal_false, one_smul]
      exact ⟨measurable_id, Measure.map_id⟩
    | true =>
      have hneg : (fun z : E => signVal true • z) = ⇑(LinearIsometryEquiv.neg ℝ (E := E)) := by
        funext z
        simp
      rw [hneg]
      exact ⟨(LinearIsometryEquiv.neg ℝ).continuous.measurable,
        sphereMeasure_map_linearIsometryEquiv (LinearIsometryEquiv.neg ℝ)⟩
  have hflip_mp (s : Fin n → Bool) : MeasurePreserving (flip s) μ μ :=
    measurePreserving_pi_map fun i => hflip_one (s i)
  have hsum_eq : (2 : ℝ) ^ n * (μ (openHemisphereSet d n)).toReal =
      ∫ x, (∑ s : Fin n → Bool,
        (flip s ⁻¹' openHemisphereSet d n).indicator (fun _ => (1 : ℝ)) x) ∂μ := by
    rw [integral_finsetSum _ fun s _ =>
      (integrable_const (1 : ℝ)).indicator (hH_meas.preimage (hflip_mp s).measurable)]
    have hterm (s : Fin n → Bool) :
        ∫ x, (flip s ⁻¹' openHemisphereSet d n).indicator (fun _ => (1 : ℝ)) x ∂μ =
          (μ (openHemisphereSet d n)).toReal := by
      rw [integral_indicator (hH_meas.preimage (hflip_mp s).measurable),
        setIntegral_const, smul_eq_mul, mul_one, Measure.real_def,
        (hflip_mp s).measure_preimage hH_meas.nullMeasurableSet]
    simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fin,
      Fintype.card_bool, nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat]
  have hae_count : (fun x : Fin n → E => ∑ s : Fin n → Bool,
        (flip s ⁻¹' openHemisphereSet d n).indicator (fun _ => (1 : ℝ)) x) =ᵐ[μ]
      fun _ => (2 * ∑ k ∈ Finset.range d, (Nat.choose (n - 1) k : ℝ)) := by
    filter_upwards [sphereMeasure_pi_ae_generalPosition hd n] with x hx
    let ℓ : Fin n → (E →ₗ[ℝ] ℝ) := fun i =>
      (InnerProductSpace.toDual ℝ E (x i)).toLinearMap
    have hmem (s : Fin n → Bool) :
        x ∈ flip s ⁻¹' openHemisphereSet d n ↔ s ∈ realizedSignPatterns ℓ := by
      rw [mem_preimage, mem_openHemisphereSet_iff hn, mem_realizedSignPatterns]
      simp only [flip, ℓ, real_inner_smul_left, ContinuousLinearMap.coe_coe,
        InnerProductSpace.toDual_apply_apply]
      rfl
    have hind : ∑ s : Fin n → Bool,
        (flip s ⁻¹' openHemisphereSet d n).indicator (fun _ => (1 : ℝ)) x =
        ((realizedSignPatterns ℓ).card : ℝ) := by
      rw [show ((realizedSignPatterns ℓ).card : ℝ) =
        ∑ s : Fin n → Bool, if s ∈ realizedSignPatterns ℓ then (1 : ℝ) else 0 by simp]
      refine Finset.sum_congr rfl fun s _ => ?_
      by_cases hs : s ∈ realizedSignPatterns ℓ
      · rw [Set.indicator_of_mem ((hmem s).mpr hs), ite_eq_left hs]
      · rw [Set.indicator_of_notMem (mt (hmem s).mp hs), ite_eq_right hs]
    have hfin : Module.finrank ℝ E = d := by simp [E, finrank_euclideanSpace]
    have hgp : InGeneralPosition (Module.finrank ℝ E) ℓ := by
      rw [hfin]
      exact inGeneralPosition_inner_of_inGeneralPosition hx
    have hcard := schlafli_card_signPatterns n hn ℓ hgp
    rw [hfin] at hcard
    rw [hind, hcard]
    push_cast
    rfl
  rw [integral_congr_ae hae_count, integral_const, probReal_univ, one_smul] at hsum_eq
  rw [wendelProb_def]
  have hpow : (2 : ℝ) ^ n = 2 * (2 : ℝ) ^ (n - 1) := by
    conv_lhs => rw [show n = (n - 1) + 1 by omega, pow_succ']
  rw [hpow] at hsum_eq
  have hne : (2 : ℝ) ^ (n - 1) ≠ 0 := by positivity
  field_simp [hne]
  linarith

/-- For `1 ≤ n ≤ d`, `n` i.i.d. uniform points on `S^{d - 1}` lie in a common open hemisphere
almost surely. -/
theorem sphereMeasure_pi_ae_openHemisphere {d n : ℕ} (hn : 1 ≤ n) (hnd : n ≤ d) :
    ∀ᵐ x ∂(Measure.pi fun _ : Fin n => sphereMeasure d), x ∈ openHemisphereSet d n :=
  (sphereMeasure_pi_ae_linearIndependent (hn.trans hnd) hnd).mono fun _ hx =>
    mem_openHemisphereSet_of_linearIndependent hn hx

/-! ### Non-vacuity witness -/

/-- Witness: 3 i.i.d. uniform points on the circle `S¹` lie in a common open semicircle with
exact probability `3 / 4`. -/
private example :
    ((Measure.pi fun _ : Fin 3 => sphereMeasure 2) (openHemisphereSet 2 3)).toReal = 3 / 4 := by
  rw [wendel_theorem (by norm_num) (by norm_num), wendelProb_def]
  norm_num [Finset.sum_range_succ]

end Cslib.ForMathlib.ProbabilityTheory
