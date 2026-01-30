import Mathlib.Data.Real.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

def Vec (d : Nat) := Fin d → ℝ
def Mat (m n : Nat) := Matrix (Fin m) (Fin n) ℝ

noncomputable def softmax (v : Vec d) : Vec d :=
  let sum_exp := Finset.univ.sum (fun i => Real.exp (v i))
  let sm := fun i => Real.exp (v i) / sum_exp
  sm

noncomputable def dot (v w : Vec d) : ℝ :=
  Finset.univ.sum (fun i => v i * w i)

noncomputable def attention (q : Vec d) (K : Mat n d) (V : Mat n d) : Vec d :=
  let scores := fun i => dot q (K i)
  let weights := softmax scores
  let attn := fun j => Finset.univ.sum (fun i => weights i * V i j)
  attn

noncomputable def multiAttention (Q : Mat m d) (K : Mat n d) (V : Mat n d) : Mat m d :=
  fun i => attention (Q i) K V

theorem softmax_pos (v : Vec d) (i : Fin d) :
  0 < softmax v i := by
  have h_exp : 0 < Real.exp (v i) := Real.exp_pos (v i)
  have h_sum : 0 < Finset.univ.sum (fun j => Real.exp (v j)) := by
    apply Finset.sum_pos
    · intro j hj
      exact Real.exp_pos (v j)
    · exact ⟨i, Finset.mem_univ i⟩
  exact div_pos h_exp h_sum

theorem softmax_sum_one (v : Vec d) (h : d > 0) :
  Finset.univ.sum (fun i => softmax v i) = 1 := by
  let sum_exp := Finset.univ.sum (fun i => Real.exp (v i))
  have h_sum : sum_exp > 0 := by
    apply Finset.sum_pos
    · intro i hi
      exact Real.exp_pos (v i)
    · haveI : Nonempty (Fin d) := Fin.pos_iff_nonempty.mp h
      exact Finset.univ_nonempty
  unfold softmax
  ring_nf
  rw [← Finset.sum_mul]
  exact mul_inv_cancel₀ (ne_of_gt h_sum)

theorem attention_weighted_sum (q : Vec d) (K : Mat n d) (h : n > 0) :
  Finset.univ.sum (fun i => softmax (fun j => dot q (K j)) i) = 1 := by
  let scores := fun i => dot q (K i)
  have h_softmax := softmax_sum_one scores h
  exact h_softmax

theorem multiAttention_row_sum (Q : Mat m d) (K : Mat n d) (V : Mat n d) (i : Fin m) :
  Finset.univ.sum (fun j => multiAttention Q K V i j) =
    Finset.univ.sum (fun j => attention (Q i) K V j) := by
  unfold multiAttention
  rfl

theorem multiAttention_weights_sum (Q : Mat m d) (K : Mat n d) (i : Fin m) (h : n > 0) :
  Finset.univ.sum (fun j => softmax (fun k => dot (Q i) (K k)) j) = 1 := by
  let scores := fun k => dot (Q i) (K k)
  have h_softmax := softmax_sum_one scores h
  exact h_softmax

theorem attention_linear_combination (q : Vec d) (K : Mat n d) (V : Mat n d) :
  let weights := softmax (fun i => dot q (K i))
  Finset.univ.sum (fun i => weights i * V i j) = attention q K V j := by
  unfold attention
  rfl

theorem attention_weights_positive (q : Vec d) (K : Mat n d) (i : Fin n) :
  0 < softmax (fun j => dot q (K j)) i := by
  let scores := fun j => dot q (K j)
  have h_pos := softmax_pos scores i
  exact h_pos

theorem multiAttention_weights_positive (Q : Mat m d) (K : Mat n d) (i : Fin m) (j : Fin n) :
  0 < softmax (fun k => dot (Q i) (K k)) j := by
  let scores := fun k => dot (Q i) (K k)
  have h_pos := softmax_pos scores j
  exact h_pos

theorem multiAttention_row_weights_sum (Q : Mat m d) (K : Mat n d) (i : Fin m) (h : n > 0) :
  Finset.univ.sum (fun j => softmax (fun k => dot (Q i) (K k)) j) = 1 := by
  let scores := fun k => dot (Q i) (K k)
  have h_softmax := softmax_sum_one scores h
  exact h_softmax

theorem attention_output_linear (q : Vec d) (K : Mat n d) (V : Mat n d) (j : Fin d) :
  attention q K V j =
    Finset.univ.sum (fun i => softmax (fun k => dot q (K k)) i * V i j) := by
  unfold attention
  rfl

theorem multiAttention_output_linear (Q : Mat m d) (K : Mat n d) (V : Mat n d) (i : Fin m) (j : Fin d) :
  multiAttention Q K V i j =
    Finset.univ.sum (fun k => softmax (fun l => dot (Q i) (K l)) k * V k j) := by
  unfold multiAttention
  rfl

theorem softmax_nonneg (v : Vec d) (i : Fin d) :
  0 ≤ softmax v i := by
  have h_exp : 0 < Real.exp (v i) := Real.exp_pos (v i)
  have h_sum : 0 < Finset.univ.sum (fun j => Real.exp (v j)) := by
    apply Finset.sum_pos
    · intro j hj
      exact Real.exp_pos (v j)
    · exact ⟨i, Finset.mem_univ i⟩
  exact div_nonneg (le_of_lt h_exp) (le_of_lt h_sum)

theorem attention_weights_nonneg (q : Vec d) (K : Mat n d) (i : Fin n) :
  0 ≤ softmax (fun j => dot q (K j)) i := by
  let scores := fun j => dot q (K j)
  have h_nonneg := softmax_nonneg scores i
  exact h_nonneg

theorem multiAttention_weights_nonneg (Q : Mat m d) (K : Mat n d) (i : Fin m) (j : Fin n) :
  0 ≤ softmax (fun k => dot (Q i) (K k)) j := by
  let scores := fun k => dot (Q i) (K k)
  have h_nonneg := softmax_nonneg scores j
  exact h_nonneg

theorem multiAttention_row_weights_nonneg (Q : Mat m d) (K : Mat n d) (i : Fin m) (j : Fin n) :
  0 ≤ softmax (fun k => dot (Q i) (K k))  j := by
  let scores := fun k => dot (Q i) (K k)
  have h_nonneg := softmax_nonneg scores j
  exact h_nonneg
