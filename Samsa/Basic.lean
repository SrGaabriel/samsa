import Mathlib.Data.Real.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

def Vec (d : Nat) := Fin d → ℝ
def Mat (m n : Nat) := Matrix (Fin m) (Fin n) ℝ

noncomputable def softmax (v : Vec d) : Vec d :=
  let sum_exp := Finset.univ.sum (fun i => Real.exp (v i))
  let sm := fun i => Real.exp (v i) / sum_exp
  sm

theorem softmax_pos (v : Vec d) (i : Fin d) :
  0 < softmax v i := by
  have h_exp : 0 < Real.exp (v i) := Real.exp_pos (v i)
  have h_sum : 0 < Finset.univ.sum (fun j => Real.exp (v j)) := by
    apply Finset.sum_pos
    · intro j hj
      exact Real.exp_pos (v j)
    · exact ⟨i, Finset.mem_univ i⟩
  exact div_pos h_exp h_sum
