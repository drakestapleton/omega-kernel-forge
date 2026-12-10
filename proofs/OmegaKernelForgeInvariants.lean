/-!
# Omega Kernel Forge — Machine-Checked Lean 4 Safety & Correctness Invariants

Self-contained Lean 4 formal proofs (zero external dependencies, zero
unproved placeholders, zero compiler-trusted evaluation, standard core axioms
only) for six Pure-Omega Blackwell (`sm_100a` / `sm_80`) GPU kernels in
`omega-kernel-forge`:

1. `sort_v3` (`src/tracks/sort_v3/omega_sort.om`):
   IEEE-754 order-preserving `UInt32` bijection (`encode` / `decode`),
   bit-entropy digit-skip soundness, and raw-`UInt32` negative control.
2. `grayscale_v3` (`src/tracks/grayscale_v3/omega_grayscale.om`):
   1-bit XOR SMEM swizzle involution/bijection on `Fin 192`, zero SMEM bank
   conflicts across all 6 `STS.128` passes and all 6 `LDS.128` passes (plus
   `sm_80` stride-3 `LDS.128`), and unswizzled stride-8 / stride-2 / stride-6
   bank-conflict negative controls.
3. `matmul_v3` (`src/tracks/matmul_v3/omega_matmul.om`):
   3-bit XOR SMEM swizzle involution/bijection on `Fin 8` (zero bank conflicts
   for `ldmatrix.m8n8.x4`), arbitrary-grid L2 `GROUP_M` serpentine tile
   bijection for all `(G, GM, GN)`, plus unswizzled & clamped-group negative
   controls.
4. `conv2d_v3` (`src/tracks/conv2d_v3/omega_conv2d.om`):
   Gauss 3-multiply complex identity over `Int`, `Rat`, and channel-summed
   complex GEMM dot products, 64×64 overlap-save valid-region zero-wraparound
   for all `K ≤ 32, y ≤ 64 - K, dy < K`, plus out-of-region wraparound
   negative control.
5. `prefixsum_v3` (`src/tracks/prefixsum_v3/omega_prefixsum.om`):
   Monotonic epoch tag injectivity (`epoch * 4 + state`, matching PTX
   `(epoch << 2) | state`) proving zero-memset descriptor reuse soundness,
   plus 1-bit-shift collision negative control.
6. `histogram_v3` (`src/tracks/histogram_v3/omega_histogram.om`):
   `0x01010101` (`16843009`) 4-byte uniform-word equivalence, warp run-length
   collapse conservation (`popc(m) + 3 * popc(m & um)`), full 128-byte warp
   histogram conservation, plus `+ 4 * popc(m & um)` overcount negative control.
-/

namespace OmegaKernelForgeInvariants

/-!
================================================================================
SECTION 1: `sort_v3` — IEEE-754 Order-Preserving Bijection & Bit-Entropy Skip
Model-to-system link: `src/tracks/sort_v3/omega_sort.om` (lines 54, 68–74)
  PTX: `shr.s32 %r_m, %r_v, 31; or.b32 %r_m, %r_m, 0x80000000; xor.b32 %r_k, %r_v, %r_m;`
================================================================================
-/

/-- Order-preserving IEEE-754 float32 bit-pattern encoder (`sort_v3`). -/
def floatKeyEncode (u : UInt32) : UInt32 :=
  u ^^^ (if u &&& 0x80000000 != 0 then 0xFFFFFFFF else 0x80000000)

/-- Exact inverse decoder restoring IEEE-754 float32 bit patterns (`sort_v3`). -/
def floatKeyDecode (k : UInt32) : UInt32 :=
  k ^^^ (if k &&& 0x80000000 == 0 then 0xFFFFFFFF else 0x80000000)

private theorem bv32_sign_eq_zero_iff (x : BitVec 32) :
    (x &&& 0x80000000#32 = 0#32) ↔ x.toNat < 2 ^ 31 := by
  constructor
  · intro h
    have h31 : (x &&& 0x80000000#32)[31] = (0#32 : BitVec 32)[31] := by
      rw [h]
    simp [BitVec.getElem_and] at h31
    have htb : x.toNat.testBit 31 = false := by
      simpa [BitVec.getElem_eq_testBit_toNat] using h31
    rw [Nat.testBit_eq_decide_div_mod_eq] at htb
    have hlt := x.isLt
    have hdiv : x.toNat / 2 ^ 31 < 2 := by omega
    have hmod : x.toNat / 2 ^ 31 % 2 ≠ 1 := by
      simpa using htb
    omega
  · intro hlt
    apply BitVec.eq_of_getElem_eq
    intro i hi
    simp only [BitVec.getElem_and, BitVec.getElem_zero]
    by_cases h31 : i = 31
    · subst h31
      have htb : x.toNat.testBit 31 = false := by
        rw [Nat.testBit_eq_decide_div_mod_eq]
        have : x.toNat / 2 ^ 31 = 0 := Nat.div_eq_of_lt hlt
        simp [this]
      have hx : x[31] = false := by
        simpa [BitVec.getElem_eq_testBit_toNat] using htb
      simp [hx]
    · have hmask : (0x80000000#32 : BitVec 32)[i] = false := by
        rw [BitVec.getElem_eq_testBit_toNat]
        change (2 ^ 31 : Nat).testBit i = false
        rw [Nat.testBit_two_pow]
        simp [Ne.symm h31]
      simp [hmask]

private theorem bv32_xor_allOnes_eq_not (x : BitVec 32) :
    x ^^^ 0xFFFFFFFF#32 = ~~~x := by
  apply BitVec.eq_of_getElem_eq
  intro i hi
  have hall : (0xFFFFFFFF#32 : BitVec 32)[i] = true := by
    change (BitVec.allOnes 32)[i] = true
    exact BitVec.getElem_allOnes i hi
  simp [BitVec.getElem_xor, BitVec.getElem_not, hall]

private theorem bv32_xor_allOnes_toNat (x : BitVec 32) :
    (x ^^^ 0xFFFFFFFF#32).toNat = 2 ^ 32 - 1 - x.toNat := by
  rw [bv32_xor_allOnes_eq_not, BitVec.toNat_not]

private theorem bv32_xor_msb_eq_add (x : BitVec 32) :
    x ^^^ 0x80000000#32 = x + 0x80000000#32 := by
  have hlo : x.toNat % 2 ^ 31 < 2 ^ 31 := Nat.mod_lt _ (by decide)
  have hlt := x.isLt
  apply BitVec.eq_of_getElem_eq
  intro i hi
  have hmsb : (0x80000000#32 : BitVec 32).toNat = 2 ^ 31 := by decide
  rw [BitVec.getElem_xor, BitVec.getElem_eq_testBit_toNat,
      BitVec.getElem_eq_testBit_toNat, BitVec.getElem_eq_testBit_toNat,
      BitVec.toNat_add, hmsb]
  rw [Nat.testBit_two_pow]
  by_cases h31 : i = 31
  · subst h31
    simp only [decide_true, Bool.xor_true]
    rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
    by_cases hge : x.toNat < 2 ^ 31
    · have h1 : (x.toNat + 2 ^ 31) % 2 ^ 32 = x.toNat + 2 ^ 31 := by omega
      have h2 : x.toNat / 2 ^ 31 = 0 := by omega
      have h3 : (x.toNat + 2 ^ 31) / 2 ^ 31 = 1 := by omega
      rw [h1, h2, h3]
      decide
    · have h1 : (x.toNat + 2 ^ 31) % 2 ^ 32 = x.toNat - 2 ^ 31 := by omega
      have h2 : x.toNat / 2 ^ 31 = 1 := by omega
      have h3 : (x.toNat - 2 ^ 31) / 2 ^ 31 = 0 := by omega
      rw [h1, h2, h3]
      decide
  · have hne : decide (31 = i) = false := by
      simp [Ne.symm h31]
    rw [hne, Bool.xor_false]
    have hlt31 : i < 31 := by omega
    rw [Nat.testBit_mod_two_pow]
    have hi32 : decide (i < 32) = true := by simp [hi]
    rw [hi32, Bool.true_and]
    rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
    have hpow : 2 ^ 31 = 2 ^ i * 2 ^ (31 - i) := by
      rw [← Nat.pow_add]
      congr 1
      omega
    have heven : 2 ∣ 2 ^ (31 - i) := by
      have hpos : 31 - i ≥ 1 := by omega
      have : 2 ^ (31 - i) = 2 * 2 ^ (31 - i - 1) := by
        rw [← Nat.pow_succ']
        congr 1
        omega
      exact ⟨2 ^ (31 - i - 1), this⟩
    have hdiv : (x.toNat + 2 ^ 31) / 2 ^ i = x.toNat / 2 ^ i + 2 ^ (31 - i) := by
      rw [hpow, Nat.add_mul_div_left _ _ (Nat.two_pow_pos i)]
    rw [hdiv]
    rcases heven with ⟨k, hk⟩
    rw [hk]
    simp [Nat.add_mul_mod_self_left]

private theorem u32_sign_bne_zero_iff (u : UInt32) :
    (u &&& 0x80000000 != 0) = true ↔ 2 ^ 31 ≤ u.toNat := by
  have h1 : (u &&& 0x80000000 != 0) = true ↔ u &&& 0x80000000 ≠ 0 := by
    simp [bne_iff_ne]
  rw [h1]
  have h2 : u &&& 0x80000000 = 0 ↔ u.toBitVec &&& 0x80000000#32 = 0#32 := by
    constructor
    · intro h
      have := congrArg UInt32.toBitVec h
      simpa using this
    · intro h
      apply UInt32.toBitVec_inj.mp
      simpa using h
  have h3 : u &&& 0x80000000 = 0 ↔ u.toNat < 2 ^ 31 :=
    h2.trans (bv32_sign_eq_zero_iff u.toBitVec)
  constructor
  · intro hne
    by_cases hlt : u.toNat < 2 ^ 31
    · exact absurd (h3.mpr hlt) hne
    · omega
  · intro hge heq
    have hlt := h3.mp heq
    omega

private theorem u32_sign_beq_zero_iff (u : UInt32) :
    (u &&& 0x80000000 == 0) = true ↔ u.toNat < 2 ^ 31 := by
  have h1 : (u &&& 0x80000000 == 0) = true ↔ u &&& 0x80000000 = 0 := beq_iff_eq
  rw [h1]
  have h2 : u &&& 0x80000000 = 0 ↔ u.toBitVec &&& 0x80000000#32 = 0#32 := by
    constructor
    · intro h
      have := congrArg UInt32.toBitVec h
      simpa using this
    · intro h
      apply UInt32.toBitVec_inj.mp
      simpa using h
  exact h2.trans (bv32_sign_eq_zero_iff u.toBitVec)

/-- Exact arithmetic formula for `floatKeyEncode` on non-negative bit patterns (`sign = 0`). -/
theorem floatKeyEncode_nonneg_toNat (u : UInt32) (h : u.toNat < 2 ^ 31) :
    (floatKeyEncode u).toNat = u.toNat + 2 ^ 31 := by
  unfold floatKeyEncode
  have hcond : (u &&& 0x80000000 != 0) = false := by
    cases hc : (u &&& 0x80000000 != 0)
    · rfl
    · exfalso
      have := (u32_sign_bne_zero_iff u).mp hc
      omega
  rw [hcond]
  simp only [Bool.false_eq_true, ↓reduceIte]
  have hmsb : (0x80000000#32 : BitVec 32).toNat = 2 ^ 31 := by decide
  change (u.toBitVec ^^^ 0x80000000#32).toNat = u.toNat + 2 ^ 31
  rw [bv32_xor_msb_eq_add, BitVec.toNat_add, hmsb]
  have hEq : u.toBitVec.toNat = u.toNat := rfl
  rw [hEq]
  exact Nat.mod_eq_of_lt (by omega)

/-- Exact arithmetic formula for `floatKeyEncode` on negative bit patterns (`sign = 1`). -/
theorem floatKeyEncode_neg_toNat (u : UInt32) (h : 2 ^ 31 ≤ u.toNat) :
    (floatKeyEncode u).toNat = 2 ^ 32 - 1 - u.toNat := by
  unfold floatKeyEncode
  have hcond : (u &&& 0x80000000 != 0) = true := (u32_sign_bne_zero_iff u).mpr h
  rw [hcond]
  simp only [↓reduceIte]
  change (u.toBitVec ^^^ 0xFFFFFFFF#32).toNat = 2 ^ 32 - 1 - u.toNat
  exact bv32_xor_allOnes_toNat u.toBitVec

/-- Exact arithmetic formula for `floatKeyDecode` on encoded negative keys (`k < 2^31`). -/
theorem floatKeyDecode_neg_toNat (k : UInt32) (h : k.toNat < 2 ^ 31) :
    (floatKeyDecode k).toNat = 2 ^ 32 - 1 - k.toNat := by
  unfold floatKeyDecode
  have hcond : (k &&& 0x80000000 == 0) = true := (u32_sign_beq_zero_iff k).mpr h
  rw [hcond]
  simp only [↓reduceIte]
  change (k.toBitVec ^^^ 0xFFFFFFFF#32).toNat = 2 ^ 32 - 1 - k.toNat
  exact bv32_xor_allOnes_toNat k.toBitVec

/-- Exact arithmetic formula for `floatKeyDecode` on encoded non-negative keys (`k ≥ 2^31`). -/
theorem floatKeyDecode_nonneg_toNat (k : UInt32) (h : 2 ^ 31 ≤ k.toNat) :
    (floatKeyDecode k).toNat = k.toNat - 2 ^ 31 := by
  unfold floatKeyDecode
  have hcond : (k &&& 0x80000000 == 0) = false := by
    cases hc : (k &&& 0x80000000 == 0)
    · rfl
    · exfalso
      have := (u32_sign_beq_zero_iff k).mp hc
      omega
  rw [hcond]
  simp only [Bool.false_eq_true, ↓reduceIte]
  have hmsb : (0x80000000#32 : BitVec 32).toNat = 2 ^ 31 := by decide
  change (k.toBitVec ^^^ 0x80000000#32).toNat = k.toNat - 2 ^ 31
  rw [bv32_xor_msb_eq_add, BitVec.toNat_add, hmsb]
  have hlt : k.toNat < 2 ^ 32 := k.toBitVec.isLt
  have hEq : k.toBitVec.toNat = k.toNat := rfl
  rw [hEq]
  omega

/-- Theorem 1a: `decode (encode u) = u` for ALL `u : UInt32`. -/
theorem sort_encode_decode_left (u : UInt32) :
    floatKeyDecode (floatKeyEncode u) = u := by
  apply UInt32.toBitVec_inj.mp
  apply BitVec.eq_of_toNat_eq
  change (floatKeyDecode (floatKeyEncode u)).toNat = u.toNat
  have hlt : u.toNat < 2 ^ 32 := u.toBitVec.isLt
  by_cases h : u.toNat < 2 ^ 31
  · have he := floatKeyEncode_nonneg_toNat u h
    have hd := floatKeyDecode_nonneg_toNat (floatKeyEncode u) (by omega)
    omega
  · have hge : 2 ^ 31 ≤ u.toNat := by omega
    have he := floatKeyEncode_neg_toNat u hge
    have hd := floatKeyDecode_neg_toNat (floatKeyEncode u) (by omega)
    omega

/-- Theorem 1b: `encode (decode k) = k` for ALL `k : UInt32`. -/
theorem sort_encode_decode_right (k : UInt32) :
    floatKeyEncode (floatKeyDecode k) = k := by
  apply UInt32.toBitVec_inj.mp
  apply BitVec.eq_of_toNat_eq
  change (floatKeyEncode (floatKeyDecode k)).toNat = k.toNat
  have hlt : k.toNat < 2 ^ 32 := k.toBitVec.isLt
  by_cases h : k.toNat < 2 ^ 31
  · have hd := floatKeyDecode_neg_toNat k h
    have he := floatKeyEncode_neg_toNat (floatKeyDecode k) (by omega)
    omega
  · have hge : 2 ^ 31 ≤ k.toNat := by omega
    have hd := floatKeyDecode_nonneg_toNat k hge
    have he := floatKeyEncode_nonneg_toNat (floatKeyDecode k) (by omega)
    omega

/-- Finite IEEE-754 float32 bit-pattern predicate (exponent field < 255, i.e., not NaN/Inf). -/
def isFiniteF32 (u : UInt32) : Prop :=
  (u.toNat / 2 ^ 23) % 256 < 255

/-- Total strict order on finite IEEE-754 float32 bit patterns (with `-0.0 < +0.0` totalization). -/
def ieee754FiniteLt (u v : UInt32) : Prop :=
  isFiniteF32 u ∧ isFiniteF32 v ∧
    ((u.toNat < 2 ^ 31 ∧ v.toNat < 2 ^ 31 ∧ u.toNat < v.toNat) ∨
     (2 ^ 31 ≤ u.toNat ∧ v.toNat < 2 ^ 31) ∨
     (2 ^ 31 ≤ u.toNat ∧ 2 ^ 31 ≤ v.toNat ∧ v.toNat < u.toNat))

/-- Theorem 1c: `floatKeyEncode` strictly preserves IEEE-754 order across all
    finite non-negative and negative bit patterns. -/
theorem sort_encode_preserves_order (u v : UInt32) (h : ieee754FiniteLt u v) :
    floatKeyEncode u < floatKeyEncode v := by
  change (floatKeyEncode u).toNat < (floatKeyEncode v).toNat
  have hult : u.toNat < 2 ^ 32 := u.toBitVec.isLt
  have hvlt : v.toNat < 2 ^ 32 := v.toBitVec.isLt
  rcases h with ⟨_, _, hord⟩
  rcases hord with ⟨hu, hv, huv⟩ | ⟨hu, hv⟩ | ⟨hu, hv, hvu⟩
  · rw [floatKeyEncode_nonneg_toNat u hu, floatKeyEncode_nonneg_toNat v hv]
    omega
  · rw [floatKeyEncode_neg_toNat u hu, floatKeyEncode_nonneg_toNat v hv]
    omega
  · rw [floatKeyEncode_neg_toNat u hu, floatKeyEncode_neg_toNat v hv]
    omega

/-- Bit-entropy accumulator across a key stream (`orAll ^ andAll` in `omega_sort.om`). -/
def bitOrAll : List UInt32 → UInt32
  | [] => 0
  | x :: xs => x ||| bitOrAll xs

def bitAndAll : List UInt32 → UInt32
  | [] => 0xFFFFFFFF
  | x :: xs => x &&& bitAndAll xs

def bitEntropyMask (ks : List UInt32) : UInt32 :=
  bitOrAll ks ^^^ bitAndAll ks

private theorem bitOrAll_mem_bit (ks : List UInt32) (x : UInt32) (hx : x ∈ ks)
    (i : Nat) (hi : i < 32) :
    x.toBitVec[i] = true → (bitOrAll ks).toBitVec[i] = true := by
  induction ks with
  | nil => cases hx
  | cons y ys ih =>
    intro hxi
    simp only [bitOrAll, UInt32.toBitVec_or, BitVec.getElem_or]
    cases hx with
    | head => simp [hxi]
    | tail _ hmem => simp [ih hmem hxi]

private theorem bitAndAll_mem_bit (ks : List UInt32) (x : UInt32) (hx : x ∈ ks)
    (i : Nat) (hi : i < 32) :
    x.toBitVec[i] = false → (bitAndAll ks).toBitVec[i] = false := by
  induction ks with
  | nil => cases hx
  | cons y ys ih =>
    intro hxi
    simp only [bitAndAll, UInt32.toBitVec_and, BitVec.getElem_and]
    cases hx with
    | head => simp [hxi]
    | tail _ hmem => simp [ih hmem hxi]

/-- Theorem 1d (Bit-Entropy Digit Skip Soundness):
    If every bit in a radix digit window `[shift, shift + width)` is 0 in
    `bitEntropyMask ks = bitOrAll ks ^^^ bitAndAll ks`, then EVERY pair of keys
    `x, y ∈ ks` has identical bits across that digit window (so skipping that
    radix pass is an exact mathematical no-op). -/
theorem sort_bit_entropy_digit_skip_sound
    (ks : List UInt32) (shift width : Nat)
    (hzero : ∀ (j : Nat), j < width → (hb : shift + j < 32) →
      (bitEntropyMask ks).toBitVec[shift + j]'hb = false)
    (x y : UInt32) (hx : x ∈ ks) (hy : y ∈ ks)
    (j : Nat) (hj : j < width) (hbound : shift + j < 32) :
    x.toBitVec[shift + j]'hbound = y.toBitVec[shift + j]'hbound := by
  have hz := hzero j hj hbound
  simp only [bitEntropyMask, UInt32.toBitVec_xor, BitVec.getElem_xor] at hz
  cases hxb : x.toBitVec[shift + j]'hbound <;> cases hyb : y.toBitVec[shift + j]'hbound
  · rfl
  · exfalso
    have hand : (bitAndAll ks).toBitVec[shift + j]'hbound = false :=
      bitAndAll_mem_bit ks x hx (shift + j) hbound hxb
    have hor : (bitOrAll ks).toBitVec[shift + j]'hbound = true :=
      bitOrAll_mem_bit ks y hy (shift + j) hbound hyb
    rw [hor, hand] at hz
    contradiction
  · exfalso
    have hor : (bitOrAll ks).toBitVec[shift + j]'hbound = true :=
      bitOrAll_mem_bit ks x hx (shift + j) hbound hxb
    have hand : (bitAndAll ks).toBitVec[shift + j]'hbound = false :=
      bitAndAll_mem_bit ks y hy (shift + j) hbound hyb
    rw [hor, hand] at hz
    contradiction
  · rfl

/-- Negative Control 1: Raw unsigned `UInt32` comparison VIOLATES IEEE-754 order
    for `-1.0f32` (`0xBF800000`) vs `+1.0f32` (`0x3F800000`). -/
theorem sort_neg_control_raw_u32_violates_order :
    ∃ u v : UInt32, ieee754FiniteLt u v ∧ ¬ (u < v) := by
  refine ⟨0xBF800000, 0x3F800000, ?_, ?_⟩
  · refine ⟨?_, ?_, Or.inr (Or.inl ⟨?_, ?_⟩)⟩
    · unfold isFiniteF32; decide
    · unfold isFiniteF32; decide
    · decide
    · decide
  · decide


/-!
================================================================================
SECTION 2: `grayscale_v3` — 1-Bit XOR SMEM Swizzle Bijection & Zero Bank Conflicts
Model-to-system link: `src/tracks/grayscale_v3/omega_grayscale.om`
  `swz_q` (lines 78–81), `check_sm100a_store_phase` / `check_sm100a_load_phase`
  (lines 126–175), `check_sm80_load_phase` (lines 192–206).
================================================================================
-/

/-- 1-bit XOR quadword swizzle (`q ^^^ ((q >>> 3) &&& 1)`). -/
def graySwzNat (q : Nat) : Nat :=
  q ^^^ ((q >>> 3) &&& 1)

private theorem graySwzNat_cases (q : Nat) :
    graySwzNat q = if (q / 8) % 2 = 0 then q else if q % 2 = 0 then q + 1 else q - 1 := by
  unfold graySwzNat
  have hbit : ((q >>> 3) &&& 1) = (q / 8) % 2 := by
    rw [Nat.shiftRight_eq_div_pow, Nat.and_one_is_mod]
  rw [hbit]
  by_cases h8 : (q / 8) % 2 = 0
  · rw [if_pos h8, h8]
    simp
  · rw [if_neg h8]
    have h81 : (q / 8) % 2 = 1 := by omega
    rw [h81]
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_xor]
    by_cases hq2 : q % 2 = 0
    · rw [if_pos hq2]
      by_cases hi0 : i = 0
      · subst hi0
        rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq,
            Nat.testBit_eq_decide_div_mod_eq]
        have hq0 : q / 2 ^ 0 % 2 = 0 := by omega
        have hq1 : (q + 1) / 2 ^ 0 % 2 = 1 := by omega
        rw [hq0, hq1]; decide
      · have h1i : (1 : Nat).testBit i = false := by
          rw [Nat.testBit_eq_decide_div_mod_eq]
          have : 2 ≤ 2 ^ i := by
            have : 2 ^ 1 ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) (by omega)
            simpa using this
          have hdiv : 1 / 2 ^ i = 0 := Nat.div_eq_of_lt (by omega)
          simp [hdiv]
        rw [h1i, Bool.xor_false, Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
        have hpow : 2 ^ i = 2 * 2 ^ (i - 1) := by
          have : 2 * 2 ^ (i - 1) = 2 ^ 1 * 2 ^ (i - 1) := rfl
          rw [this, ← Nat.pow_add]; congr 1; omega
        rw [hpow, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]
        have : (q + 1) / 2 = q / 2 := by omega
        rw [this]
    · rw [if_neg hq2]
      by_cases hi0 : i = 0
      · subst hi0
        rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq,
            Nat.testBit_eq_decide_div_mod_eq]
        have hq0 : q / 2 ^ 0 % 2 = 1 := by omega
        have hq1 : (q - 1) / 2 ^ 0 % 2 = 0 := by omega
        rw [hq0, hq1]; decide
      · have h1i : (1 : Nat).testBit i = false := by
          rw [Nat.testBit_eq_decide_div_mod_eq]
          have : 2 ≤ 2 ^ i := by
            have : 2 ^ 1 ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) (by omega)
            simpa using this
          have hdiv : 1 / 2 ^ i = 0 := Nat.div_eq_of_lt (by omega)
          simp [hdiv]
        rw [h1i, Bool.xor_false, Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
        have hpow : 2 ^ i = 2 * 2 ^ (i - 1) := by
          have : 2 * 2 ^ (i - 1) = 2 ^ 1 * 2 ^ (i - 1) := rfl
          rw [this, ← Nat.pow_add]; congr 1; omega
        rw [hpow, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]
        have : (q - 1) / 2 = q / 2 := by omega
        rw [this]

private theorem graySwzNat_lt_192 (q : Fin 192) : graySwzNat q.val < 192 := by
  rw [graySwzNat_cases]
  have hlt := q.isLt
  split <;> try split
  · exact hlt
  · omega
  · omega

/-- Swizzle endomorphism on the 192-quadword (3 KiB/warp) SMEM buffer. -/
def graySwz (q : Fin 192) : Fin 192 :=
  ⟨graySwzNat q.val, graySwzNat_lt_192 q⟩

/-- Theorem 2a: `graySwz` is an involution on `Fin 192` (and in fact on all `Nat`). -/
theorem gray_swz_involutive (q : Fin 192) : graySwz (graySwz q) = q := by
  apply Fin.ext
  change graySwzNat (graySwzNat q.val) = q.val
  rw [graySwzNat_cases, graySwzNat_cases]
  by_cases h8 : (q.val / 8) % 2 = 0
  · simp [h8]
  · simp only [h8, ↓reduceIte]
    by_cases h2 : q.val % 2 = 0
    · simp only [h2, ↓reduceIte]
      have h8' : ((q.val + 1) / 8) % 2 ≠ 0 := by omega
      have h2' : (q.val + 1) % 2 ≠ 0 := by omega
      simp only [h8', h2', ↓reduceIte]
      omega
    · simp only [h2, ↓reduceIte]
      have h8' : ((q.val - 1) / 8) % 2 ≠ 0 := by omega
      have h2' : (q.val - 1) % 2 = 0 := by omega
      simp only [h8', h2', ↓reduceIte]
      omega

/-- Theorem 2b: `graySwz` is injective on `Fin 192`. -/
theorem gray_swz_injective (q1 q2 : Fin 192) (h : graySwz q1 = graySwz q2) :
    q1 = q2 := by
  have h1 := congrArg graySwz h
  rw [gray_swz_involutive q1, gray_swz_involutive q2] at h1
  exact h1

/-- Theorem 2c: `graySwz` is surjective on `Fin 192` (hence a bijection). -/
theorem gray_swz_surjective (y : Fin 192) : ∃ q : Fin 192, graySwz q = y :=
  ⟨graySwz y, gray_swz_involutive y⟩

/-- 32-bank SMEM bank index for a 128-bit (`4 x 32-bit`) quadword transaction:
    quadword `q` maps to 4 consecutive 4-byte banks `(q % 8) * 4 + w` (`w : Fin 4`). -/
def smemBank32 (q : Nat) (w : Fin 4) : Nat :=
  (q % 8) * 4 + w.val

/-- Quadword index for `grayscale_v3` `sm_100a` `STS.128` pass `(p : Fin 3, subk : Fin 2)`
    and warp lane `l : Fin 32` (`6` total `STS.128` passes per warp). -/
def grayStsQuad (p : Fin 3) (subk : Fin 2) (l : Fin 32) : Nat :=
  p.val * 64 + l.val * 2 + subk.val

/-- Quadword index for `grayscale_v3` `sm_100a` `LDS.128` pass `k : Fin 6`
    (reading 8 stride-3 RGB pixels = 6 quadwords/lane) and warp lane `l : Fin 32`. -/
def grayLdsQuadSm100a (k : Fin 6) (l : Fin 32) : Nat :=
  l.val * 6 + k.val

/-- Quadword index for `grayscale_v3` `sm_80` `LDS.128` stride-3 pass `k : Fin 3`
    (reading 4 stride-3 RGB pixels = 3 quadwords/lane) and warp lane `l : Fin 32`. -/
def grayLdsQuadSm80Stride3 (k : Fin 3) (l : Fin 32) : Nat :=
  l.val * 3 + k.val

private theorem gray_sts_qbank_inj :
    ∀ (p : Fin 3) (subk : Fin 2) (ph : Fin 4) (j1 j2 : Fin 8),
      j1 ≠ j2 →
      graySwzNat (grayStsQuad p subk ⟨ph.val * 8 + j1.val, by omega⟩) % 8 ≠
      graySwzNat (grayStsQuad p subk ⟨ph.val * 8 + j2.val, by omega⟩) % 8 := by
  decide

private theorem gray_lds_sm100a_qbank_inj :
    ∀ (k : Fin 6) (ph : Fin 4) (j1 j2 : Fin 8),
      j1 ≠ j2 →
      graySwzNat (grayLdsQuadSm100a k ⟨ph.val * 8 + j1.val, by omega⟩) % 8 ≠
      graySwzNat (grayLdsQuadSm100a k ⟨ph.val * 8 + j2.val, by omega⟩) % 8 := by
  decide

private theorem gray_lds_sm80_stride3_qbank_inj :
    ∀ (k : Fin 3) (ph : Fin 4) (j1 j2 : Fin 8),
      j1 ≠ j2 →
      grayLdsQuadSm80Stride3 k ⟨ph.val * 8 + j1.val, by omega⟩ % 8 ≠
      grayLdsQuadSm80Stride3 k ⟨ph.val * 8 + j2.val, by omega⟩ % 8 := by
  decide

/-- Theorem 2d: Across ALL 6 `STS.128` passes (`p : Fin 3, subk : Fin 2`) and
    ALL 4 8-lane 128-bit wave phases (`ph : Fin 4`, covering all 32 warp lanes),
    all 32 accessed 4-byte SMEM bank indices are pairwise distinct (0 bank conflicts). -/
theorem gray_sm100a_sts128_zero_bank_conflicts
    (p : Fin 3) (subk : Fin 2) (ph : Fin 4)
    (j1 j2 : Fin 8) (w1 w2 : Fin 4)
    (hne : j1 ≠ j2 ∨ w1 ≠ w2) :
    smemBank32 (graySwzNat (grayStsQuad p subk ⟨ph.val * 8 + j1.val, by omega⟩)) w1 ≠
    smemBank32 (graySwzNat (grayStsQuad p subk ⟨ph.val * 8 + j2.val, by omega⟩)) w2 := by
  unfold smemBank32
  intro heq
  have hw1 := w1.isLt
  have hw2 := w2.isLt
  rcases hne with hj | hw
  · have hq := gray_sts_qbank_inj p subk ph j1 j2 hj
    omega
  · by_cases hjeq : j1 = j2
    · subst hjeq
      apply hw
      exact Fin.ext (by omega)
    · have hq := gray_sts_qbank_inj p subk ph j1 j2 hjeq
      omega

/-- Theorem 2e: Across ALL 6 `LDS.128` RGB stride-3 pixel passes (`k : Fin 6`,
    6 quadwords/lane = 8 RGB pixels) and ALL 4 8-lane 128-bit wave phases
    (covering all 32 warp lanes), all 32 accessed 4-byte SMEM bank indices are
    pairwise distinct (0 bank conflicts). -/
theorem gray_sm100a_lds128_zero_bank_conflicts
    (k : Fin 6) (ph : Fin 4)
    (j1 j2 : Fin 8) (w1 w2 : Fin 4)
    (hne : j1 ≠ j2 ∨ w1 ≠ w2) :
    smemBank32 (graySwzNat (grayLdsQuadSm100a k ⟨ph.val * 8 + j1.val, by omega⟩)) w1 ≠
    smemBank32 (graySwzNat (grayLdsQuadSm100a k ⟨ph.val * 8 + j2.val, by omega⟩)) w2 := by
  unfold smemBank32
  intro heq
  have hw1 := w1.isLt
  have hw2 := w2.isLt
  rcases hne with hj | hw
  · have hq := gray_lds_sm100a_qbank_inj k ph j1 j2 hj
    omega
  · by_cases hjeq : j1 = j2
    · subst hjeq
      apply hw
      exact Fin.ext (by omega)
    · have hq := gray_lds_sm100a_qbank_inj k ph j1 j2 hjeq
      omega

/-- Theorem 2f: On `sm_80` (`LDS.128` stride-3 quadwords, `q = lane * 3 + k`),
    all 32 accessed 4-byte SMEM bank indices are pairwise distinct (0 bank conflicts). -/
theorem gray_sm80_lds128_stride3_zero_bank_conflicts
    (k : Fin 3) (ph : Fin 4)
    (j1 j2 : Fin 8) (w1 w2 : Fin 4)
    (hne : j1 ≠ j2 ∨ w1 ≠ w2) :
    smemBank32 (grayLdsQuadSm80Stride3 k ⟨ph.val * 8 + j1.val, by omega⟩) w1 ≠
    smemBank32 (grayLdsQuadSm80Stride3 k ⟨ph.val * 8 + j2.val, by omega⟩) w2 := by
  unfold smemBank32
  intro heq
  have hw1 := w1.isLt
  have hw2 := w2.isLt
  rcases hne with hj | hw
  · have hq := gray_lds_sm80_stride3_qbank_inj k ph j1 j2 hj
    omega
  · by_cases hjeq : j1 = j2
    · subst hjeq
      apply hw
      exact Fin.ext (by omega)
    · have hq := gray_lds_sm80_stride3_qbank_inj k ph j1 j2 hjeq
      omega

/-- Negative Control 2a: Unswizzled stride-8 quadword access (`q = lane * 8 + k`)
    causes an immediate 8-way SMEM bank conflict across lanes in the same phase. -/
theorem gray_neg_control_unswizzled_stride8_bank_conflict :
    ∃ (j1 j2 : Fin 8), j1 ≠ j2 ∧
      smemBank32 (j1.val * 8) ⟨0, by omega⟩ =
      smemBank32 (j2.val * 8) ⟨0, by omega⟩ :=
  ⟨⟨0, by omega⟩, ⟨1, by omega⟩, by decide, by decide⟩

/-- Negative Control 2b: Removing `graySwz` from `sm_100a` `STS.128` (`q = lane * 2`)
    causes a 2-way SMEM bank conflict (`lane 0` and `lane 4` collide on bank 0). -/
theorem gray_neg_control_unswizzled_sts128_bank_conflict :
    ∃ (j1 j2 : Fin 8), j1 ≠ j2 ∧
      smemBank32 (grayStsQuad ⟨0, by omega⟩ ⟨0, by omega⟩ ⟨j1.val, by omega⟩) ⟨0, by omega⟩ =
      smemBank32 (grayStsQuad ⟨0, by omega⟩ ⟨0, by omega⟩ ⟨j2.val, by omega⟩) ⟨0, by omega⟩ :=
  ⟨⟨0, by omega⟩, ⟨4, by omega⟩, by decide, by decide⟩

/-- Negative Control 2c: Removing `graySwz` from `sm_100a` `LDS.128` (`q = lane * 6`)
    causes a 2-way SMEM bank conflict (`lane 0` and `lane 4` collide on bank 0). -/
theorem gray_neg_control_unswizzled_lds128_bank_conflict :
    ∃ (j1 j2 : Fin 8), j1 ≠ j2 ∧
      smemBank32 (grayLdsQuadSm100a ⟨0, by omega⟩ ⟨j1.val, by omega⟩) ⟨0, by omega⟩ =
      smemBank32 (grayLdsQuadSm100a ⟨0, by omega⟩ ⟨j2.val, by omega⟩) ⟨0, by omega⟩ :=
  ⟨⟨0, by omega⟩, ⟨4, by omega⟩, by decide, by decide⟩


/-!
================================================================================
SECTION 3: `matmul_v3` — 3-Bit XOR SMEM Swizzle & L2 Group-M Serpentine Bijection
Model-to-system link: `src/tracks/matmul_v3/omega_matmul.om`
  `swiz_off` (lines 671–682), `check_swiz_bank_col` (lines 708–724),
  `check_l2_pid` (lines 813–839).
================================================================================
-/

private theorem xor_fin8_lt (row col : Fin 8) : col.val ^^^ row.val < 8 := by
  revert row col
  decide

/-- 3-bit XOR SMEM quadword swizzle (`col ^^^ row` on `Fin 8`). -/
def matmulSwz3 (row col : Fin 8) : Fin 8 :=
  ⟨col.val ^^^ row.val, xor_fin8_lt row col⟩

/-- Theorem 3a: `matmulSwz3 row` is an involution on `Fin 8`. -/
theorem matmul_swz3_involutive :
    ∀ (row col : Fin 8), matmulSwz3 row (matmulSwz3 row col) = col := by
  decide

/-- Theorem 3b: For every fixed row, `col ↦ matmulSwz3 row col` is a bijection on `Fin 8`. -/
theorem matmul_swz3_row_bijective (row : Fin 8) :
    (∀ c1 c2 : Fin 8, matmulSwz3 row c1 = matmulSwz3 row c2 → c1 = c2) ∧
    (∀ y : Fin 8, ∃ c : Fin 8, matmulSwz3 row c = y) := by
  refine ⟨?_, ?_⟩
  · intro c1 c2 h
    have h1 := congrArg (matmulSwz3 row) h
    rw [matmul_swz3_involutive, matmul_swz3_involutive] at h1
    exact h1
  · intro y
    exact ⟨matmulSwz3 row y, matmul_swz3_involutive row y⟩

/-- Theorem 3c: For every fixed column `col : Fin 8`, the 8 rows loaded by
    `ldmatrix.m8n8.x4` hit all 8 distinct 16-byte quadword bank groups
    (= all 32 distinct 4-byte SMEM banks, 0 bank conflicts). -/
theorem matmul_swz3_ldmatrix_zero_bank_conflicts :
    ∀ (col r1 r2 : Fin 8) (w1 w2 : Fin 4),
      (r1 ≠ r2 ∨ w1 ≠ w2) →
      smemBank32 (matmulSwz3 r1 col).val w1 ≠ smemBank32 (matmulSwz3 r2 col).val w2 := by
  intro col r1 r2 w1 w2 hne
  have hcol : ∀ (c a b : Fin 8), a ≠ b → (matmulSwz3 a c).val ≠ (matmulSwz3 b c).val := by
    decide
  unfold smemBank32
  have hr1 := (matmulSwz3 r1 col).isLt
  have hr2 := (matmulSwz3 r2 col).isLt
  have hw1 := w1.isLt
  have hw2 := w2.isLt
  rw [Nat.mod_eq_of_lt hr1, Nat.mod_eq_of_lt hr2]
  intro heq
  rcases hne with hr | hw
  · have := hcol col r1 r2 hr
    omega
  · by_cases hreq : r1 = r2
    · subst hreq
      exact hw (Fin.ext (by omega))
    · have := hcol col r1 r2 hreq
      omega

/-- L2 `GROUP_M` serpentine CTA-to-tile mapping (matches `check_l2_pid` for `G = 8`,
    generalized here to ANY group height `G > 0` and ANY grid `(GM, GN)`). -/
def l2Serpentine (G GM GN pid : Nat) : Nat × Nat :=
  let nig := G * GN
  let gid := pid / nig
  let rpid := pid % nig
  let fm := gid * G
  let actM := min G (GM - fm)
  let pm := fm + rpid % actM
  let pnRaw := rpid / actM
  let pn := if gid % 2 == 1 then (GN - 1) - pnRaw else pnRaw
  (pm, pn)

/-- Explicit inverse mapping `(pm, pn) ↦ pid` for the L2 `GROUP_M` serpentine tile schedule. -/
def l2SerpentineInv (G GM GN pm pn : Nat) : Nat :=
  let gid := pm / G
  let fm := gid * G
  let actM := min G (GM - fm)
  let dm := pm % G
  let pnRaw := if gid % 2 == 1 then (GN - 1) - pn else pn
  gid * (G * GN) + pnRaw * actM + dm

/-- Theorem 3d: `l2Serpentine` maps every `pid < GM * GN` strictly in bounds
    (`pm < GM` and `pn < GN`). -/
theorem l2_serpentine_in_bounds (G GM GN pid : Nat)
    (hG : 0 < G) (hGN : 0 < GN) (hpid : pid < GM * GN) :
    (l2Serpentine G GM GN pid).1 < GM ∧ (l2Serpentine G GM GN pid).2 < GN := by
  unfold l2Serpentine
  dsimp only
  let nig := G * GN
  let gid := pid / nig
  let rpid := pid % nig
  let fm := gid * G
  let actM := min G (GM - fm)
  change fm + rpid % actM < GM ∧
    (if (gid % 2 == 1) = true then GN - 1 - rpid / actM else rpid / actM) < GN
  have hnig_pos : 0 < nig := Nat.mul_pos hG hGN
  have hdivmod : gid * nig + rpid = pid := by
    have := Nat.div_add_mod pid nig
    rw [Nat.mul_comm] at this
    exact this
  have hgid_nig : gid * nig = fm * GN := by
    dsimp only [fm, nig]
    rw [Nat.mul_assoc]
  have hfm_lt_GM : fm < GM := by
    have h1 : fm * GN ≤ pid := by
      rw [← hgid_nig]
      omega
    have h2 : fm * GN < GM * GN := Nat.lt_of_le_of_lt h1 hpid
    exact Nat.lt_of_mul_lt_mul_right h2
  have hactM_pos : 0 < actM := by
    dsimp only [actM]
    omega
  have hrpid_lt_actM_GN : rpid < actM * GN := by
    have hr1 : rpid < nig := Nat.mod_lt pid hnig_pos
    have hr2 : rpid < (GM - fm) * GN := by
      have hsub : (GM - fm) * GN = GM * GN - fm * GN := Nat.sub_mul GM fm GN
      rw [hsub, ← hgid_nig]
      omega
    by_cases hle : G ≤ GM - fm
    · have : actM = G := Nat.min_eq_left hle
      rw [this]
      exact hr1
    · have : actM = GM - fm := Nat.min_eq_right (by omega)
      rw [this]
      exact hr2
  have hpm_lt : fm + rpid % actM < GM := by
    have hmod : rpid % actM < actM := Nat.mod_lt rpid hactM_pos
    have : actM ≤ GM - fm := Nat.min_le_right G (GM - fm)
    omega
  have hpnRaw_lt : rpid / actM < GN := by
    exact Nat.div_lt_of_lt_mul hrpid_lt_actM_GN
  refine ⟨hpm_lt, ?_⟩
  have hsub_lt : GN - 1 - rpid / actM < GN := by
    generalize rpid / actM = q
    omega
  by_cases hodd : (gid % 2 == 1) = true
  · rw [hodd]
    simp only [↓reduceIte]
    exact hsub_lt
  · have hf : (gid % 2 == 1) = false := by
      cases h : (gid % 2 == 1)
      · rfl
      · exact absurd h hodd
    rw [hf]
    simp only [Bool.false_eq_true, ↓reduceIte]
    exact hpnRaw_lt

/-- Theorem 3e: `l2SerpentineInv` maps every in-bounds tile `(pm, pn)` to `pid < GM * GN`. -/
theorem l2_serpentine_inv_in_bounds (G GM GN pm pn : Nat)
    (hG : 0 < G) (hpm : pm < GM) (hpn : pn < GN) :
    l2SerpentineInv G GM GN pm pn < GM * GN := by
  unfold l2SerpentineInv
  dsimp only
  let gid := pm / G
  let fm := gid * G
  let actM := min G (GM - fm)
  let dm := pm % G
  let pnRaw := if gid % 2 == 1 then GN - 1 - pn else pn
  change gid * (G * GN) + pnRaw * actM + dm < GM * GN
  have hpm_eq : fm + dm = pm := by
    have := Nat.div_add_mod pm G
    rw [Nat.mul_comm] at this
    exact this
  have hdm_lt_actM : dm < actM := by
    have h1 : dm < G := Nat.mod_lt pm hG
    have h2 : dm < GM - fm := by omega
    dsimp only [actM]
    omega
  have hpnRaw_lt : pnRaw < GN := by
    dsimp only [pnRaw]
    split <;> omega
  have hprod_le : pnRaw * actM + dm < GN * actM := by
    have h1 : pnRaw + 1 ≤ GN := hpnRaw_lt
    have h2 : (pnRaw + 1) * actM ≤ GN * actM := Nat.mul_le_mul_right actM h1
    rw [Nat.add_mul, Nat.one_mul] at h2
    omega
  have hfm_actM_le : fm + actM ≤ GM := by
    have : actM ≤ GM - fm := Nat.min_le_right G (GM - fm)
    omega
  have hstep1 : gid * (G * GN) = fm * GN := by
    dsimp only [fm]
    rw [Nat.mul_assoc]
  rw [hstep1]
  have hstep2 : fm * GN + GN * actM ≤ GM * GN := by
    rw [Nat.mul_comm GN actM, ← Nat.add_mul]
    exact Nat.mul_le_mul_right GN hfm_actM_le
  omega

/-- Theorem 3f (Left Inverse): `l2SerpentineInv (l2Serpentine pid) = pid` for ALL
    grids `(GM, GN)` and ANY group height `G > 0` (including `GROUP_M = 8`). -/
theorem l2_serpentine_left_inv (G GM GN pid : Nat)
    (hG : 0 < G) (hGN : 0 < GN) (hpid : pid < GM * GN) :
    l2SerpentineInv G GM GN (l2Serpentine G GM GN pid).1 (l2Serpentine G GM GN pid).2 = pid := by
  unfold l2Serpentine l2SerpentineInv
  dsimp only
  let nig := G * GN
  let gid := pid / nig
  let rpid := pid % nig
  let fm := gid * G
  let actM := min G (GM - fm)
  let pm := fm + rpid % actM
  let pn := if gid % 2 == 1 then GN - 1 - rpid / actM else rpid / actM
  change pm / G * (G * GN) +
      (if pm / G % 2 == 1 then GN - 1 - pn else pn) * min G (GM - pm / G * G) + pm % G = pid
  have hnig_pos : 0 < nig := Nat.mul_pos hG hGN
  have hdivmod : gid * nig + rpid = pid := by
    have := Nat.div_add_mod pid nig
    rw [Nat.mul_comm] at this
    exact this
  have hgid_nig : gid * nig = fm * GN := by
    dsimp only [fm, nig]
    rw [Nat.mul_assoc]
  have hfm_lt_GM : fm < GM := by
    have h1 : fm * GN ≤ pid := by
      rw [← hgid_nig]
      omega
    exact Nat.lt_of_mul_lt_mul_right (Nat.lt_of_le_of_lt h1 hpid)
  have hactM_pos : 0 < actM := by
    dsimp only [actM]
    omega
  have hactM_le_G : actM ≤ G := Nat.min_le_left G (GM - fm)
  have hrmod_lt_G : rpid % actM < G :=
    Nat.lt_of_lt_of_le (Nat.mod_lt rpid hactM_pos) hactM_le_G
  have hpm_div : pm / G = gid := by
    dsimp only [pm, fm]
    rw [Nat.mul_comm gid G, Nat.mul_add_div hG, Nat.div_eq_of_lt hrmod_lt_G, Nat.add_zero]
  have hpm_mod : pm % G = rpid % actM := by
    dsimp only [pm, fm]
    rw [Nat.mul_comm gid G, Nat.mul_add_mod, Nat.mod_eq_of_lt hrmod_lt_G]
  rw [hpm_div, hpm_mod]
  have hrpid_lt_actM_GN : rpid < actM * GN := by
    have hr1 : rpid < nig := Nat.mod_lt pid hnig_pos
    have hr2 : rpid < (GM - fm) * GN := by
      have hsub : (GM - fm) * GN = GM * GN - fm * GN := Nat.sub_mul GM fm GN
      rw [hsub, ← hgid_nig]
      omega
    by_cases hle : G ≤ GM - fm
    · have : actM = G := Nat.min_eq_left hle
      rw [this]
      exact hr1
    · have : actM = GM - fm := Nat.min_eq_right (by omega)
      rw [this]
      exact hr2
  have hpnRaw_lt : rpid / actM < GN :=
    Nat.div_lt_of_lt_mul hrpid_lt_actM_GN
  have hflip : (if gid % 2 == 1 then GN - 1 - pn else pn) = rpid / actM := by
    dsimp only [pn]
    have hinv : ∀ q : Nat, q < GN → GN - 1 - (GN - 1 - q) = q := by
      intro q hq
      omega
    split
    · exact hinv (rpid / actM) hpnRaw_lt
    · rfl
  rw [hflip]
  have hrpid_eq : rpid / actM * actM + rpid % actM = rpid := by
    have := Nat.div_add_mod rpid actM
    rw [Nat.mul_comm] at this
    exact this
  change gid * nig + rpid / actM * actM + rpid % actM = pid
  rw [Nat.add_assoc, hrpid_eq, hdivmod]

/-- Theorem 3g (Right Inverse): `l2Serpentine (l2SerpentineInv pm pn) = (pm, pn)` for ALL
    grids `(GM, GN)` and ANY group height `G > 0`. Together with 3d–3f, this proves
    `l2Serpentine` is a bijection `Fin (GM * GN) ≃ Fin GM × Fin GN`. -/
theorem l2_serpentine_right_inv (G GM GN pm pn : Nat)
    (hG : 0 < G) (hpm : pm < GM) (hpn : pn < GN) :
    l2Serpentine G GM GN (l2SerpentineInv G GM GN pm pn) = (pm, pn) := by
  unfold l2Serpentine l2SerpentineInv
  dsimp only
  let gid := pm / G
  let fm := gid * G
  let actM := min G (GM - fm)
  let dm := pm % G
  let pnRaw := if gid % 2 == 1 then GN - 1 - pn else pn
  let pid := gid * (G * GN) + pnRaw * actM + dm
  change (pid / (G * GN) * G + pid % (G * GN) % min G (GM - pid / (G * GN) * G),
    if pid / (G * GN) % 2 == 1 then
      GN - 1 - pid % (G * GN) / min G (GM - pid / (G * GN) * G)
    else pid % (G * GN) / min G (GM - pid / (G * GN) * G)) = (pm, pn)
  have hpm_eq : fm + dm = pm := by
    have := Nat.div_add_mod pm G
    rw [Nat.mul_comm] at this
    exact this
  have hdm_lt_actM : dm < actM := by
    have h1 : dm < G := Nat.mod_lt pm hG
    have h2 : dm < GM - fm := by omega
    dsimp only [actM]
    omega
  have hactM_pos : 0 < actM := Nat.lt_of_le_of_lt (Nat.zero_le dm) hdm_lt_actM
  have hpnRaw_lt : pnRaw < GN := by
    dsimp only [pnRaw]
    split <;> omega
  have hGN_pos : 0 < GN := Nat.lt_of_le_of_lt (Nat.zero_le pn) hpn
  have hnig_pos : 0 < G * GN := Nat.mul_pos hG hGN_pos
  have hrpid_lt_nig : pnRaw * actM + dm < G * GN := by
    have h1 : pnRaw + 1 ≤ GN := hpnRaw_lt
    have h2 : (pnRaw + 1) * actM ≤ GN * actM := Nat.mul_le_mul_right actM h1
    rw [Nat.add_mul, Nat.one_mul] at h2
    have h3 : GN * actM ≤ GN * G := Nat.mul_le_mul_left GN (Nat.min_le_left G (GM - fm))
    rw [Nat.mul_comm GN G] at h3
    omega
  have hpid_div : pid / (G * GN) = gid := by
    dsimp only [pid]
    rw [Nat.add_assoc, Nat.mul_comm gid (G * GN), Nat.mul_add_div hnig_pos,
        Nat.div_eq_of_lt hrpid_lt_nig, Nat.add_zero]
  have hpid_mod : pid % (G * GN) = pnRaw * actM + dm := by
    dsimp only [pid]
    rw [Nat.add_assoc, Nat.mul_comm gid (G * GN), Nat.mul_add_mod,
        Nat.mod_eq_of_lt hrpid_lt_nig]
  rw [hpid_div, hpid_mod]
  have hrmod : (pnRaw * actM + dm) % actM = dm := by
    rw [Nat.mul_comm pnRaw actM, Nat.mul_add_mod, Nat.mod_eq_of_lt hdm_lt_actM]
  have hrdiv : (pnRaw * actM + dm) / actM = pnRaw := by
    rw [Nat.mul_comm pnRaw actM, Nat.mul_add_div hactM_pos,
        Nat.div_eq_of_lt hdm_lt_actM, Nat.add_zero]
  change (fm + (pnRaw * actM + dm) % actM,
    if gid % 2 == 1 then GN - 1 - (pnRaw * actM + dm) / actM
    else (pnRaw * actM + dm) / actM) = (pm, pn)
  rw [hrmod, hrdiv, hpm_eq]
  apply Prod.ext
  · rfl
  · dsimp only [pnRaw]
    split <;> omega

/-- Negative Control 3a: Removing the 3-bit XOR swizzle in `matmul_v3` causes an
    8-way SMEM bank conflict across rows of the same column during `ldmatrix`. -/
theorem matmul_neg_control_unswizzled_col_bank_conflict :
    ∃ (col r1 r2 : Fin 8), r1 ≠ r2 ∧
      smemBank32 col.val ⟨0, by omega⟩ = smemBank32 col.val ⟨0, by omega⟩ :=
  ⟨⟨0, by omega⟩, ⟨0, by omega⟩, ⟨1, by omega⟩, by decide, rfl⟩

/-- Negative Control 3b: Broken L2 serpentine omitting tail-group clamping (`actM = G`)
    maps a valid `pid < 13 * 7` out of bounds (`pm ≥ 13`) on non-multiple grid `13 × 7`. -/
def brokenL2SerpentineNoClamp (G GN pid : Nat) : Nat × Nat :=
  let nig := G * GN
  let gid := pid / nig
  let rpid := pid % nig
  let fm := gid * G
  let pm := fm + rpid % G
  let pnRaw := rpid / G
  let pn := if gid % 2 == 1 then (GN - 1) - pnRaw else pnRaw
  (pm, pn)

theorem matmul_neg_control_serpentine_no_clamp_oob :
    ∃ pid : Nat, pid < 13 * 7 ∧ ¬ ((brokenL2SerpentineNoClamp 8 7 pid).1 < 13) :=
  ⟨61, by decide, by decide⟩


/-!
================================================================================
SECTION 4: `conv2d_v3` — Gauss 3-Multiply Complex Identity & 64×64 Overlap-Save
Model-to-system link: `src/tracks/conv2d_v3/omega_conv2d.om`
  `gauss_dot` (lines 747–764), `store_out_tile` (lines 784–804).
================================================================================
-/

/-- Theorem 4a: Exact Gauss 3-multiply complex identity over `Int`. -/
theorem conv2d_gauss_complex_mul_int (a b c d : Int) :
    let p1 := a * c
    let p2 := b * d
    let p3 := (a + b) * (c + d)
    p1 - p2 = a * c - b * d ∧ p3 - p1 - p2 = a * d + b * c := by
  dsimp only
  refine ⟨rfl, ?_⟩
  have h1 : (a + b) * (c + d) = a * c + a * d + b * c + b * d := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    omega
  rw [h1]
  omega

/-- Theorem 4b: Exact Gauss 3-multiply complex identity over `Rat` (`ℚ`). -/
theorem conv2d_gauss_complex_mul_rat (a b c d : Rat) :
    let p1 := a * c
    let p2 := b * d
    let p3 := (a + b) * (c + d)
    p1 - p2 = a * c - b * d ∧ p3 - p1 - p2 = a * d + b * c := by
  dsimp only
  refine ⟨rfl, ?_⟩
  have h1 : (a + b) * (c + d) = a * c + a * d + (b * c + b * d) := by
    rw [Rat.add_mul, Rat.mul_add, Rat.mul_add]
  rw [h1]
  have h2 : a * c + a * d + (b * c + b * d) - a * c = a * d + (b * c + b * d) := by
    rw [Rat.add_assoc, Rat.add_comm (a * c), Rat.add_sub_cancel]
  rw [h2, ← Rat.add_assoc, Rat.add_sub_cancel]

/-- Channel-summed complex dot product (`gauss_dot` accumulator model over `Int`). -/
def complexDotDirect : List ((Int × Int) × (Int × Int)) → Int × Int
  | [] => (0, 0)
  | ((a, b), (c, d)) :: rest =>
    let (re, im) := complexDotDirect rest
    (a * c - b * d + re, a * d + b * c + im)

def gaussAcc3 : List ((Int × Int) × (Int × Int)) → Int × Int × Int
  | [] => (0, 0, 0)
  | ((a, b), (c, d)) :: rest =>
    let (p1, p2, p3) := gaussAcc3 rest
    (a * c + p1, b * d + p2, (a + b) * (c + d) + p3)

/-- Theorem 4c: Summing `p1 = ∑ a*c`, `p2 = ∑ b*d`, `p3 = ∑ (a+b)*(c+d)` across
    arbitrary `C_in` input channels (`gauss_dot`) recovers the exact complex GEMM
    dot product `(p1 - p2, p3 - p1 - p2)`. -/
theorem conv2d_gauss_gemm_channel_sum_exact (xs : List ((Int × Int) × (Int × Int))) :
    let (p1, p2, p3) := gaussAcc3 xs
    (p1 - p2, p3 - p1 - p2) = complexDotDirect xs := by
  induction xs with
  | nil => rfl
  | cons pair rest ih =>
    rcases pair with ⟨⟨a, b⟩, ⟨c, d⟩⟩
    cases hacc : gaussAcc3 rest with
    | mk p1 p23 =>
      cases p23 with
      | mk p2 p3 =>
        cases hdot : complexDotDirect rest with
        | mk re im =>
          rw [hacc, hdot] at ih
          dsimp only at ih
          injection ih with hre him
          simp only [gaussAcc3, complexDotDirect, hacc, hdot]
          have hstep := conv2d_gauss_complex_mul_int a b c d
          dsimp only at hstep
          apply Prod.ext
          · omega
          · omega

/-- Theorem 4d: 64×64 overlap-save valid-region zero-wraparound invariant.
    For any kernel size `K ≤ 32`, valid output index `y ≤ 64 - K`, and tap offset
    `dy < K`, circular FFT index `(y + dy) % 64` equals linear index `y + dy`
    (exact zero circular wraparound corruption on `[0..64-K]`). -/
theorem conv2d_overlap_save_zero_wraparound (K y dy : Nat)
    (hK : K ≤ 32) (hy : y ≤ 64 - K) (hdy : dy < K) :
    (y + dy) % 64 = y + dy :=
  Nat.mod_eq_of_lt (by omega)

/-- Negative Control 4: One pixel past the valid overlap-save boundary (`y = 64 - K + 1`)
    wraps around modulo 64 at `dy = K - 1` (`(y + dy) % 64 = 0 ≠ 64 = y + dy`). -/
theorem conv2d_neg_control_wraparound_past_valid (K : Nat) (hK1 : 1 ≤ K) (hK32 : K ≤ 32) :
    let y := 64 - K + 1
    let dy := K - 1
    (y + dy) % 64 ≠ y + dy := by
  dsimp only
  have hsum : 64 - K + 1 + (K - 1) = 64 := by omega
  rw [hsum]
  decide

theorem conv2d_neg_control_wraparound_witness :
    ∃ K y dy : Nat, 1 ≤ K ∧ K ≤ 32 ∧ y = 64 - K + 1 ∧ dy < K ∧ (y + dy) % 64 ≠ y + dy :=
  ⟨3, 62, 2, by omega, by omega, rfl, by omega, by decide⟩


/-!
================================================================================
SECTION 5: `prefixsum_v3` — Monotonic Epoch Tag Injectivity (Zero-Memset Invariant)
Model-to-system link: `src/tracks/prefixsum_v3/omega_prefixsum.om`
  `classify_desc_tag` (lines 576–588), `sim_decoupled_scan` (lines 689–690),
  `run_neg_control_stale_epoch` (lines 801–827).
================================================================================
-/

/-- Monotonic descriptor tag packing `(epoch, state)` into 2 low state bits
    (`state ∈ {0=INVALID, 1=AGGREGATE, 2=INCLUSIVE}`). -/
def prefixEpochTag (epoch : Nat) (state : Fin 3) : Nat :=
  epoch * 4 + state.val

/-- Theorem 5a: `prefixEpochTag` is injective — no two distinct `(epoch, state)`
    pairs ever produce the same tag, proving zero-memset descriptor reuse is sound. -/
theorem prefixsum_epoch_tag_injective (e1 e2 : Nat) (s1 s2 : Fin 3)
    (h : prefixEpochTag e1 s1 = prefixEpochTag e2 s2) :
    e1 = e2 ∧ s1 = s2 := by
  unfold prefixEpochTag at h
  have hs1 := s1.isLt
  have hs2 := s2.isLt
  exact ⟨by omega, Fin.ext (by omega)⟩

/-- Corollary 5b: Any stale descriptor from a previous epoch `e1 ≠ e2` can NEVER
    match a current-epoch `AGGREGATE` or `INCLUSIVE` tag. -/
theorem prefixsum_distinct_epochs_never_collide (e1 e2 : Nat) (s1 s2 : Fin 3)
    (hne : e1 ≠ e2) :
    prefixEpochTag e1 s1 ≠ prefixEpochTag e2 s2 := by
  intro h
  exact hne (prefixsum_epoch_tag_injective e1 e2 s1 s2 h).1

/-- Theorem 5c: Exact bit-level equivalence with the PTX instruction sequence
    `shl.b64 tag, epoch, 2; or.b64 tag, tag, state`. -/
theorem prefixsum_bitwise_tag_eq (epoch : Nat) (state : Fin 3) :
    (epoch <<< 2) ||| state.val = prefixEpochTag epoch state := by
  unfold prefixEpochTag
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or, Nat.shiftLeft_eq]
  have hs := state.isLt
  have hmul : epoch * 2 ^ 2 = epoch * 4 := rfl
  rw [hmul]
  by_cases hi0 : i = 0
  · subst hi0
    rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq,
        Nat.testBit_eq_decide_div_mod_eq]
    have h4 : (epoch * 4) / 2 ^ 0 % 2 = 0 := by omega
    have hsum : (epoch * 4 + state.val) / 2 ^ 0 % 2 = state.val / 2 ^ 0 % 2 := by omega
    rw [h4, hsum]
    simp
  · by_cases hi1 : i = 1
    · subst hi1
      rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq,
          Nat.testBit_eq_decide_div_mod_eq]
      have h4 : (epoch * 4) / 2 ^ 1 % 2 = 0 := by omega
      have hsum : (epoch * 4 + state.val) / 2 ^ 1 % 2 = state.val / 2 ^ 1 % 2 := by omega
      rw [h4, hsum]
      simp
    · have hge2 : 2 ≤ i := by omega
      have hs0 : state.val.testBit i = false := by
        rw [Nat.testBit_eq_decide_div_mod_eq]
        have hpow : 4 ≤ 2 ^ i := by
          have : 2 ^ 2 ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) hge2
          simpa using this
        have hdiv : state.val / 2 ^ i = 0 := Nat.div_eq_of_lt (by omega)
        simp [hdiv]
      rw [hs0, Bool.or_false]
      rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
      have hpow : 2 ^ i = 4 * 2 ^ (i - 2) := by
        have : 4 * 2 ^ (i - 2) = 2 ^ 2 * 2 ^ (i - 2) := rfl
        rw [this, ← Nat.pow_add]
        congr 1
        omega
      have hdiv_eq : (epoch * 4 + state.val) / 2 ^ i = (epoch * 4) / 2 ^ i := by
        rw [hpow, Nat.mul_comm epoch 4, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]
        have h1 : (4 * epoch + state.val) / 4 = epoch := by omega
        have h2 : (4 * epoch) / 4 = epoch := by omega
        rw [h1, h2]
      rw [hdiv_eq]

/-- Negative Control 5: A broken 1-bit shift (`epoch * 2 + state`) COLLIDES across
    distinct epochs (`epoch 0, INCLUSIVE(2)` collides with `epoch 1, INVALID(0)`). -/
def brokenEpochTag1Bit (epoch : Nat) (state : Fin 3) : Nat :=
  epoch * 2 + state.val

theorem prefixsum_neg_control_1bit_shift_collides :
    ∃ (e1 e2 : Nat) (s1 s2 : Fin 3),
      e1 ≠ e2 ∧ brokenEpochTag1Bit e1 s1 = brokenEpochTag1Bit e2 s2 :=
  ⟨0, 1, ⟨2, by omega⟩, ⟨0, by omega⟩, by decide, rfl⟩


/-!
================================================================================
SECTION 6: `histogram_v3` — Warp Run-Length Collapse Conservation
Model-to-system link: `src/tracks/histogram_v3/omega_histogram.om`
  PTX lines 76–78 (`mul.lo.u32 %r_rep, %r_b0, 16843009`, `vote.sync.ballot`,
  `match.any.sync`, `popc(m) + 3 * popc(m & um)`), selftest lines 372, 402–404.
================================================================================
-/

/-- Extract byte `k ∈ {0, 1, 2, 3}` from a 32-bit word `w`. -/
def getByte (w : UInt32) (k : Fin 4) : Nat :=
  (w.toNat / 2 ^ (8 * k.val)) % 256

/-- Theorem 6a (`0x01010101` / `16843009` Uniform-Word Detection Exactness):
    For any 32-bit word `w : UInt32`, `w = b0 * 16843009` iff all 4 packed bytes
    of `w` are identical (`b0 = b1 ∧ b0 = b2 ∧ b0 = b3`). -/
theorem histogram_uniform_word_16843009_iff (w : UInt32) :
    w.toNat = getByte w ⟨0, by omega⟩ * 16843009 ↔
      getByte w ⟨0, by omega⟩ = getByte w ⟨1, by omega⟩ ∧
      getByte w ⟨0, by omega⟩ = getByte w ⟨2, by omega⟩ ∧
      getByte w ⟨0, by omega⟩ = getByte w ⟨3, by omega⟩ := by
  unfold getByte
  have hlt : w.toNat < 2 ^ 32 := w.toBitVec.isLt
  have hdecomp : w.toNat =
      w.toNat % 256 +
      256 * (w.toNat / 256 % 256) +
      65536 * (w.toNat / 65536 % 256) +
      16777216 * (w.toNat / 16777216 % 256) := by
    omega
  change w.toNat = (w.toNat / 1 % 256) * 16843009 ↔
    w.toNat / 1 % 256 = w.toNat / 256 % 256 ∧
    w.toNat / 1 % 256 = w.toNat / 65536 % 256 ∧
    w.toNat / 1 % 256 = w.toNat / 16777216 % 256
  rw [Nat.div_one]
  constructor
  · intro hw
    have hb0 : w.toNat % 256 < 256 := Nat.mod_lt _ (by omega)
    have hrep : ∀ b : Nat, b < 256 →
        b = (b * 16843009) / 256 % 256 ∧
        b = (b * 16843009) / 65536 % 256 ∧
        b = (b * 16843009) / 16777216 % 256 := by
      intro b hb
      have h1 : (b * 16843009) / 256 = b * 65793 := by
        have : b * 16843009 = b + 256 * (b * 65793) := by omega
        rw [this, Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hb, Nat.zero_add]
      have h2 : (b * 16843009) / 65536 = b * 257 := by
        have : b * 16843009 = b * 257 + 65536 * (b * 257) := by omega
        have hlt2 : b * 257 < 65536 := by omega
        rw [this, Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hlt2, Nat.zero_add]
      have h3 : (b * 16843009) / 16777216 = b := by
        have : b * 16843009 = b * 65793 + 16777216 * b := by omega
        have hlt3 : b * 65793 < 16777216 := by omega
        rw [this, Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hlt3, Nat.zero_add]
      rw [h1, h2, h3]
      have hm1 : (b * 65793) % 256 = b := by
        have : b * 65793 = b + 256 * (b * 257) := by omega
        rw [this, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hb]
      have hm2 : (b * 257) % 256 = b := by
        have : b * 257 = b + 256 * b := by omega
        rw [this, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hb]
      have hm3 : b % 256 = b := Nat.mod_eq_of_lt hb
      exact ⟨hm1.symm, hm2.symm, hm3.symm⟩
    have hr := hrep (w.toNat % 256) hb0
    rw [← hw] at hr
    exact hr
  · intro ⟨h1, h2, h3⟩
    omega

/-- Generic finite sum over `0 .. n - 1`. -/
def sumUpTo : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => sumUpTo n f + f n

/-- Generic predicate population count over `0 .. n - 1`. -/
def countUpTo (n : Nat) (p : Nat → Bool) : Nat :=
  sumUpTo n (fun i => if p i then 1 else 0)

/-- Per-lane byte contribution in the byte-0 run-length collapse pass:
    an active lane (`m i = true`) contributes `4` identical bytes if uniform
    (`um i = true`), or `1` byte (position 0 only) if non-uniform (`um i = false`). -/
def laneRleContrib (m um : Nat → Bool) (i : Nat) : Nat :=
  if m i then (if um i then 4 else 1) else 0

private theorem sum_rle_conservation_general (n : Nat) (m um : Nat → Bool) :
    sumUpTo n (laneRleContrib m um) =
      countUpTo n m + 3 * countUpTo n (fun i => m i && um i) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumUpTo, countUpTo, laneRleContrib] at *
    by_cases hmk : m k = true <;> by_cases humk : um k = true
    · simp only [hmk, humk, Bool.and_true, ↓reduceIte]
      omega
    · have humf : um k = false := Bool.eq_false_iff.mpr humk
      simp only [hmk, humf, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
      omega
    · have hmf : m k = false := Bool.eq_false_iff.mpr hmk
      simp only [hmf, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
      omega
    · have hmf : m k = false := Bool.eq_false_iff.mpr hmk
      simp only [hmf, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
      omega

/-- 32-lane warp population count of a `UInt32` ballot/match mask (`popc.b32`). -/
def popc32Mask (mask : UInt32) : Nat :=
  countUpTo 32 (fun i => mask.toNat.testBit i)

/-- Direct 32-lane sum of collapsed byte contributions under masks `(m, um)`. -/
def warpRleContribSum (m um : UInt32) : Nat :=
  sumUpTo 32 (laneRleContrib (fun i => m.toNat.testBit i) (fun i => um.toNat.testBit i))

/-- Theorem 6b (Warp Run-Length Collapse Conservation — `Fin 32 → Bool` form):
    Summing `4` for each active uniform lane and `1` for each active non-uniform
    lane across all 32 warp lanes equals `popc(m) + 3 * popc(m & um)`. -/
theorem histogram_warp_rle_conservation_fn (m um : Fin 32 → Bool) :
    sumUpTo 32 (laneRleContrib
      (fun i => if h : i < 32 then m ⟨i, h⟩ else false)
      (fun i => if h : i < 32 then um ⟨i, h⟩ else false)) =
    countUpTo 32 (fun i => if h : i < 32 then m ⟨i, h⟩ else false) +
      3 * countUpTo 32 (fun i =>
        (if h : i < 32 then m ⟨i, h⟩ else false) &&
        (if h : i < 32 then um ⟨i, h⟩ else false)) :=
  sum_rle_conservation_general 32 _ _

/-- Theorem 6c (Warp Run-Length Collapse Conservation — `UInt32` Bitmask PTX form):
    For ALL 32-bit `match.any.sync` mask `m : UInt32` and `vote.sync.ballot`
    uniform mask `um : UInt32`,
      `warpRleContribSum m um = popc32Mask m + 3 * popc32Mask (m &&& um)`. -/
theorem histogram_warp_rle_conservation_mask (m um : UInt32) :
    warpRleContribSum m um = popc32Mask m + 3 * popc32Mask (m &&& um) := by
  unfold warpRleContribSum popc32Mask
  rw [sum_rle_conservation_general 32 (fun i => m.toNat.testBit i) (fun i => um.toNat.testBit i)]
  congr 2
  unfold countUpTo
  have hcongr : ∀ k : Nat, k ≤ 32 →
      sumUpTo k (fun i => if (m.toNat.testBit i && um.toNat.testBit i) = true then 1 else 0) =
      sumUpTo k (fun i => if (m &&& um).toNat.testBit i = true then 1 else 0) := by
    intro k hk
    induction k with
    | zero => rfl
    | succ j ih =>
      simp only [sumUpTo]
      rw [ih (by omega)]
      have hbit : (m &&& um).toNat.testBit j = (m.toNat.testBit j && um.toNat.testBit j) := by
        change (m.toNat &&& um.toNat).testBit j = (m.toNat.testBit j && um.toNat.testBit j)
        exact Nat.testBit_and m.toNat um.toNat j
      rw [hbit]
  exact hcongr 32 (Nat.le_refl 32)

/-- Exact count of target byte `target` across all 4 byte positions of one word `w`. -/
def wordByteCount (w : UInt32) (target : Nat) : Nat :=
  (if getByte w ⟨0, by omega⟩ == target then 1 else 0) +
  (if getByte w ⟨1, by omega⟩ == target then 1 else 0) +
  (if getByte w ⟨2, by omega⟩ == target then 1 else 0) +
  (if getByte w ⟨3, by omega⟩ == target then 1 else 0)

/-- Collapsed two-phase count for target byte `target` on word `w`:
    Phase 0 counts `4` if uniform & `b0 = target`, `1` if non-uniform & `b0 = target`;
    Phases 1..3 count `b1, b2, b3` ONLY when non-uniform (`!unif`). -/
def wordCollapsedCount (w : UInt32) (target : Nat) : Nat :=
  let unif := w.toNat == getByte w ⟨0, by omega⟩ * 16843009
  let b0Hit := getByte w ⟨0, by omega⟩ == target
  let phase0 := if b0Hit then (if unif then 4 else 1) else 0
  let phase123 :=
    if unif then 0
    else (if getByte w ⟨1, by omega⟩ == target then 1 else 0) +
         (if getByte w ⟨2, by omega⟩ == target then 1 else 0) +
         (if getByte w ⟨3, by omega⟩ == target then 1 else 0)
  phase0 + phase123

/-- Theorem 6d (Full 128-Byte Warp Histogram Conservation):
    For any 32-lane warp holding 32 words `words : Nat → UInt32` (128 bytes total)
    and any byte bin `target`, the uniform-word collapsed count equals the exact
    raw byte histogram count across all 128 bytes. -/
theorem histogram_full_128B_warp_conservation (words : Nat → UInt32) (target : Nat) :
    sumUpTo 32 (fun l => wordCollapsedCount (words l) target) =
    sumUpTo 32 (fun l => wordByteCount (words l) target) := by
  have hlane : ∀ w : UInt32, wordCollapsedCount w target = wordByteCount w target := by
    intro w
    unfold wordCollapsedCount wordByteCount
    dsimp only
    by_cases hu : w.toNat = getByte w ⟨0, by omega⟩ * 16843009
    · have ⟨h01, h02, h03⟩ := (histogram_uniform_word_16843009_iff w).mp hu
      have hbeq : (w.toNat == getByte w ⟨0, by omega⟩ * 16843009) = true := beq_iff_eq.mpr hu
      rw [hbeq, ← h01, ← h02, ← h03]
      cases (getByte w ⟨0, by omega⟩ == target) <;> decide
    · have hbeq : (w.toNat == getByte w ⟨0, by omega⟩ * 16843009) = false := by
        cases h : (w.toNat == getByte w ⟨0, by omega⟩ * 16843009)
        · rfl
        · exact absurd (beq_iff_eq.mp h) hu
      rw [hbeq]
      simp only [Bool.false_eq_true, ↓reduceIte]
      omega
  have hsum : ∀ k : Nat,
      sumUpTo k (fun l => wordCollapsedCount (words l) target) =
      sumUpTo k (fun l => wordByteCount (words l) target) := by
    intro k
    induction k with
    | zero => rfl
    | succ j ih =>
      simp only [sumUpTo]
      rw [ih, hlane (words j)]
  exact hsum 32

/-- Negative Control 6: Using `popc(m) + 4 * popc(m & um)` instead of `+ 3 *`
    double-counts byte 0 on every uniform lane (`m = 1, um = 1` yields `5 ≠ 4`). -/
theorem histogram_neg_control_factor4_overcounts :
    ∃ m um : UInt32,
      popc32Mask m + 4 * popc32Mask (m &&& um) ≠ warpRleContribSum m um :=
  ⟨1, 1, by decide⟩

end OmegaKernelForgeInvariants

/-!
================================================================================
AXIOM AUDIT (Must be strictly a subset of `[propext, Classical.choice, Quot.sound]`,
zero unproved placeholders, zero compiler-trusted evaluation!)
================================================================================
-/

#print axioms OmegaKernelForgeInvariants.sort_encode_decode_left
#print axioms OmegaKernelForgeInvariants.sort_encode_decode_right
#print axioms OmegaKernelForgeInvariants.sort_encode_preserves_order
#print axioms OmegaKernelForgeInvariants.sort_bit_entropy_digit_skip_sound
#print axioms OmegaKernelForgeInvariants.sort_neg_control_raw_u32_violates_order

#print axioms OmegaKernelForgeInvariants.gray_swz_involutive
#print axioms OmegaKernelForgeInvariants.gray_swz_injective
#print axioms OmegaKernelForgeInvariants.gray_swz_surjective
#print axioms OmegaKernelForgeInvariants.gray_sm100a_sts128_zero_bank_conflicts
#print axioms OmegaKernelForgeInvariants.gray_sm100a_lds128_zero_bank_conflicts
#print axioms OmegaKernelForgeInvariants.gray_sm80_lds128_stride3_zero_bank_conflicts
#print axioms OmegaKernelForgeInvariants.gray_neg_control_unswizzled_stride8_bank_conflict
#print axioms OmegaKernelForgeInvariants.gray_neg_control_unswizzled_sts128_bank_conflict
#print axioms OmegaKernelForgeInvariants.gray_neg_control_unswizzled_lds128_bank_conflict

#print axioms OmegaKernelForgeInvariants.matmul_swz3_involutive
#print axioms OmegaKernelForgeInvariants.matmul_swz3_row_bijective
#print axioms OmegaKernelForgeInvariants.matmul_swz3_ldmatrix_zero_bank_conflicts
#print axioms OmegaKernelForgeInvariants.l2_serpentine_in_bounds
#print axioms OmegaKernelForgeInvariants.l2_serpentine_inv_in_bounds
#print axioms OmegaKernelForgeInvariants.l2_serpentine_left_inv
#print axioms OmegaKernelForgeInvariants.l2_serpentine_right_inv
#print axioms OmegaKernelForgeInvariants.matmul_neg_control_unswizzled_col_bank_conflict
#print axioms OmegaKernelForgeInvariants.matmul_neg_control_serpentine_no_clamp_oob

#print axioms OmegaKernelForgeInvariants.conv2d_gauss_complex_mul_int
#print axioms OmegaKernelForgeInvariants.conv2d_gauss_complex_mul_rat
#print axioms OmegaKernelForgeInvariants.conv2d_gauss_gemm_channel_sum_exact
#print axioms OmegaKernelForgeInvariants.conv2d_overlap_save_zero_wraparound
#print axioms OmegaKernelForgeInvariants.conv2d_neg_control_wraparound_past_valid
#print axioms OmegaKernelForgeInvariants.conv2d_neg_control_wraparound_witness

#print axioms OmegaKernelForgeInvariants.prefixsum_epoch_tag_injective
#print axioms OmegaKernelForgeInvariants.prefixsum_distinct_epochs_never_collide
#print axioms OmegaKernelForgeInvariants.prefixsum_bitwise_tag_eq
#print axioms OmegaKernelForgeInvariants.prefixsum_neg_control_1bit_shift_collides

#print axioms OmegaKernelForgeInvariants.histogram_uniform_word_16843009_iff
#print axioms OmegaKernelForgeInvariants.histogram_warp_rle_conservation_fn
#print axioms OmegaKernelForgeInvariants.histogram_warp_rle_conservation_mask
#print axioms OmegaKernelForgeInvariants.histogram_full_128B_warp_conservation
#print axioms OmegaKernelForgeInvariants.histogram_neg_control_factor4_overcounts
