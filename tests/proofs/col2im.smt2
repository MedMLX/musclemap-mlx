; Z3 proof of exactness and memory safety for col2im_s2_vec4 (src/musclemap_mlx/network.py).
; Models 3x3 stride-2 padding-1 transposed convolution (OH = 2 * H_in, OW = 2 * W_in).
(set-logic QF_NIA)

(declare-const H_in Int)
(declare-const W_in Int)
(assert (>= H_in 1))
(assert (>= W_in 1))

(define-fun OH () Int (* 2 H_in))
(define-fun OW () Int (* 2 W_in))

(declare-const oy Int)
(declare-const ox Int)
(assert (and (<= 0 oy) (< oy OH)))
(assert (and (<= 0 ox) (< ox OW)))

(define-fun py () Int (mod oy 2))
(define-fun px () Int (mod ox 2))
(define-fun iy () Int (div oy 2))
(define-fun ix () Int (div ox 2))

(define-fun hits ((sy Int) (sx Int) (ky Int) (kx Int)) Bool
  (and (<= 0 sy) (< sy H_in)
       (<= 0 sx) (< sx W_in)
       (<= 0 ky) (< ky 3)
       (<= 0 kx) (< kx 3)
       (= (+ (* 2 sy) ky (- 1)) oy)
       (= (+ (* 2 sx) kx (- 1)) ox)))

; 1. Soundness & bounds: every term read in the 4 parity branches is in-bounds,
;    maps to (oy, ox), and uses k = 3*ky + kx in [0, 9).
(push)
(assert
  (not
    (ite (and (= py 0) (= px 0))
      (hits iy ix 1 1)
      (ite (and (= py 0) (= px 1))
        (and (hits iy ix 1 2)
             (=> (< (+ ix 1) W_in) (hits iy (+ ix 1) 1 0)))
        (ite (and (= py 1) (= px 0))
          (and (hits iy ix 2 1)
               (=> (< (+ iy 1) H_in) (hits (+ iy 1) ix 0 1)))
          (and (hits iy ix 2 2)
               (=> (< (+ ix 1) W_in) (hits iy (+ ix 1) 2 0))
               (=> (< (+ iy 1) H_in) (hits (+ iy 1) ix 0 2))
               (=> (and (< (+ iy 1) H_in) (< (+ ix 1) W_in))
                   (hits (+ iy 1) (+ ix 1) 0 0))))))))
(check-sat)
(pop)

; 2. Completeness: ANY valid (sy, sx, ky, kx) hitting (oy, ox) is included in
;    the active parity branch (no missed contributions).
(declare-const sy Int)
(declare-const sx Int)
(declare-const ky Int)
(declare-const kx Int)

(push)
(assert (hits sy sx ky kx))
(assert
  (not
    (ite (and (= py 0) (= px 0))
      (and (= sy iy) (= sx ix) (= ky 1) (= kx 1))
      (ite (and (= py 0) (= px 1))
        (or (and (= sy iy) (= sx ix) (= ky 1) (= kx 2))
            (and (< (+ ix 1) W_in) (= sy iy) (= sx (+ ix 1)) (= ky 1) (= kx 0)))
        (ite (and (= py 1) (= px 0))
          (or (and (= sy iy) (= sx ix) (= ky 2) (= kx 1))
              (and (< (+ iy 1) H_in) (= sy (+ iy 1)) (= sx ix) (= ky 0) (= kx 1)))
          (or (and (= sy iy) (= sx ix) (= ky 2) (= kx 2))
              (and (< (+ ix 1) W_in) (= sy iy) (= sx (+ ix 1)) (= ky 2) (= kx 0))
              (and (< (+ iy 1) H_in) (= sy (+ iy 1)) (= sx ix) (= ky 0) (= kx 2))
              (and (< (+ iy 1) H_in) (< (+ ix 1) W_in)
                   (= sy (+ iy 1)) (= sx (+ ix 1)) (= ky 0) (= kx 0))))))))
(check-sat)
(pop)

; 3. Mixed-radix flat-indexing safety and injectivity (inductive step for ND buffers):
;    For 0 <= a1, a2 < A and 0 <= b1, b2 < B, a*B + b lies in [0, A*B) and is injective.
(declare-const A Int)
(declare-const B Int)
(declare-const a1 Int)
(declare-const a2 Int)
(declare-const b1 Int)
(declare-const b2 Int)
(push)
(assert (and (>= A 1) (>= B 1)))
(assert (and (<= 0 a1) (< a1 A) (<= 0 a2) (< a2 A)))
(assert (and (<= 0 b1) (< b1 B) (<= 0 b2) (< b2 B)))
(assert
  (not
    (and (<= 0 (+ (* a1 B) b1))
         (< (+ (* a1 B) b1) (* A B))
         (=> (= (+ (* a1 B) b1) (+ (* a2 B) b2))
             (and (= a1 a2) (= b1 b2))))))
(check-sat)
(pop)
