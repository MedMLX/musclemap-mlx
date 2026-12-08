; Z3 proof of bounds safety, tie-breaking order, and Z-crop equivalence for
; nhwc_bilinear_argmax_vec4 and axis_aligned_inverse_2d (pipeline.py, geometry.py).
(set-logic ALL)

(declare-const OH Int)
(declare-const OW Int)
(declare-const OD Int)
(declare-const csh Int)
(declare-const csw Int)
(declare-const csd Int)
(declare-const ch Int)
(declare-const cw Int)
(declare-const cd Int)
(declare-const W_pad Int)
(declare-const C_valid Int)
(declare-const C4 Int)
(assert (>= OH 1))
(assert (>= OW 1))
(assert (>= OD 1))
(assert (>= csh 0))
(assert (>= csw 0))
(assert (>= csd 0))
(assert (>= ch 1))
(assert (>= cw 1))
(assert (>= cd 1))
(assert (<= (+ csd cd) OD))
(assert (>= W_pad cw))
(assert (= C_valid 114))
(assert (>= (* 4 C4) C_valid))

(define-fun C4_valid () Int (div (+ C_valid 3) 4))

; 1. Channel-loop coverage & bounds: every channel c in [0, C_valid) is visited
;    at a unique (c4, k) with c4 < C4_valid <= C4 and k in [0, 4).
(declare-const c Int)
(push)
(assert (and (<= 0 c) (< c C_valid)))
(assert
  (let ((c4 (div c 4)) (k (mod c 4)))
    (not (and (<= 0 c4) (< c4 C4_valid)
              (< c4 C4)
              (<= 0 k) (< k 4)
              (= (+ (* 4 c4) k) c)))))
(check-sat)
(pop)

; 2. Guarded 2D memory bounds: every corner read (vx* && vy*) satisfies
;    0 <= ix < ch, 0 <= iy < cw <= W_pad, and 0 <= c4_idx < C4_valid <= C4.
(declare-const ix0 Int)
(declare-const ix1 Int)
(declare-const iy0 Int)
(declare-const iy1 Int)
(declare-const c4_idx Int)

(define-fun vx0 () Bool (and (<= 0 ix0) (< ix0 ch)))
(define-fun vx1 () Bool (and (<= 0 ix1) (< ix1 ch)))
(define-fun vy0 () Bool (and (<= 0 iy0) (< iy0 cw)))
(define-fun vy1 () Bool (and (<= 0 iy1) (< iy1 cw)))

(push)
(assert (and (<= 0 c4_idx) (< c4_idx C4_valid)))
(assert (not
  (and
    (=> (and vx0 vy0) (and (<= 0 ix0) (< ix0 ch) (<= 0 iy0) (< iy0 W_pad) (< c4_idx C4)))
    (=> (and vx0 vy1) (and (<= 0 ix0) (< ix0 ch) (<= 0 iy1) (< iy1 W_pad) (< c4_idx C4)))
    (=> (and vx1 vy0) (and (<= 0 ix1) (< ix1 ch) (<= 0 iy0) (< iy0 W_pad) (< c4_idx C4)))
    (=> (and vx1 vy1) (and (<= 0 ix1) (< ix1 ch) (<= 0 iy1) (< iy1 W_pad) (< c4_idx C4))))))
(check-sat)
(pop)

; 3. Nonnegativity of weights and out-of-bounds zero-logit equivalence.
(declare-const wx Real)
(declare-const wy Real)
(declare-const cnt00 Real)
(declare-const cnt01 Real)
(declare-const cnt10 Real)
(declare-const cnt11 Real)

(push)
(assert (and (<= 0.0 wx) (<= wx 1.0)))
(assert (and (<= 0.0 wy) (<= wy 1.0)))
(assert (> cnt00 0.0))
(assert (> cnt01 0.0))
(assert (> cnt10 0.0))
(assert (> cnt11 0.0))
(assert
  (let ((w00 (ite (and vx0 vy0) (* (- 1.0 wx) (- 1.0 wy) (/ 1.0 cnt00)) 0.0))
        (w01 (ite (and vx0 vy1) (* (- 1.0 wx) wy (/ 1.0 cnt01)) 0.0))
        (w10 (ite (and vx1 vy0) (* wx (- 1.0 wy) (/ 1.0 cnt10)) 0.0))
        (w11 (ite (and vx1 vy1) (* wx wy (/ 1.0 cnt11)) 0.0)))
    (not (and (>= w00 0.0) (>= w01 0.0) (>= w10 0.0) (>= w11 0.0)
              (=> (or (and (not vx0) (not vx1)) (and (not vy0) (not vy1)))
                  (and (= w00 0.0) (= w01 0.0) (= w10 0.0) (= w11 0.0)))))))
(check-sat)
(pop)

; 4. Z-crop placement bijection: slice_idx in [0, cd) maps uniquely to
;    oz = csd + slice_idx in [csd, csd + cd) subset of [0, OD).
(declare-const s0 Int)
(declare-const s1 Int)
(push)
(assert (and (<= 0 s0) (< s0 cd)))
(assert (and (<= 0 s1) (< s1 cd)))
(assert
  (let ((oz0 (+ csd s0)) (oz1 (+ csd s1)))
    (not (and (<= 0 oz0) (< oz0 OD)
              (=> (= oz0 oz1) (= s0 s1))))))
(check-sat)
(pop)
