; Z3 proof of bounds safety, reduction coverage, and shift invariance for
; nhwc_instnorm_leaky_bias(_res)_vec4 (src/musclemap_mlx/network.py).
(set-logic ALL)

(declare-const N Int)
(declare-const H Int)
(declare-const W Int)
(declare-const C4 Int)
(declare-const tg_x Int)
(assert (>= N 1))
(assert (>= H 1))
(assert (>= W 1))
(assert (>= C4 16))
(assert (or (= tg_x 8) (= tg_x 16)))

(define-fun HW () Int (* H W))
(define-fun grid_x () Int (* (div (+ C4 tg_x (- 1)) tg_x) tg_x))

; 1. Shared memory sh[32][16] bounds during reduction strides {16, 8, 4, 2, 1}.
(declare-const c4 Int)
(declare-const tx Int)
(declare-const ty Int)
(declare-const stride Int)
(push)
(assert (and (<= 0 c4) (< c4 grid_x)))
(assert (= tx (mod c4 tg_x)))
(assert (and (<= 0 ty) (< ty 32)))
(assert (or (= stride 16) (= stride 8) (= stride 4) (= stride 2) (= stride 1)))
(assert (not (and (<= 0 ty) (< ty 32)
                  (<= 0 tx) (< tx 16)
                  (=> (< ty stride) (and (<= 0 (+ ty stride)) (< (+ ty stride) 32))))))
(check-sat)
(pop)

; 2. Every valid channel c4 < C4 is covered by grid_x.
(declare-const target_c4 Int)
(push)
(assert (and (<= 0 target_c4) (< target_c4 C4)))
(assert (not (and (<= 0 target_c4) (< target_c4 grid_x))))
(check-sat)
(pop)

; 3. Strided loop over HW: every element hw in [0, HW) is visited by a unique ty in [0, 32).
(declare-const hw Int)
(declare-const ty2 Int)
(push)
(assert (and (<= 0 hw) (< hw HW)))
(assert (and (<= 0 ty2) (< ty2 32)))
(assert (not (let ((ty_hit (mod hw 32)))
               (and (<= 0 ty_hit) (< ty_hit 32)
                    (= (mod (- hw ty_hit) 32) 0)
                    (=> (= (mod (- hw ty2) 32) 0) (= ty2 ty_hit))))))
(check-sat)
(pop)

; 4. Exact algebraic invariance under DC shift and bias cancellation (over reals).
(declare-const x0 Real)
(declare-const x1 Real)
(declare-const x2 Real)
(declare-const x3 Real)
(declare-const b Real)
(declare-const dc Real)
(declare-const eps Real)
(assert (> eps 0.0))

(define-fun shift_val ((y0 Real) (bias Real)) Real (+ y0 bias))
(define-fun mean_rel ((y0 Real) (y1 Real) (y2 Real) (y3 Real) (bias Real)) Real
  (/ (+ (- (+ y0 bias) (shift_val y0 bias))
        (- (+ y1 bias) (shift_val y0 bias))
        (- (+ y2 bias) (shift_val y0 bias))
        (- (+ y3 bias) (shift_val y0 bias)))
     4.0))

(define-fun centered ((yk Real) (y0 Real) (bias Real) (mr Real)) Real
  (- (- (+ yk bias) (shift_val y0 bias)) mr))

(define-fun raw_mean ((y0 Real) (y1 Real) (y2 Real) (y3 Real)) Real
  (/ (+ y0 y1 y2 y3) 4.0))

(push)
(assert
  (let ((mr0 (mean_rel x0 x1 x2 x3 b))
        (mr1 (mean_rel (+ x0 dc) (+ x1 dc) (+ x2 dc) (+ x3 dc) b))
        (rm (raw_mean x0 x1 x2 x3)))
    (not (and (= (centered x0 x0 b mr0) (- x0 rm))
              (= (centered x1 x0 b mr0) (- x1 rm))
              (= (centered (+ x0 dc) (+ x0 dc) b mr1) (- x0 rm))
              (= (centered (+ x1 dc) (+ x0 dc) b mr1) (- x1 rm))))))
(check-sat)
(pop)

; 5. Variance + eps is always strictly positive (no division by zero before rsqrt).
(push)
(assert
  (let ((mr (mean_rel x0 x1 x2 x3 b)))
    (let ((d0 (centered x0 x0 b mr))
          (d1 (centered x1 x0 b mr))
          (d2 (centered x2 x0 b mr))
          (d3 (centered x3 x0 b mr)))
      (<= (+ (/ (+ (* d0 d0) (* d1 d1) (* d2 d2) (* d3 d3)) 4.0) eps) 0.0))))
(check-sat)
(pop)
