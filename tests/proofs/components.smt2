; Z3 proof of int16<->uint16 bijection and bounding-box raster-order invariance
; for keep_largest_components (src/musclemap_mlx/geometry.py).
(set-logic QF_NIA)

; 1. int16 <-> uint16 index mapping:
;    view_u16(L) = L if L >= 0 else L + 65536
;    decode_i16(idx) = idx if idx < 32768 else idx - 65536
(define-fun view_u16 ((L Int)) Int (ite (>= L 0) L (+ L 65536)))
(define-fun decode_i16 ((idx Int)) Int (ite (< idx 32768) idx (- idx 65536)))

(declare-const L1 Int)
(declare-const L2 Int)
(push)
(assert (and (<= -32768 L1) (<= L1 32767) (not (= L1 0))))
(assert (and (<= -32768 L2) (<= L2 32767) (not (= L2 0))))
(assert (not (and (<= 1 (view_u16 L1)) (<= (view_u16 L1) 65535)
                  (= (decode_i16 (view_u16 L1)) L1)
                  (=> (= (view_u16 L1) (view_u16 L2)) (= L1 L2)))))
(check-sat)
(pop)

; 2. Mixed-radix order equivalence (1D step):
;    For 0 <= b1, b2 < B, a1*B + b1 < a2*B + b2 iff (a1 < a2 \/ (a1 = a2 /\ b1 < b2)).
;    Applying this to (z, y) and then ((z, y), x) proves full-volume raster order
;    is strictly equivalent to box-local raster order (since z - z0, y - y0, x - x0
;    are strictly order-preserving translations!).
(declare-const B Int)
(declare-const a1 Int)
(declare-const a2 Int)
(declare-const b1 Int)
(declare-const b2 Int)
(push)
(assert (>= B 1))
(assert (and (<= 0 b1) (< b1 B) (<= 0 b2) (< b2 B)))
(assert (not (= (< (+ (* a1 B) b1) (+ (* a2 B) b2))
                (or (< a1 a2) (and (= a1 a2) (< b1 b2))))))
(check-sat)
(pop)

; 3. Order preservation under bounding-box translation (z - z0, y - y0, x - x0):
(declare-const D Int)
(declare-const H Int)
(declare-const W Int)
(declare-const z0 Int)
(declare-const z1 Int)
(declare-const y0 Int)
(declare-const y1 Int)
(declare-const x0 Int)
(declare-const x1 Int)
(declare-const az Int)
(declare-const ay Int)
(declare-const ax Int)
(declare-const bz Int)
(declare-const by Int)
(declare-const bx Int)
(push)
(assert (and (<= 0 z0) (< z0 z1) (<= z1 D)))
(assert (and (<= 0 y0) (< y0 y1) (<= y1 H)))
(assert (and (<= 0 x0) (< x0 x1) (<= x1 W)))
(assert (and (<= z0 az) (< az z1) (<= y0 ay) (< ay y1) (<= x0 ax) (< ax x1)))
(assert (and (<= z0 bz) (< bz z1) (<= y0 by) (< by y1) (<= x0 bx) (< bx x1)))
(assert
  (not
    (= (or (< az bz) (and (= az bz) (< ay by)) (and (= az bz) (= ay by) (< ax bx)))
       (or (< (- az z0) (- bz z0))
           (and (= (- az z0) (- bz z0)) (< (- ay y0) (- by y0)))
           (and (= (- az z0) (- bz z0)) (= (- ay y0) (- by y0)) (< (- ax x0) (- bx x0)))))))
(check-sat)
(pop)
