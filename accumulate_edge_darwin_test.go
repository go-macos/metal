package metal

import (
	"math"
	"math/bits"
	"math/rand"
	"testing"
)

// The input set of the exactness probe, shared by the GPU test and by the
// software accumulator below, so that what the model rejects is exactly what
// the hardware was shown.

// accCase is one pair of operands: A is accM x K, B is K x accN, row-major.
type accCase struct {
	pat  string
	m, K int
	a, b []int
}

// bound is the largest absolute value any partial sum can reach.
func (c accCase) bound() int64 { return int64(c.K) * int64(c.m) * int64(c.m) }

// window returns a value drawn from the 16 integers [m-15, m] (clipped at 1),
// of either parity, so that sums just below 2^24 have their low bits set.
func window(r *rand.Rand, m int) int {
	lo := m - 15
	if lo < 1 {
		lo = 1
	}
	return lo + r.Intn(m-lo+1)
}

// accEdgePatterns put the sums just below 2^24, with low bits set, in every
// type: the cases where a 23-bit accumulator has to round.
var accEdgePatterns = []accPattern{
	// All values positive near m: partial sums climb monotonically to ~K*m^2.
	{"edge-same-sign", func(r *rand.Rand, m, K int) ([]int, []int) {
		a, b := make([]int, accM*K), make([]int, K*accN)
		for i := range a {
			a[i] = window(r, m)
		}
		for i := range b {
			b[i] = window(r, m)
		}
		return a, b
	}},
	// B flips sign at K/2: partial sums rise to ~K/2*m^2 then fall back.
	{"edge-rise-fall", func(r *rand.Rand, m, K int) ([]int, []int) {
		a, b := make([]int, accM*K), make([]int, K*accN)
		for i := range a {
			a[i] = window(r, m)
		}
		for k := 0; k < K; k++ {
			for j := 0; j < accN; j++ {
				v := window(r, m)
				if k >= K/2 {
					v = -v
				}
				b[k*accN+j] = v
			}
		}
		return a, b
	}},
	// The sign of B flips at a column-dependent k: the sum drifts to a
	// column-dependent extremum and the final value differs per column.
	{"edge-sign-drift", func(r *rand.Rand, m, K int) ([]int, []int) {
		a, b := make([]int, accM*K), make([]int, K*accN)
		for i := range a {
			a[i] = window(r, m)
		}
		for k := 0; k < K; k++ {
			for j := 0; j < accN; j++ {
				v := window(r, m)
				if k >= K-1-j*K/(2*accN) {
					v = -v
				}
				b[k*accN+j] = v
			}
		}
		return a, b
	}},
}

// edgeMag is the largest magnitude <= maxMag with K*m^2 <= 2^24.
func edgeMag(ty accType, K int) int {
	m := int(math.Sqrt(float64(exact24) / float64(K)))
	for m > 1 && int64(K)*int64(m)*int64(m) > exact24 {
		m--
	}
	if m > ty.maxMag {
		m = ty.maxMag
	}
	return m
}

// accEach visits every operand pair the probe uses for ty, deterministically.
func accEach(ty accType, fn func(accCase)) {
	for _, pat := range accPatterns {
		rng := rand.New(rand.NewSource(20261201))
		for _, m := range ty.mags {
			for _, K := range accKs(m) {
				a, b := pat.gen(rng, m, K)
				fn(accCase{pat.name, m, K, a, b})
			}
		}
	}
	for _, pat := range accEdgePatterns {
		rng := rand.New(rand.NewSource(20261202))
		for K := 8; K <= accMaxK; K *= 2 {
			m := edgeMag(ty, K)
			a, b := pat.gen(rng, m, K)
			fn(accCase{pat.name, m, K, a, b})
		}
	}
}

// roundP rounds x to p significant bits, ties to even.
func roundP(x int64, p int) int64 {
	neg := x < 0
	u := uint64(x)
	if neg {
		u = uint64(-x)
	}
	n := bits.Len64(u)
	if n > p {
		sh := uint(n - p)
		q, rem, half := u>>sh, u&(1<<sh-1), uint64(1)<<(sh-1)
		if rem > half || (rem == half && q&1 == 1) {
			q++
		}
		u = q << sh
	}
	if neg {
		return -int64(u)
	}
	return int64(u)
}

// simAccumulate models a matrix unit whose accumulator keeps p significant
// bits, with exact products. blocked sums each 8-wide dot product first and
// then adds it to the accumulator; otherwise every product is added in turn.
func simAccumulate(c accCase, p int, blocked bool) []int64 {
	out := make([]int64, accM*accN)
	for i := 0; i < accM; i++ {
		for j := 0; j < accN; j++ {
			var acc int64
			for k0 := 0; k0 < c.K; k0 += 8 {
				var blk int64
				for k := k0; k < k0+8; k++ {
					prod := int64(c.a[i*c.K+k]) * int64(c.b[k*accN+j])
					if blocked {
						blk = roundP(blk+prod, p)
					} else {
						acc = roundP(acc+prod, p)
					}
				}
				if blocked {
					acc = roundP(acc+blk, p)
				}
			}
			out[i*accN+j] = acc
		}
	}
	return out
}

func simExact(c accCase, p int, blocked bool) bool {
	truth := accTruth(c.a, c.b, c.K)
	for i, v := range simAccumulate(c, p, blocked) {
		if v != truth[i] {
			return false
		}
	}
	return true
}

// TestTheProbeSeparatesA24BitAccumulatorFromA23BitOne is the proof that the
// input set the GPU test uses discriminates. A software accumulator with p
// significant bits (exact products, both summation orders) must be exact on
// every asserted case at p=24 and must fail at least one at p=23. Without the
// edge patterns, the blocked p=23 model passes every asserted case.
func TestTheProbeSeparatesA24BitAccumulatorFromA23BitOne(t *testing.T) {
	for _, blocked := range []bool{false, true} {
		for _, ty := range accTypes {
			failed23, failed23NoEdge := "", true
			accEach(ty, func(c accCase) {
				if c.bound() > exact24 {
					return
				}
				edge := len(c.pat) > 4 && c.pat[:5] == "edge-"
				if !simExact(c, 24, blocked) {
					t.Errorf("model p=24 blocked=%v is inexact on %s %s m=%d K=%d inside the bound", blocked, ty.name, c.pat, c.m, c.K)
				}
				if failed23 == "" && !simExact(c, 23, blocked) {
					failed23 = c.pat
				}
				if !edge && !simExact(c, 23, blocked) {
					failed23NoEdge = false
				}
			})
			if failed23 == "" {
				t.Errorf("%s blocked=%v: a 23-bit accumulator passes every asserted case: the probe cannot tell it from 24 bits", ty.name, blocked)
			} else {
				t.Logf("%s blocked=%v: p=23 first fails on %s (fails without the edge patterns: %v)", ty.name, blocked, failed23, !failed23NoEdge)
			}
		}
	}
}
