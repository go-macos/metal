package metal

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"sort"
	"strings"
	"testing"
)

// Ozaki scheme II (FP64 GEMM emulated by low-precision GEMMs on residues,
// recombined by the Chinese Remainder Theorem) is viable on a GPU only if its
// matrix unit adds small integers in a FLOAT accumulator without rounding:
// Mazumder, Calotoiu and Hoefler, arXiv 2609.37693v1, section III-C (the
// exactness condition: partial sums within [-2^24, 2^24] stay exact in FP32)
// and section VIII-D. The kernel below uses simdgroup_multiply_accumulate of
// the Metal Shading Language Specification, section 6.8 "SIMD-Group Matrix
// Functions" (6.8.1 load/store, 6.8.2 Table 6.10 multiply-accumulate).
//
// This is a measurement of the hardware, not a benchmark. It asserts exact
// equality with the int64 product wherever K*max|a|*max|b| <= 2^24 (every
// partial sum is then an integer within the FP32 exact range, whatever the
// summation order), and only LOGS what happens beyond that bound.

const accKernel = `
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct P { uint K; uint N; };
kernel void mm(device const TYPE *A [[buffer(0)]], device const TYPE *B [[buffer(1)]],
               device float *C [[buffer(2)]], constant P &p [[buffer(3)]],
               uint tid [[thread_position_in_grid]]) {
    uint sg = tid / 32;                  // one 8x8 output tile per SIMD-group
    uint tilesN = p.N / 8;
    uint ti = sg / tilesN, tj = sg % tilesN;
    simdgroup_matrix<float,8,8> acc = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for (uint k = 0; k < p.K; k += 8) {
        simdgroup_matrix<TYPE,8,8> a, b;
        simdgroup_load(a, A, p.K, ulong2(k, ti * 8));
        simdgroup_load(b, B, p.N, ulong2(tj * 8, k));
        simdgroup_multiply_accumulate(acc, a, b, acc);
    }
    simdgroup_store(acc, C, p.N, ulong2(tj * 8, ti * 8));
}`

type accParams struct{ K, N uint32 }

const (
	accM    = 16 // 2 x 2 output tiles, so tile indexing is tested too
	accN    = 16
	accMaxK = 1 << 16
	exact24 = int64(1) << 24
)

// accType describes one input element type: how big it is, how an integer is
// written into it, and the largest magnitude it holds exactly.
type accType struct {
	name   string
	msl    string
	size   int
	put    func(b []byte, v int)
	maxMag int
	mags   []int
}

// half bits of an integer with |v| <= 2048 (exactly representable, no
// subnormals involved): rebuilt from the float32 bits.
func halfBits(v int) uint16 {
	if v == 0 {
		return 0
	}
	f := math.Float32bits(float32(v))
	sign := uint16(f>>16) & 0x8000
	exp := int((f>>23)&0xff) - 127 + 15
	man := uint16((f & 0x7fffff) >> 13)
	return sign | uint16(exp)<<10 | man
}

var accTypes = []accType{
	{"half", "half", 2, func(b []byte, v int) { binary.LittleEndian.PutUint16(b, halfBits(v)) }, 2048,
		[]int{2048, 1448, 1024, 512, 256, 64, 16, 4, 1}},
	{"bfloat", "bfloat", 2, func(b []byte, v int) { binary.LittleEndian.PutUint16(b, uint16(math.Float32bits(float32(v))>>16)) }, 256,
		[]int{256, 181, 128, 64, 16, 4, 1}},
	{"float", "float", 4, func(b []byte, v int) { binary.LittleEndian.PutUint32(b, math.Float32bits(float32(v))) }, 1 << 24,
		[]int{4096, 2048, 1024, 256, 64, 16, 4, 1}},
}

type accPattern struct {
	name string
	gen  func(r *rand.Rand, m, K int) (a, b []int)
}

var accPatterns = []accPattern{
	// Every entry at maximum magnitude: partial sums grow monotonically to K*m^2.
	{"max", func(_ *rand.Rand, m, K int) ([]int, []int) {
		a, b := make([]int, accM*K), make([]int, K*accN)
		for i := range a {
			a[i] = m
		}
		for i := range b {
			b[i] = m
		}
		return a, b
	}},
	// A at +m, B of random sign at magnitude m.
	{"mixed", func(r *rand.Rand, m, K int) ([]int, []int) {
		a, b := make([]int, accM*K), make([]int, K*accN)
		for i := range a {
			a[i] = m
		}
		for i := range b {
			b[i] = m * (2*r.Intn(2) - 1)
		}
		return a, b
	}},
	// Uniform random integers in [-m, m] in both operands.
	{"random", func(r *rand.Rand, m, K int) ([]int, []int) {
		a, b := make([]int, accM*K), make([]int, K*accN)
		for i := range a {
			a[i] = r.Intn(2*m+1) - m
		}
		for i := range b {
			b[i] = r.Intn(2*m+1) - m
		}
		return a, b
	}},
}

// accKs returns the inner dimensions to try for magnitude m: powers of two,
// plus the multiples of 8 straddling K*m^2 = 2^24.
func accKs(m int) []int {
	set := map[int]bool{}
	for k := 8; k <= accMaxK; k *= 2 {
		set[k] = true
	}
	kc := int(exact24 / int64(m*m))
	for _, k := range []int{kc / 8 * 8, kc/8*8 + 8, kc/8*8 + 16} {
		if k >= 8 && k <= accMaxK {
			set[k] = true
		}
	}
	ks := make([]int, 0, len(set))
	for k := range set {
		ks = append(ks, k)
	}
	sort.Ints(ks)
	return ks
}

type accRunner struct {
	d    *Device
	pipe *Pipeline
	ty   accType
}

// multiply runs C = A*B on the GPU and returns C as the float32 the
// accumulator produced.
func (r *accRunner) multiply(t *testing.T, a, b []int, K int) []float32 {
	t.Helper()
	ba, err := r.d.NewBuffer(len(a) * r.ty.size)
	if err != nil {
		t.Fatal(err)
	}
	defer ba.Close()
	bb, err := r.d.NewBuffer(len(b) * r.ty.size)
	if err != nil {
		t.Fatal(err)
	}
	defer bb.Close()
	bc, err := r.d.NewBuffer(accM * accN * 4)
	if err != nil {
		t.Fatal(err)
	}
	defer bc.Close()
	ma, mb := ba.Bytes(), bb.Bytes()
	for i, v := range a {
		r.ty.put(ma[i*r.ty.size:], v)
	}
	for i, v := range b {
		r.ty.put(mb[i*r.ty.size:], v)
	}
	p := accParams{uint32(K), accN}
	tiles := (accM / 8) * (accN / 8)
	if err := r.d.Run(func(e *Encoder) {
		e.Use(r.pipe)
		e.Buffer(0, ba)
		e.Buffer(1, bb)
		e.Buffer(2, bc)
		Constant(e, 3, &p)
		e.Dispatch(tiles * 32)
	}); err != nil {
		t.Fatal(err)
	}
	mc := bc.Bytes()
	out := make([]float32, accM*accN)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(mc[i*4:]))
	}
	return out
}

// truth is the exact int64 product.
func accTruth(a, b []int, K int) []int64 {
	c := make([]int64, accM*accN)
	for i := 0; i < accM; i++ {
		for j := 0; j < accN; j++ {
			var s int64
			for k := 0; k < K; k++ {
				s += int64(a[i*K+k]) * int64(b[k*accN+j])
			}
			c[i*accN+j] = s
		}
	}
	return c
}

// accMismatches counts the entries where got is not exactly truth.
func accMismatches(got []float32, truth []int64) (n int, first int) {
	first = -1
	for i, g := range got {
		if float64(g) != float64(truth[i]) {
			if first < 0 {
				first = i
			}
			n++
		}
	}
	return n, first
}

func accRunnerFor(t *testing.T, d *Device, ty accType) *accRunner {
	t.Helper()
	lib, err := d.Compile(strings.ReplaceAll(accKernel, "TYPE", ty.msl))
	if err != nil {
		t.Skipf("%s: the kernel does not compile on this GPU/OS: %v", ty.name, err)
	}
	t.Cleanup(lib.Close)
	pipe, err := lib.Pipeline("mm")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(pipe.Close)
	return &accRunner{d: d, pipe: pipe, ty: ty}
}

func TestSimdgroupMatrixAccumulatesSmallIntegersExactly(t *testing.T) {
	d := device(t)
	t.Logf("GPU: %s", d.Name())
	for _, ty := range accTypes {
		t.Run(ty.name, func(t *testing.T) {
			r := accRunnerFor(t, d, ty)
			var maxExact int64 // largest K*m^2 seen exact over all runs
			for _, pat := range accPatterns {
				rng := rand.New(rand.NewSource(20261201))
				var report []string
				for _, m := range ty.mags {
					if m > ty.maxMag {
						continue
					}
					firstBad := -1
					for _, K := range accKs(m) {
						a, b := pat.gen(rng, m, K)
						got := r.multiply(t, a, b, K)
						bad, at := accMismatches(got, accTruth(a, b, K))
						bound := int64(K) * int64(m) * int64(m)
						if bound <= exact24 {
							if bad != 0 {
								t.Errorf("%s %s m=%d K=%d bound=%d <= 2^24: %d/%d entries inexact (first at %d: got %v)",
									ty.name, pat.name, m, K, bound, bad, len(got), at, got[at])
							}
						} else if bad != 0 && firstBad < 0 {
							firstBad = K
						}
						if bad == 0 && bound > maxExact {
							maxExact = bound
						}
					}
					if firstBad < 0 {
						report = append(report, fmt.Sprintf("m=%d:none", m))
					} else {
						report = append(report, fmt.Sprintf("m=%d:K=%d(bound %d)", m, firstBad, int64(firstBad)*int64(m)*int64(m)))
					}
				}
				t.Logf("%s/%s first inexact K beyond the 2^24 bound: %s", ty.name, pat.name, strings.Join(report, " "))
			}
			t.Logf("%s: largest K*m^2 observed exact = %d (2^%.2f)", ty.name, maxExact, math.Log2(float64(maxExact)))
		})
	}
}

// TestTheExactnessComparisonCanFail proves the probe is not vacuous: first the
// comparison itself, then the hardware path with float inputs whose single
// product (4097^2 = 16785409) needs 25 bits and so cannot be held in FP32.
func TestTheExactnessComparisonCanFail(t *testing.T) {
	got := []float32{float32(16777217)} // rounds to 2^24
	if n, _ := accMismatches(got, []int64{16777217}); n != 1 {
		t.Fatalf("a value above 2^24 was not detected as inexact (%d mismatches)", n)
	}
	d := device(t)
	r := accRunnerFor(t, d, accTypes[2])
	const K, m = 8, 4097
	a, b := accPatterns[0].gen(nil, m, K)
	got = r.multiply(t, a, b, K)
	truth := accTruth(a, b, K)
	if n, _ := accMismatches(got, truth); n == 0 {
		t.Fatalf("float inputs %d (product above 2^24): the GPU result equals the int64 truth, so the probe cannot see inexactness", m)
	}
	t.Logf("control: m=%d K=%d gives %v for truth %d (inexact, as it must be)", m, K, got[0], truth[0])
}
