/* jrt: the runtime of Tuar code compiled ahead of time to C (`tuar build`).
 *
 * Generated code (`tuar_<lib>.c`) includes this header and links jrt.c. Nothing here depends on Tuar
 * itself: arrays with reference counts, errors, the math Tuar's interpreter and JIT use (ported so
 * results are bit-identical), reductions and linear algebra, and an RNG.
 *
 * Compile-time options:
 *   JRT_R      building inside an R package: R's RNG (set.seed), R's BLAS, interrupts via R.
 *   JRT_BLAS   use BLAS dgemv/dgemm for matrix products (JRT_R implies it).
 *
 * Part of Tuar (MIT licence). The math is ported from Julia's Base (MIT licence) and musl (MIT).
 */
#ifndef JRT_H
#define JRT_H

/* MinGW: its own printf, which has C99's 64-bit integer formats (the old msvcrt's does not). Before
 * any system header. */
#if defined(__MINGW32__) && !defined(__USE_MINGW_ANSI_STDIO)
#define __USE_MINGW_ANSI_STDIO 1
#endif

#include "jrt_config.h"

#include <stdint.h>
#include <stddef.h>

#if defined(JRT_R) && !defined(JRT_BLAS)
#define JRT_BLAS 1
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------------------------- arrays */

enum { JRT_F64 = 0, JRT_I64 = 1, JRT_BOOL = 2 };
enum { JRT_BORROWED = 1 };

/* A reference-counted array (column-major). `data` holds `cap` elements of `elt`
 * (double, int64_t or uint8_t). A borrowed array views memory it does not own (an R vector):
 * it is never written (copy on write) and its data is never freed. */
typedef struct jarr {
    int64_t rc;
    int32_t elt;
    int32_t flags;
    void *data;
    int64_t nd;     /* 1 or 2 */
    int64_t d1, d2; /* d2 is 1 for vectors */
    int64_t cap;
} jarr;

#define JRT_LEN(a) ((a)->d1 * (a)->d2)
#define JRT_F(a) ((double *)(a)->data)
#define JRT_I(a) ((int64_t *)(a)->data)
#define JRT_B(a) ((uint8_t *)(a)->data)

/* --------------------------------------------------------------------------------- context */

typedef struct jrt_frame {
    const char *fn;
    const char *file;
    int line;
} jrt_frame;

#define JRT_MAX_FRAMES 16

typedef struct jctx {
    /* nonzero after an error: the message and the stack trace (innermost first) */
    int err;
    char msg[1024];
    int nframes;
    jrt_frame frames[JRT_MAX_FRAMES];
    /* in-out functions that raise hand back their argument's final value here */
    jarr *final_;
    /* recursion: native code reports a stack overflow below this address */
    uintptr_t stack_limit;
    /* polled every 2^20 loop iterations; nonzero = interrupt (InterruptException) */
    int (*interrupted)(void);
    uint32_t tick;
    /* random numbers: hooks (R's unif_rand/norm_rand) or the built-in Xoshiro256++ */
    double (*unif)(void);
    double (*norm)(void);
    uint64_t rng[4];
} jctx;

/* Prepare a context for calls from the current thread (stack budget in bytes). */
void jrt_init(jctx *c, size_t stack_budget);
/* Seed the built-in generator. */
void jrt_seed(jctx *c, uint64_t seed);
/* Out of memory: called by allocations (default: abort). R builds call Rf_error. */
extern void (*jrt_oom)(void);

/* Arrays for callers of compiled code. `jrt_view_*` borrow `data` (not copied, never written,
 * never freed); the others allocate. Release with `jrt_release`. */
jarr *jrt_view_f(double *data, int64_t d1, int64_t d2, int nd);
jarr *jrt_new_f(int64_t d1, int64_t d2, int nd);
jarr *jrt_new_i(int64_t n);
jarr *jrt_new_b(int64_t n);
void jrt_release(jarr *a);

/* ----------------------------------------------------------------------- used by generated code */

void jrt_raise(jctx *c, const char *fn, const char *file, int line, const char *fmt, ...);
void jrt_trace(jctx *c, const char *fn, const char *file, int line);
void jrt_raise_bounds(jctx *c, const char *fn, const char *file, int line, const jarr *a, int n, int64_t i, int64_t j);
void jrt_raise_domain(jctx *c, const char *fn, const char *file, int line, const char *name, double x);
int jrt_poll(jctx *c);
void jrt_fmt_float(char *out, size_t n, double x);

static inline void jrt_inc(jarr *a) { a->rc++; }
void jrt_free(jarr *a);
static inline void jrt_dec(jarr *a) {
    if (--a->rc == 0) jrt_free(a);
}
jarr *jrt_unique(jarr *a);
jarr *jrt_fill_f(int64_t nd, int64_t d1, int64_t d2, double x);
jarr *jrt_fill_i(int64_t n, int64_t x);
jarr *jrt_fill_b(int64_t n, uint8_t x);
jarr *jrt_newvec(int elt, int64_t n);
jarr *jrt_copy(jarr *a);
void jrt_set_final(jctx *c, jarr *a);
void jrt_drop_final(jctx *c);

/* integer arithmetic with Julia's semantics (wrapping; errors set c->err) */
int64_t jrt_powi(jctx *c, const char *fn, const char *file, int line, int64_t a, int64_t b);
int64_t jrt_div(jctx *c, const char *fn, const char *file, int line, int64_t a, int64_t b);
int64_t jrt_rem(jctx *c, const char *fn, const char *file, int line, int64_t a, int64_t b);
double jrt_powf(jctx *c, const char *fn, const char *file, int line, double a, double b);
static inline int64_t jrt_add(int64_t a, int64_t b) { return (int64_t)((uint64_t)a + (uint64_t)b); }
static inline int64_t jrt_sub(int64_t a, int64_t b) { return (int64_t)((uint64_t)a - (uint64_t)b); }
static inline int64_t jrt_mul(int64_t a, int64_t b) { return (int64_t)((uint64_t)a * (uint64_t)b); }
static inline int64_t jrt_neg(int64_t a) { return (int64_t)(0 - (uint64_t)a); }
static inline int64_t jrt_absi(int64_t a) { return a < 0 ? jrt_neg(a) : a; }

/* floating point helpers with Julia's semantics */
double jrt_fmin(double x, double y);
double jrt_fmax(double x, double y);
double jrt_eps(double x);
int jrt_isless(double x, double y);
double jrt_roundeven(double x);
int64_t jrt_egal(double x, double y);

/* elementary functions (bit-identical to Tuar's interpreter and JIT) */
double jrt_fma(double a, double b, double c);
double jrt_exp(double x);
double jrt_exp2(double x);
double jrt_exp10(double x);
double jrt_expm1(double x);
double jrt_log(double x);
double jrt_log2(double x);
double jrt_log10(double x);
double jrt_log1p(double x);
double jrt_pow(double x, double y);
double jrt_pow_int(double x, int64_t n);
double jrt_xlogy(double x, double y);
double jrt_xlog1py(double x, double y);
double jrt_logistic(double x);
double jrt_log1pexp(double x);
double jrt_log1mexp(double x);
double jrt_logit(double x);
double jrt_sinpi(double x);
double jrt_cospi(double x);
double jrt_deg2rad(double x);
double jrt_rad2deg(double x);
double jrt_sqrt_nan(double x);

/* reductions and array functions */
double jrt_sum_f(const jarr *a);
int64_t jrt_sum_i(const jarr *a);
int64_t jrt_count_b(const jarr *a);
double jrt_prod_f(const jarr *a);
int64_t jrt_prod_i(const jarr *a);
double jrt_mean_f(const jarr *a);
double jrt_mean_i(const jarr *a);
double jrt_extreme_f(jctx *c, const char *fn, const char *file, int line, const jarr *a, int want_max);
int64_t jrt_extreme_i(jctx *c, const char *fn, const char *file, int line, const jarr *a, int want_max);
int64_t jrt_argext_f(jctx *c, const char *fn, const char *file, int line, const jarr *a, int want_max, double *val);
int64_t jrt_argext_i(jctx *c, const char *fn, const char *file, int line, const jarr *a, int want_max, int64_t *val);
double jrt_dot_f(jctx *c, const char *fn, const char *file, int line, const jarr *a, const jarr *b);
int64_t jrt_dot_i(jctx *c, const char *fn, const char *file, int line, const jarr *a, const jarr *b);
jarr *jrt_cumsum(const jarr *a);
jarr *jrt_reverse(const jarr *a);
jarr *jrt_fill_inplace_f(jarr *a, double x);
jarr *jrt_fill_inplace_i(jarr *a, int64_t x);
jarr *jrt_push_f(jarr *a, double x);
jarr *jrt_push_i(jarr *a, int64_t x);
jarr *jrt_append(jarr *a, const jarr *b);
int64_t jrt_factorial(jctx *c, const char *fn, const char *file, int line, int64_t n);

/* array arithmetic (results are new arrays; NULL with c->err set on a shape mismatch) */
jarr *jrt_arr_addsub(jctx *c, const char *fn, const char *file, int line, const jarr *a, const jarr *b, int sub, int out_elt);
jarr *jrt_arr_scale(const jarr *a, double s, int div);
jarr *jrt_arr_scale_i(const jarr *a, int64_t s);
jarr *jrt_matvec(jctx *c, const char *fn, const char *file, int line, const jarr *A, const jarr *x);
jarr *jrt_matmat(jctx *c, const char *fn, const char *file, int line, const jarr *A, const jarr *B);
jarr *jrt_tmatvec(jctx *c, const char *fn, const char *file, int line, const jarr *A, const jarr *x);
jarr *jrt_tmatmat(jctx *c, const char *fn, const char *file, int line, const jarr *A, const jarr *B);
double jrt_xtay(jctx *c, const char *fn, const char *file, int line, const jarr *x, const jarr *A, const jarr *y);

/* random numbers */
double jrt_rand(jctx *c);
double jrt_randn(jctx *c);
double jrt_randexp(jctx *c);
jarr *jrt_rand_vec(jctx *c, int64_t n, int which);
jarr *jrt_rand_mat(jctx *c, int64_t m, int64_t n, int which);

#ifdef __cplusplus
}
#endif
#endif
