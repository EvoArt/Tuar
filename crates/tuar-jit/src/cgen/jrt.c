/* jrt: the runtime of Tuar code compiled ahead of time to C. See jrt.h. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "jrt.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>

#ifdef JRT_R
#define R_NO_REMAP
#include <R.h>
#include <Rinternals.h>
#include <R_ext/BLAS.h>
#ifndef FCONE
#define FCONE
#endif
#endif

/* ------------------------------------------------------------------------------- allocation */

static void jrt_oom_default(void) {
#ifdef JRT_R
    Rf_error("Tuar: out of memory");
#else
    abort();
#endif
}
void (*jrt_oom)(void) = jrt_oom_default;

static void *jrt_malloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) jrt_oom();
    return p;
}

static size_t elt_size(int elt) { return elt == JRT_BOOL ? 1 : 8; }

static jarr *jrt_alloc(int elt, int64_t nd, int64_t d1, int64_t d2) {
    if (d1 < 0) d1 = 0;
    if (d2 < 0) d2 = 0;
    if (nd == 1) d2 = 1;
    jarr *a = (jarr *)jrt_malloc(sizeof(jarr));
    a->rc = 1;
    a->elt = elt;
    a->flags = 0;
    a->nd = nd;
    a->d1 = d1;
    a->d2 = d2;
    a->cap = d1 * d2;
    a->data = jrt_malloc((size_t)a->cap * elt_size(elt));
    return a;
}

void jrt_free(jarr *a) {
    if (!(a->flags & JRT_BORROWED)) free(a->data);
    free(a);
}

void jrt_release(jarr *a) {
    if (a) jrt_dec(a);
}

jarr *jrt_view_f(double *data, int64_t d1, int64_t d2, int nd) {
    jarr *a = (jarr *)jrt_malloc(sizeof(jarr));
    a->rc = 1;
    a->elt = JRT_F64;
    a->flags = JRT_BORROWED;
    a->nd = nd;
    a->d1 = d1;
    a->d2 = nd == 1 ? 1 : d2;
    a->cap = a->d1 * a->d2;
    a->data = data;
    return a;
}

jarr *jrt_new_f(int64_t d1, int64_t d2, int nd) { return jrt_alloc(JRT_F64, nd, d1, d2); }
jarr *jrt_new_i(int64_t n) { return jrt_alloc(JRT_I64, 1, n, 1); }
jarr *jrt_new_b(int64_t n) { return jrt_alloc(JRT_BOOL, 1, n, 1); }

jarr *jrt_copy(jarr *a) {
    jarr *b = jrt_alloc(a->elt, a->nd, a->d1, a->d2);
    memcpy(b->data, a->data, (size_t)JRT_LEN(a) * elt_size(a->elt));
    return b;
}

jarr *jrt_unique(jarr *a) {
    if (a->rc == 1 && !(a->flags & JRT_BORROWED)) return a;
    jarr *b = jrt_copy(a);
    jrt_dec(a);
    return b;
}

jarr *jrt_fill_f(int64_t nd, int64_t d1, int64_t d2, double x) {
    jarr *a = jrt_alloc(JRT_F64, nd, d1, d2);
    double *p = JRT_F(a);
    for (int64_t i = 0, n = JRT_LEN(a); i < n; i++) p[i] = x;
    return a;
}

jarr *jrt_fill_i(int64_t n, int64_t x) {
    jarr *a = jrt_alloc(JRT_I64, 1, n, 1);
    int64_t *p = JRT_I(a);
    for (int64_t i = 0; i < a->d1; i++) p[i] = x;
    return a;
}

jarr *jrt_fill_b(int64_t n, uint8_t x) {
    jarr *a = jrt_alloc(JRT_BOOL, 1, n, 1);
    memset(a->data, x ? 1 : 0, (size_t)a->d1);
    return a;
}

jarr *jrt_newvec(int elt, int64_t n) {
    jarr *a = jrt_alloc(elt, 1, n, 1);
    memset(a->data, 0, (size_t)a->d1 * elt_size(elt));
    return a;
}

void jrt_set_final(jctx *c, jarr *a) { c->final_ = a; }

void jrt_drop_final(jctx *c) {
    jarr *p = c->final_;
    c->final_ = NULL;
    if (p) jrt_dec(p);
}

/* ---------------------------------------------------------------------------------- context */

void jrt_init(jctx *c, size_t stack_budget) {
    char here;
    memset(c, 0, sizeof(*c));
    c->stack_limit = (uintptr_t)&here - (uintptr_t)stack_budget;
    c->unif = NULL;
    c->norm = NULL;
    jrt_seed(c, 42);
}

/* ------------------------------------------------------------------------------------ errors */

void jrt_trace(jctx *c, const char *fn, const char *file, int line) {
    if (c->nframes < JRT_MAX_FRAMES) {
        c->frames[c->nframes].fn = fn;
        c->frames[c->nframes].file = file;
        c->frames[c->nframes].line = line;
        c->nframes++;
    }
}

void jrt_raise(jctx *c, const char *fn, const char *file, int line, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->msg, sizeof c->msg, fmt, ap);
    va_end(ap);
    c->err = 1;
    c->nframes = 0;
    jrt_trace(c, fn, file, line);
}

/* Julia's `print(::Float64)`: shortest round-trip digits; positional for exponents in -4..5. */
void jrt_fmt_float(char *out, size_t n, double x) {
    if (x != x) {
        snprintf(out, n, "%s", "NaN");
        return;
    }
    if (isinf(x)) {
        snprintf(out, n, "%s", x > 0 ? "Inf" : "-Inf");
        return;
    }
    if (x == 0) {
        snprintf(out, n, "%s", signbit(x) ? "-0.0" : "0.0");
        return;
    }
    char buf[40];
    int p;
    for (p = 1; p <= 17; p++) {
        snprintf(buf, sizeof buf, "%.*e", p - 1, x);
        if (strtod(buf, NULL) == x) break;
    }
    /* buf = [-]d[.ddd]e[+-]xx */
    char digits[24];
    int nd = 0, neg = buf[0] == '-';
    const char *s = buf + neg;
    for (; *s && *s != 'e'; s++)
        if (*s >= '0' && *s <= '9') digits[nd++] = *s;
    digits[nd] = 0;
    int e = atoi(s + 1);
    char res[64];
    int k = 0;
    if (neg) res[k++] = '-';
    if (e > -5 && e < 6) {
        if (e >= 0) {
            if (nd > e + 1) {
                for (int i = 0; i < nd; i++) {
                    res[k++] = digits[i];
                    if (i == e) res[k++] = '.';
                }
            } else {
                for (int i = 0; i < nd; i++) res[k++] = digits[i];
                for (int i = 0; i < e + 1 - nd; i++) res[k++] = '0';
                res[k++] = '.';
                res[k++] = '0';
            }
        } else {
            res[k++] = '0';
            res[k++] = '.';
            for (int i = 0; i < -e - 1; i++) res[k++] = '0';
            for (int i = 0; i < nd; i++) res[k++] = digits[i];
        }
        res[k] = 0;
    } else {
        res[k++] = digits[0];
        res[k++] = '.';
        if (nd > 1)
            for (int i = 1; i < nd; i++) res[k++] = digits[i];
        else
            res[k++] = '0';
        res[k] = 0;
        char ex[16];
        snprintf(ex, sizeof ex, "e%d", e);
        strcat(res, ex);
    }
    snprintf(out, n, "%s", res);
}

static const char *arr_type(const jarr *a) {
    if (a->nd == 2) return a->elt == JRT_F64 ? "Matrix{Float64}" : a->elt == JRT_I64 ? "Matrix{Int64}" : "Matrix{Bool}";
    return a->elt == JRT_F64 ? "Vector{Float64}" : a->elt == JRT_I64 ? "Vector{Int64}" : "Vector{Bool}";
}

void jrt_raise_bounds(jctx *c, const char *fn, const char *file, int line, const jarr *a, int n, int64_t i, int64_t j) {
    char desc[64], idx[64];
    if (a->nd == 1)
        snprintf(desc, sizeof desc, "%" PRId64 "-element %s", (int64_t)a->d1, arr_type(a));
    else
        snprintf(desc, sizeof desc, "%" PRId64 "\xc3\x97%" PRId64 " %s", (int64_t)a->d1, (int64_t)a->d2, arr_type(a));
    if (n == 1)
        snprintf(idx, sizeof idx, "%" PRId64, (int64_t)i);
    else
        snprintf(idx, sizeof idx, "%" PRId64 ", %" PRId64, (int64_t)i, (int64_t)j);
    jrt_raise(c, fn, file, line, "BoundsError: attempt to access %s at index [%s]", desc, idx);
}

void jrt_raise_domain(jctx *c, const char *fn, const char *file, int line, const char *name, double x) {
    char s[40];
    jrt_fmt_float(s, sizeof s, x);
    jrt_raise(c, fn, file, line, "DomainError with %s:\n%s was called with an argument outside its real domain.", s, name);
}

int jrt_poll(jctx *c) {
    if (c->interrupted && c->interrupted()) return 1;
    return 0;
}

/* --------------------------------------------------------------------------- integer arithmetic */

int64_t jrt_powi(jctx *c, const char *fn, const char *file, int line, int64_t a, int64_t b) {
    if (b < 0) {
        if (a == 1) return 1;
        if (a == -1) return b % 2 == 0 ? 1 : -1;
        jrt_raise(c, fn, file, line, "DomainError with %" PRId64 ":\nCannot raise an integer x to a negative power %" PRId64
                  ".\nMake x or %" PRId64 " a float by adding a zero decimal (e.g., 2.0^%" PRId64 " or 2^%" PRId64
                  ".0 instead of 2^%" PRId64 ")or write 1/x^%" PRId64 ", float(x)^%" PRId64 ", x^float(%" PRId64 ") or (x//1)^%" PRId64 ".",
                  (int64_t)b, (int64_t)b, (int64_t)b, (int64_t)b, (int64_t)b, (int64_t)b, (int64_t)-b, (int64_t)b, (int64_t)b, (int64_t)b);
        return 0;
    }
    /* wrapping power by squaring (Rust's wrapping_pow on the low 32 bits of b, as the JIT) */
    uint64_t base = (uint64_t)a, r = 1;
    uint32_t e = (uint32_t)b;
    while (e) {
        if (e & 1) r *= base;
        e >>= 1;
        if (e) base *= base;
    }
    return (int64_t)r;
}

int64_t jrt_div(jctx *c, const char *fn, const char *file, int line, int64_t a, int64_t b) {
    if (b == 0) {
        jrt_raise(c, fn, file, line, "DivideError: integer division error");
        return 0;
    }
    if (b == -1) return jrt_neg(a);
    return a / b;
}

int64_t jrt_rem(jctx *c, const char *fn, const char *file, int line, int64_t a, int64_t b) {
    if (b == 0) {
        jrt_raise(c, fn, file, line, "DivideError: integer division error");
        return 0;
    }
    if (b == -1) return 0;
    return a % b;
}

double jrt_powf(jctx *c, const char *fn, const char *file, int line, double a, double b) {
    if (a < 0.0 && b != trunc(b) && isfinite(b)) {
        char s[40];
        jrt_fmt_float(s, sizeof s, a);
        jrt_raise(c, fn, file, line, "DomainError with %s:\nExponentiation yielding a complex result requires a complex argument.", s);
        return 0.0;
    }
    return jrt_pow(a, b);
}

int64_t jrt_factorial(jctx *c, const char *fn, const char *file, int line, int64_t n) {
    if (n < 0) {
        jrt_raise(c, fn, file, line, "DomainError with %" PRId64 ":\n`n` must not be negative.", (int64_t)n);
        return 0;
    }
    if (n > 20) {
        jrt_raise(c, fn, file, line, "OverflowError: %" PRId64 " is too large to look up in the table; consider using `factorial(big(%" PRId64 "))` instead", (int64_t)n,
                  (int64_t)n);
        return 0;
    }
    int64_t r = 1;
    for (int64_t i = 2; i <= n; i++) r *= i;
    return r;
}

/* ------------------------------------------------------------------------- float helpers */

static uint64_t bits(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    return u;
}
static double from_bits(uint64_t u) {
    double x;
    memcpy(&x, &u, 8);
    return x;
}

/* Julia's min/max: NaN propagates, -0.0 < 0.0 */
double jrt_fmin(double x, double y) {
    if (x != x || y != y) return x + y;
    if (x < y) return x;
    if (y < x) return y;
    return signbit(x) ? x : y;
}
double jrt_fmax(double x, double y) {
    if (x != x || y != y) return x + y;
    if (x > y) return x;
    if (y > x) return y;
    return signbit(x) ? y : x;
}

double jrt_eps(double x) {
    uint64_t e = (bits(x) >> 52) & 0x7ff;
    if (e == 0x7ff) return NAN;
    if (e >= 53) return from_bits((e - 52) << 52);
    int64_t s = (int64_t)e - 1;
    if (s < 0) s = 0;
    return from_bits((uint64_t)1 << s);
}

int jrt_isless(double x, double y) {
    return (!(x != x) && ((y != y) || x < y)) || (x == y && signbit(x) && !signbit(y));
}

double jrt_roundeven(double x) {
    double r = round(x); /* half away from zero */
    if (fabs(x - trunc(x)) == 0.5) r = 2.0 * round(x / 2.0);
    return r;
}

int64_t jrt_egal(double x, double y) { return bits(x) == bits(y); }

/* ------------------------------------------------------------------------------ math (Julia) */

#include "jrt_tables.h"

/* Correctly rounded fma without hardware support (musl src/math/fma.c, MIT). */
struct jrt_num {
    uint64_t m;
    int e;
    int sign;
};

static struct jrt_num jrt_normalize(double x) {
    uint64_t ix = bits(x);
    int e = (int)(ix >> 52);
    int sign = e & 0x800;
    e &= 0x7ff;
    if (!e) {
        ix = bits(x * 9223372036854775808.0); /* 0x1p63 */
        e = (int)(ix >> 52) & 0x7ff;
        e = e ? e - 63 : 0x800;
    }
    ix &= (1ull << 52) - 1;
    ix |= 1ull << 52;
    ix <<= 1;
    e -= 0x3ff + 52 + 1;
    struct jrt_num r = {ix, e, sign};
    return r;
}

static void jrt_mul128(uint64_t *hi, uint64_t *lo, uint64_t x, uint64_t y) {
    uint64_t t1, t2, t3;
    uint64_t xlo = (uint32_t)x, xhi = x >> 32;
    uint64_t ylo = (uint32_t)y, yhi = y >> 32;
    t1 = xlo * ylo;
    t2 = xlo * yhi + xhi * ylo;
    t3 = xhi * yhi;
    *lo = t1 + (t2 << 32);
    *hi = t3 + (t2 >> 32) + (t1 > *lo);
}

static int jrt_clz64(uint64_t x) {
#if defined(__GNUC__)
    return __builtin_clzll(x);
#else
    int n = 0;
    while (!(x & (1ull << 63))) {
        x <<= 1;
        n++;
    }
    return n;
#endif
}

#define JRT_ZEROINFNAN (0x7ff - 0x3ff - 52 - 1)

static double jrt_fma_soft(double x, double y, double z) {
    struct jrt_num nx = jrt_normalize(x), ny = jrt_normalize(y), nz = jrt_normalize(z);
    if (nx.e >= JRT_ZEROINFNAN || ny.e >= JRT_ZEROINFNAN) return x * y + z;
    if (nz.e >= JRT_ZEROINFNAN) {
        if (nz.e > JRT_ZEROINFNAN) /* z == 0 */
            return x * y + z;
        return z;
    }
    uint64_t rhi, rlo, zhi, zlo;
    jrt_mul128(&rhi, &rlo, nx.m, ny.m);
    int e = nx.e + ny.e;
    int d = nz.e - e;
    if (d > 0) {
        if (d < 64) {
            zlo = nz.m << d;
            zhi = nz.m >> (64 - d);
        } else {
            zlo = 0;
            zhi = nz.m;
            e = nz.e - 64;
            d -= 64;
            if (d == 0) {
            } else if (d < 64) {
                rlo = rhi << (64 - d) | rlo >> d | !!(rlo << (64 - d));
                rhi = rhi >> d;
            } else {
                rlo = 1;
                rhi = 0;
            }
        }
    } else {
        zhi = 0;
        d = -d;
        if (d == 0) {
            zlo = nz.m;
        } else if (d < 64) {
            zlo = nz.m >> d | !!(nz.m << (64 - d));
        } else {
            zlo = 1;
        }
    }
    int sign = nx.sign ^ ny.sign;
    int samesign = !(sign ^ nz.sign);
    int nonzero = 1;
    if (samesign) {
        rlo += zlo;
        rhi += zhi + (rlo < zlo);
    } else {
        uint64_t t = rlo;
        rlo -= zlo;
        rhi = rhi - zhi - (t < rlo);
        if (rhi >> 63) {
            rlo = 0 - rlo;
            rhi = 0 - rhi - !!rlo;
            sign = !sign;
        }
        nonzero = !!rhi;
    }
    if (nonzero) {
        e += 64;
        d = jrt_clz64(rhi) - 1;
        rhi = rhi << d | rlo >> (64 - d) | !!(rlo << d);
    } else if (rlo) {
        d = jrt_clz64(rlo) - 1;
        if (d < 0)
            rhi = rlo >> 1 | (rlo & 1);
        else
            rhi = rlo << d;
    } else {
        return x * y + z; /* exact +-0 */
    }
    e -= d;
    int64_t i = (int64_t)rhi;
    if (sign) i = -i;
    double r = (double)i;
    if (e < -1022 - 62) {
        if (e == -1022 - 63) {
            double c = 9223372036854775808.0;
            if (sign) c = -c;
            if (r == c) {
                /* min normal after rounding */
                return sign ? -2.2250738585072014e-308 : 2.2250738585072014e-308;
            }
            if (rhi << 53) {
                i = (int64_t)(rhi >> 1 | (rhi & 1) | 1ull << 62);
                if (sign) i = -i;
                r = (double)i;
                r = 2 * r - c;
            }
        } else {
            d = 10;
            i = (int64_t)((rhi >> d | !!(rhi << (64 - d))) << d);
            if (sign) i = -i;
            r = (double)i;
        }
    }
    return scalbn(r, e);
}

/* The math functions, generic over the FMA strategy: compiled once with hardware FMA and once
 * with the software fma (x86-64 without -mfma: chosen at run time, results are identical). */
#if defined(JRT_FORCE_SOFT_FMA)
/* tests: the software fma on every CPU (results must not change) */
#elif defined(__aarch64__) || defined(__FMA__) || defined(__ARM_FEATURE_FMA)
#define JRT_ALWAYS_FMA 1
#elif (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
#define JRT_DISPATCH 1
#endif

#if defined(__GNUC__)
#define JRT_UNUSED __attribute__((unused))
#else
#define JRT_UNUSED
#endif
#define JRT_CAT2(a, b) a##b
#define JRT_CAT(a, b) JRT_CAT2(a, b)

#if defined(JRT_ALWAYS_FMA) || defined(JRT_DISPATCH)
#define JRT_FMA(a, b, c) __builtin_fma(a, b, c)
#define JRT_SFX _hard
#ifdef JRT_DISPATCH
#define JRT_ATTR __attribute__((target("fma")))
#else
#define JRT_ATTR
#endif
#include "jrt_math.h"
#undef JRT_FMA
#undef JRT_SFX
#undef JRT_ATTR
#endif

#if !defined(JRT_ALWAYS_FMA)
#define JRT_FMA(a, b, c) jrt_fma_soft(a, b, c)
#define JRT_SFX _soft
#define JRT_ATTR
#include "jrt_math.h"
#undef JRT_FMA
#undef JRT_SFX
#undef JRT_ATTR
#endif

#if defined(JRT_ALWAYS_FMA)
#define JRT_PICK(f, args) return JRT_CAT(f, _hard) args
#elif defined(JRT_DISPATCH)
#include <cpuid.h>
/* FMA instructions and the OS saving the AVX registers (works with old gcc and with clang) */
static int jrt_has_fma(void) {
    static int s = 0;
    if (!s) {
        unsigned a, b, c, d;
        int ok = 0;
        if (__get_cpuid(1, &a, &b, &c, &d) && (c & (1u << 12)) && (c & (1u << 27)) && (c & (1u << 28))) {
            unsigned lo, hi;
            __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
            ok = (lo & 6) == 6;
        }
        s = ok ? 1 : 2;
    }
    return s == 1;
}
#define JRT_PICK(f, args)                                                                                                                  \
    if (jrt_has_fma()) return JRT_CAT(f, _hard) args;                                                                                      \
    return JRT_CAT(f, _soft) args
#else
#define JRT_PICK(f, args) return JRT_CAT(f, _soft) args
#endif

double jrt_fma(double a, double b, double c) {
#if defined(JRT_ALWAYS_FMA)
    return __builtin_fma(a, b, c);
#elif defined(JRT_DISPATCH)
    if (jrt_has_fma()) return jm_fma_hard(a, b, c);
    return jrt_fma_soft(a, b, c);
#else
    return jrt_fma_soft(a, b, c);
#endif
}
double jrt_log(double x) { JRT_PICK(jm_log, (x, 0)); }
double jrt_log2(double x) { JRT_PICK(jm_log, (x, 1)); }
double jrt_log10(double x) { JRT_PICK(jm_log, (x, 2)); }
double jrt_exp(double x) { JRT_PICK(jm_exp, (x, 0)); }
double jrt_exp2(double x) { JRT_PICK(jm_exp, (x, 1)); }
double jrt_exp10(double x) { JRT_PICK(jm_exp, (x, 2)); }
double jrt_log1p(double x) { JRT_PICK(jm_log1p, (x)); }
double jrt_expm1(double x) { JRT_PICK(jm_expm1, (x)); }
double jrt_pow(double x, double y) { JRT_PICK(jm_pow, (x, y)); }
double jrt_pow_int(double x, int64_t n) {
    switch (n) {
    case 0: return 1.0;
    case 1: return x;
    case 2: return x * x;
    case -1: return 1.0 / x;
    default: break;
    }
    JRT_PICK(jm_pow_int, (x, n));
}

double jrt_xlogy(double x, double y) {
    double r = x * jrt_log(y);
    return (x == 0.0 && !(y != y)) ? 0.0 : r;
}
double jrt_xlog1py(double x, double y) {
    double r = x * jrt_log1p(y);
    return (x == 0.0 && !(y != y)) ? 0.0 : r;
}
double jrt_logistic(double x) {
    double e = jrt_exp(x);
    if (x < -744.4400719213812) return 0.0;
    if (x > 36.7368005696771) return 1.0;
    return e / (1.0 + e);
}
double jrt_log1pexp(double x) {
    if (x < -745.1332191019412) return 0.0;
    if (x < -36.7368005696771) return jrt_exp(x);
    if (x < 18.021826694558577) return jrt_log1p(jrt_exp(x));
    if (x < 33.23111882352963) return x + jrt_exp(-x);
    return x;
}
double jrt_log1mexp(double x) {
    if (x < -0.6931471805599453) return jrt_log1p(-jrt_exp(x));
    return jrt_log(-jrt_expm1(x));
}
double jrt_logit(double x) { return jrt_log(x / (1.0 - x)); }
double jrt_sinpi(double x) { return sin(3.141592653589793 * x); }
double jrt_cospi(double x) { return cos(3.141592653589793 * x); }
double jrt_deg2rad(double x) { return x * (3.141592653589793 / 180.0); }
double jrt_rad2deg(double x) { return x * (180.0 / 3.141592653589793); }
double jrt_sqrt_nan(double x) { return x < 0.0 ? NAN : sqrt(x); }

/* ------------------------------------------------------------------------------- reductions */

static double pairwise(const double *x, int64_t n) {
    if (n == 0) return 0.0;
    if (n <= 1024) {
        double a0 = -0.0, a1 = -0.0, a2 = -0.0, a3 = -0.0;
        int64_t i = 0;
        for (; i + 4 <= n; i += 4) {
            a0 += x[i];
            a1 += x[i + 1];
            a2 += x[i + 2];
            a3 += x[i + 3];
        }
        double s = (a0 + a1) + (a2 + a3);
        for (; i < n; i++) s += x[i];
        return s;
    }
    int64_t mid = n / 2;
    return pairwise(x, mid) + pairwise(x + mid, n - mid);
}

double jrt_sum_f(const jarr *a) { return pairwise(JRT_F(a), JRT_LEN(a)); }
int64_t jrt_sum_i(const jarr *a) {
    uint64_t s = 0;
    for (int64_t i = 0, n = JRT_LEN(a); i < n; i++) s += (uint64_t)JRT_I(a)[i];
    return (int64_t)s;
}
int64_t jrt_count_b(const jarr *a) {
    int64_t s = 0;
    for (int64_t i = 0, n = JRT_LEN(a); i < n; i++) s += JRT_B(a)[i] != 0;
    return s;
}
double jrt_prod_f(const jarr *a) {
    double p = 1.0;
    for (int64_t i = 0, n = JRT_LEN(a); i < n; i++) p *= JRT_F(a)[i];
    return p;
}
int64_t jrt_prod_i(const jarr *a) {
    uint64_t p = 1;
    for (int64_t i = 0, n = JRT_LEN(a); i < n; i++) p *= (uint64_t)JRT_I(a)[i];
    return (int64_t)p;
}
double jrt_mean_f(const jarr *a) {
    int64_t n = JRT_LEN(a);
    return n == 0 ? NAN : pairwise(JRT_F(a), n) / (double)n;
}
double jrt_mean_i(const jarr *a) {
    int64_t n = JRT_LEN(a);
    if (n == 0) return NAN;
    double *t = (double *)jrt_malloc((size_t)n * sizeof(double));
    for (int64_t i = 0; i < n; i++) t[i] = (double)JRT_I(a)[i];
    double m = pairwise(t, n) / (double)n;
    free(t);
    return m;
}

static const char *EMPTY_REDUCE = "ArgumentError: reducing over an empty collection is not allowed; consider supplying `init` to the reducer";

double jrt_extreme_f(jctx *c, const char *fn, const char *file, int line, const jarr *a, int want_max) {
    int64_t n = JRT_LEN(a);
    if (n == 0) {
        jrt_raise(c, fn, file, line, "%s", EMPTY_REDUCE);
        return 0.0;
    }
    const double *x = JRT_F(a);
    double best = x[0];
    for (int64_t i = 1; i < n; i++) {
        double v = x[i];
        if (v != v) return v;
        if (want_max ? jrt_isless(best, v) : jrt_isless(v, best)) best = v;
    }
    return best;
}

int64_t jrt_extreme_i(jctx *c, const char *fn, const char *file, int line, const jarr *a, int want_max) {
    int64_t n = JRT_LEN(a);
    if (n == 0) {
        jrt_raise(c, fn, file, line, "%s", EMPTY_REDUCE);
        return 0;
    }
    const int64_t *x = JRT_I(a);
    int64_t best = x[0];
    for (int64_t i = 1; i < n; i++)
        if (want_max ? best < x[i] : x[i] < best) best = x[i];
    return best;
}

int64_t jrt_argext_f(jctx *c, const char *fn, const char *file, int line, const jarr *a, int want_max, double *val) {
    int64_t n = JRT_LEN(a);
    if (n == 0) {
        jrt_raise(c, fn, file, line, "ArgumentError: collection must be non-empty");
        return 0;
    }
    const double *x = JRT_F(a);
    int64_t bi = 0;
    for (int64_t i = 1; i < n; i++) {
        if (x[i] != x[i]) {
            bi = i;
            break;
        }
        if (want_max ? jrt_isless(x[bi], x[i]) : jrt_isless(x[i], x[bi])) bi = i;
    }
    *val = x[bi];
    return bi + 1;
}

int64_t jrt_argext_i(jctx *c, const char *fn, const char *file, int line, const jarr *a, int want_max, int64_t *val) {
    int64_t n = JRT_LEN(a);
    if (n == 0) {
        jrt_raise(c, fn, file, line, "ArgumentError: collection must be non-empty");
        return 0;
    }
    const int64_t *x = JRT_I(a);
    int64_t bi = 0;
    for (int64_t i = 1; i < n; i++)
        if (want_max ? x[bi] < x[i] : x[i] < x[bi]) bi = i;
    *val = x[bi];
    return bi + 1;
}

static int dot_check(jctx *c, const char *fn, const char *file, int line, const jarr *a, const jarr *b) {
    if (JRT_LEN(a) != JRT_LEN(b)) {
        jrt_raise(c, fn, file, line, "DimensionMismatch: first array has length %" PRId64 " which does not match the length of the second, %" PRId64 ".",
                  (int64_t)JRT_LEN(a), (int64_t)JRT_LEN(b));
        return 0;
    }
    return 1;
}

static double elt_f(const jarr *a, int64_t i) { return a->elt == JRT_F64 ? JRT_F(a)[i] : (double)JRT_I(a)[i]; }

double jrt_dot_f(jctx *c, const char *fn, const char *file, int line, const jarr *a, const jarr *b) {
    if (!dot_check(c, fn, file, line, a, b)) return 0.0;
    double s = 0.0;
    for (int64_t i = 0, n = JRT_LEN(a); i < n; i++) s += elt_f(a, i) * elt_f(b, i);
    return s;
}

int64_t jrt_dot_i(jctx *c, const char *fn, const char *file, int line, const jarr *a, const jarr *b) {
    if (!dot_check(c, fn, file, line, a, b)) return 0;
    uint64_t s = 0;
    for (int64_t i = 0, n = JRT_LEN(a); i < n; i++) s += (uint64_t)JRT_I(a)[i] * (uint64_t)JRT_I(b)[i];
    return (int64_t)s;
}

jarr *jrt_cumsum(const jarr *a) {
    int64_t n = JRT_LEN(a);
    jarr *r = jrt_alloc(a->elt, 1, n, 1);
    if (a->elt == JRT_F64) {
        double s = 0.0;
        for (int64_t i = 0; i < n; i++) JRT_F(r)[i] = (s = i ? s + JRT_F(a)[i] : JRT_F(a)[i]);
    } else {
        uint64_t s = 0;
        for (int64_t i = 0; i < n; i++) JRT_I(r)[i] = (int64_t)(s += (uint64_t)JRT_I(a)[i]);
    }
    return r;
}

jarr *jrt_reverse(const jarr *a) {
    int64_t n = JRT_LEN(a);
    jarr *r = jrt_alloc(a->elt, 1, n, 1);
    size_t w = elt_size(a->elt);
    for (int64_t i = 0; i < n; i++) memcpy((char *)r->data + i * w, (const char *)a->data + (n - 1 - i) * w, w);
    return r;
}

jarr *jrt_fill_inplace_f(jarr *a, double x) {
    for (int64_t i = 0, n = JRT_LEN(a); i < n; i++) JRT_F(a)[i] = x;
    return a;
}
jarr *jrt_fill_inplace_i(jarr *a, int64_t x) {
    for (int64_t i = 0, n = JRT_LEN(a); i < n; i++) JRT_I(a)[i] = x;
    return a;
}

static void grow(jarr *a, int64_t need) {
    if (need <= a->cap) return;
    int64_t cap = a->cap < 4 ? 4 : a->cap;
    while (cap < need) cap *= 2;
    void *p = realloc(a->data, (size_t)cap * elt_size(a->elt));
    if (!p) jrt_oom();
    a->data = p;
    a->cap = cap;
}

/* `a` is unique (not borrowed): the caller checked */
jarr *jrt_push_f(jarr *a, double x) {
    grow(a, a->d1 + 1);
    JRT_F(a)[a->d1++] = x;
    return a;
}
jarr *jrt_push_i(jarr *a, int64_t x) {
    grow(a, a->d1 + 1);
    JRT_I(a)[a->d1++] = x;
    return a;
}
jarr *jrt_append(jarr *a, const jarr *b) {
    int64_t n = JRT_LEN(b);
    grow(a, a->d1 + n);
    for (int64_t i = 0; i < n; i++) {
        if (a->elt == JRT_F64)
            JRT_F(a)[a->d1 + i] = elt_f(b, i);
        else
            JRT_I(a)[a->d1 + i] = JRT_I(b)[i];
    }
    a->d1 += n;
    return a;
}

/* ------------------------------------------------------------------------ array arithmetic */

static void shape_err(jctx *c, const char *fn, const char *file, int line, const jarr *a, const jarr *b) {
    if (a->nd == 1 && b->nd == 1)
        jrt_raise(c, fn, file, line, "DimensionMismatch: a has size (%" PRId64 ",), b has size (%" PRId64 ",), mismatch at dim 1", (int64_t)a->d1, (int64_t)b->d1);
    else
        jrt_raise(c, fn, file, line, "DimensionMismatch: dimensions must match: a has dims (Base.OneTo(%" PRId64 "), Base.OneTo(%" PRId64 ")), b has dims (Base.OneTo(%" PRId64 "), Base.OneTo(%" PRId64 ")), mismatch at %d",
                  (int64_t)a->d1, (int64_t)a->d2, (int64_t)b->d1, (int64_t)b->d2, a->d1 != b->d1 ? 1 : 2);
}

jarr *jrt_arr_addsub(jctx *c, const char *fn, const char *file, int line, const jarr *a, const jarr *b, int sub, int out_elt) {
    if (a->nd != b->nd || a->d1 != b->d1 || a->d2 != b->d2) {
        shape_err(c, fn, file, line, a, b);
        return NULL;
    }
    jarr *r = jrt_alloc(out_elt, a->nd, a->d1, a->d2);
    int64_t n = JRT_LEN(a);
    if (out_elt == JRT_I64) {
        for (int64_t i = 0; i < n; i++) JRT_I(r)[i] = sub ? jrt_sub(JRT_I(a)[i], JRT_I(b)[i]) : jrt_add(JRT_I(a)[i], JRT_I(b)[i]);
    } else {
        for (int64_t i = 0; i < n; i++) JRT_F(r)[i] = sub ? elt_f(a, i) - elt_f(b, i) : elt_f(a, i) + elt_f(b, i);
    }
    return r;
}

jarr *jrt_arr_scale(const jarr *a, double s, int div) {
    jarr *r = jrt_alloc(JRT_F64, a->nd, a->d1, a->d2);
    for (int64_t i = 0, n = JRT_LEN(a); i < n; i++) JRT_F(r)[i] = div ? elt_f(a, i) / s : elt_f(a, i) * s;
    return r;
}

jarr *jrt_arr_scale_i(const jarr *a, int64_t s) {
    jarr *r = jrt_alloc(JRT_I64, a->nd, a->d1, a->d2);
    for (int64_t i = 0, n = JRT_LEN(a); i < n; i++) JRT_I(r)[i] = jrt_mul(JRT_I(a)[i], s);
    return r;
}

static void mm_err(jctx *c, const char *fn, const char *file, int line, const jarr *A, const jarr *B) {
    jrt_raise(c, fn, file, line, "DimensionMismatch: matrix A has dimensions (%" PRId64 ", %" PRId64 "), matrix B has dimensions (%" PRId64 ", %" PRId64 ")", (int64_t)A->d1,
              (int64_t)A->d2, (int64_t)B->d1, (int64_t)B->d2);
}

#ifdef JRT_BLAS
#ifndef JRT_R
extern void dgemv_(const char *, const int *, const int *, const double *, const double *, const int *, const double *, const int *, const double *,
                   double *, const int *);
extern void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *, const double *, const int *, const double *,
                   const int *, const double *, double *, const int *);
#define F77_CALL(x) x##_
#define FCONE
#endif
#endif

/* C = op(A) * B for column-major A (m×k, or k×m when transposed) and B (k×n) */
static void gemm(int ta, int64_t m, int64_t n, int64_t k, const double *A, const double *B, double *C) {
#ifdef JRT_BLAS
    if (m > 0 && n > 0 && k > 0) {
        int im = (int)m, in = (int)n, ik = (int)k, one = 1, lda = ta ? (int)k : (int)m;
        double alpha = 1.0, beta = 0.0;
        if (n == 1)
            F77_CALL(dgemv)(ta ? "T" : "N", ta ? &ik : &im, ta ? &im : &ik, &alpha, A, &lda, B, &one, &beta, C, &one FCONE);
        else
            F77_CALL(dgemm)(ta ? "T" : "N", "N", &im, &in, &ik, &alpha, A, &lda, B, &ik, &beta, C, &im FCONE FCONE);
        return;
    }
#endif
    for (int64_t i = 0; i < m * n; i++) C[i] = 0.0;
    for (int64_t j = 0; j < n; j++) {
        if (ta) {
            for (int64_t i = 0; i < m; i++) {
                double s = 0.0;
                for (int64_t l = 0; l < k; l++) s += A[i * k + l] * B[j * k + l];
                C[j * m + i] = s;
            }
        } else {
            for (int64_t l = 0; l < k; l++) {
                double b = B[j * k + l];
                for (int64_t i = 0; i < m; i++) C[j * m + i] += A[l * m + i] * b;
            }
        }
    }
}

jarr *jrt_matvec(jctx *c, const char *fn, const char *file, int line, const jarr *A, const jarr *x) {
    if (A->d2 != x->d1) {
        mm_err(c, fn, file, line, A, x);
        return NULL;
    }
    jarr *r = jrt_alloc(JRT_F64, 1, A->d1, 1);
    gemm(0, A->d1, 1, A->d2, JRT_F(A), JRT_F(x), JRT_F(r));
    return r;
}

jarr *jrt_matmat(jctx *c, const char *fn, const char *file, int line, const jarr *A, const jarr *B) {
    if (A->d2 != B->d1) {
        mm_err(c, fn, file, line, A, B);
        return NULL;
    }
    jarr *r = jrt_alloc(JRT_F64, 2, A->d1, B->d2);
    gemm(0, A->d1, B->d2, A->d2, JRT_F(A), JRT_F(B), JRT_F(r));
    return r;
}

/* A' * x */
jarr *jrt_tmatvec(jctx *c, const char *fn, const char *file, int line, const jarr *A, const jarr *x) {
    if (A->d1 != x->d1) {
        jrt_raise(c, fn, file, line, "DimensionMismatch: matrix A has dimensions (%" PRId64 ", %" PRId64 "), matrix B has dimensions (%" PRId64 ", 1)", (int64_t)A->d2,
                  (int64_t)A->d1, (int64_t)x->d1);
        return NULL;
    }
    jarr *r = jrt_alloc(JRT_F64, 1, A->d2, 1);
    gemm(1, A->d2, 1, A->d1, JRT_F(A), JRT_F(x), JRT_F(r));
    return r;
}

/* A' * B (A a matrix or a vector) */
jarr *jrt_tmatmat(jctx *c, const char *fn, const char *file, int line, const jarr *A, const jarr *B) {
    if (A->d1 != B->d1) {
        jrt_raise(c, fn, file, line, "DimensionMismatch: matrix A has dimensions (%" PRId64 ", %" PRId64 "), matrix B has dimensions (%" PRId64 ", %" PRId64 ")", (int64_t)A->d2,
                  (int64_t)A->d1, (int64_t)B->d1, (int64_t)B->d2);
        return NULL;
    }
    jarr *r = jrt_alloc(JRT_F64, 2, A->d2, B->d2);
    gemm(1, A->d2, B->d2, A->d1, JRT_F(A), JRT_F(B), JRT_F(r));
    return r;
}

/* x'y of two vectors (`_tmul(x, y)`: the interpreter sums the products from -0.0, in order) */
double jrt_xtay(jctx *c, const char *fn, const char *file, int line, const jarr *x, const jarr *A, const jarr *y) {
    (void)A;
    if (x->d1 != y->d1) {
        jrt_raise(c, fn, file, line, "DimensionMismatch: first array has length %" PRId64 " which does not match the length of the second, %" PRId64,
                  (int64_t)x->d1, (int64_t)y->d1);
        return 0.0;
    }
    double s = -0.0;
    for (int64_t i = 0; i < x->d1; i++) s += elt_f(x, i) * elt_f(y, i);
    return s;
}

/* ------------------------------------------------------------------------------ random numbers */

static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static uint64_t xoshiro_next(uint64_t *s) {
    uint64_t r = rotl(s[0] + s[3], 23) + s[0];
    uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return r;
}

void jrt_seed(jctx *c, uint64_t seed) {
    /* splitmix64 */
    for (int i = 0; i < 4; i++) {
        uint64_t z = (seed += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        c->rng[i] = z ^ (z >> 31);
    }
}

double jrt_rand(jctx *c) {
    if (c->unif) return c->unif();
    return (double)(xoshiro_next(c->rng) >> 11) * 0x1.0p-53;
}

double jrt_randn(jctx *c) {
    if (c->norm) return c->norm();
    /* Marsaglia's polar method (the built-in generator is not Julia's stream) */
    for (;;) {
        double u = 2.0 * jrt_rand(c) - 1.0, v = 2.0 * jrt_rand(c) - 1.0, s = u * u + v * v;
        if (s > 0.0 && s < 1.0) return u * sqrt(-2.0 * jrt_log(s) / s);
    }
}

double jrt_randexp(jctx *c) { return -jrt_log1p(-jrt_rand(c)); }

jarr *jrt_rand_vec(jctx *c, int64_t n, int which) {
    jarr *r = jrt_alloc(JRT_F64, 1, n, 1);
    for (int64_t i = 0; i < r->d1; i++) JRT_F(r)[i] = which == 0 ? jrt_rand(c) : which == 1 ? jrt_randn(c) : jrt_randexp(c);
    return r;
}

jarr *jrt_rand_mat(jctx *c, int64_t m, int64_t n, int which) {
    jarr *r = jrt_alloc(JRT_F64, 2, m, n);
    for (int64_t i = 0; i < JRT_LEN(r); i++) JRT_F(r)[i] = which == 0 ? jrt_rand(c) : jrt_randn(c);
    return r;
}
