/* Elementary functions ported from Julia's Base (MIT licence) via Tuar's jmath.rs, generic over the
 * FMA strategy: jrt.c includes this file once per strategy with JRT_FMA, JRT_SFX and JRT_ATTR
 * defined. `base`: 0 = e, 1 = 2, 2 = 10. */

#define JM(name) JRT_CAT(name, JRT_SFX)

static JRT_ATTR JRT_UNUSED double JM(jm_fma)(double a, double b, double c) { return JRT_FMA(a, b, c); }

static JRT_ATTR inline void JM(jm_hilo)(int base, double *hi, double *lo) {
    if (base == 0) {
        *hi = 1.0;
        *lo = 0.0;
    } else if (base == 1) {
        *hi = 1.4426950408889634;
        *lo = 2.0355273740931033e-17;
    } else {
        *hi = 0.4342944819032518;
        *lo = 1.098319650216765e-17;
    }
}

static JRT_ATTR inline double JM(jm_log_proc1)(double y, double mf, double big_f, double f, int base) {
    int64_t jp = (int64_t)(128.0 * big_f) - 128;
    double hi = JRT_T_LOG[jp][0], lo = JRT_T_LOG[jp][1];
    double l_hi = mf * 0.6931471805601177 + hi;
    double l_lo = mf * -1.7239444525614835e-13 + lo;
    double u = (2.0 * f) / (y + big_f);
    double v = u * u;
    double q = u * v * JRT_FMA(v, 0.012500053168098584, 0.08333333333303913);
    double m_hi, m_lo;
    JM(jm_hilo)(base, &m_hi, &m_lo);
    return JRT_FMA(m_hi, l_hi, JRT_FMA(m_hi, u + (q + l_lo), m_lo * l_hi));
}

static JRT_ATTR inline double JM(jm_log_proc2)(double f, int base) {
    double g = 1.0 / (2.0 + f);
    double u = 2.0 * f * g;
    double v = u * u;
    double q = u * v * JRT_FMA(v, JRT_FMA(v, JRT_FMA(v, 0.0004348877777076146, 0.0022321399879194482), 0.012500000003771751), 0.08333333333333179);
    double m_hi, m_lo;
    JM(jm_hilo)(base, &m_hi, &m_lo);
    return JRT_FMA(m_hi, u, JRT_FMA(m_lo, u, m_hi * JRT_FMA(JRT_FMA(-u, f, 2.0 * (f - u)), g, q)));
}

static JRT_ATTR double JM(jm_log)(double x, int base) {
    if (x > 0.0) {
        if (x == INFINITY) return x;
        if (0.9394130628134757 < x && x < 1.0644944589178595) return JM(jm_log_proc2)(x - 1.0, base);
        uint64_t xu = bits(x);
        int64_t m = (int64_t)((xu >> 52) & 0x07ff);
        if (m == 0) {
            x *= 1.8014398509481984e16;
            xu = bits(x);
            m = (int64_t)((xu >> 52) & 0x07ff) - 54;
        }
        m -= 1023;
        double y = from_bits((xu & 0x000fffffffffffffull) | 0x3ff0000000000000ull);
        double mf = (double)m;
        double big_f = (y + 3.5184372088832e13) - 3.5184372088832e13;
        double f = y - big_f;
        return JM(jm_log_proc1)(y, mf, big_f, f, base);
    } else if (x == 0.0) {
        return -INFINITY;
    }
    return NAN;
}

#define JM_MAGIC_ROUND 6.755399441055744e15

static JRT_ATTR double JM(jm_exp)(double x, int base) {
    double max_exp, min_exp, subnorm_exp, inv, lu, ll, c0, c1, c2, c3;
    if (base == 0) {
        max_exp = 709.7827128933841; min_exp = -745.1332191019412; subnorm_exp = 708.3964185322641; inv = 369.3299304675746;
        lu = -0.002707606173999011; ll = -6.327543041662719e-14;
        c0 = 0.9999999999999912; c1 = 0.4999999999999997; c2 = 0.1666666857598779; c3 = 0.04166666857598777;
    } else if (base == 1) {
        max_exp = 1024.0; min_exp = -1075.0; subnorm_exp = 1022.0; inv = 256.0; lu = -0.00390625; ll = 0.0;
        c0 = 0.6931471805599393; c1 = 0.24022650695910058; c2 = 0.05550411502333161; c3 = 0.009618129548366803;
    } else {
        max_exp = 308.25471555991675; min_exp = -323.60724533877976; subnorm_exp = 307.6526555685887; inv = 850.4135922911647;
        lu = -0.0011758984204561784; ll = -1.0624811566412999e-13;
        c0 = 2.3025850929940255; c1 = 2.6509490552391974; c2 = 2.034678825384765; c3 = 1.1712552025835192;
    }
    double n_float = JRT_FMA(x, inv, JM_MAGIC_ROUND);
    int32_t n = (int32_t)(uint32_t)bits(n_float);
    n_float = n_float - JM_MAGIC_ROUND;
    double r = JRT_FMA(n_float, lu, x);
    r = JRT_FMA(n_float, ll, r);
    int32_t k = n >> 8;
    uint64_t j = JRT_J_TABLE[n & 255];
    double ju = from_bits(0x3FF0000000000000ull | (j & (UINT64_MAX >> 12)));
    double jl = from_bits(0x3C00000000000000ull | (j >> 8));
    double p = JRT_FMA(r, JRT_FMA(r, JRT_FMA(r, c3, c2), c1), c0);
    double kern = r * p;
    double small_part = JRT_FMA(ju, kern, jl) + ju;
    if (!(fabs(x) <= subnorm_exp)) {
        if (x != x) return x;
        if (x >= max_exp) return INFINITY;
        if (x <= min_exp) return 0.0;
        if (k <= -53) {
            uint64_t twopk = ((uint64_t)(int64_t)k + 53) << 52;
            return from_bits(twopk + bits(small_part)) * from_bits(0x3CA0000000000000ull);
        }
    }
    uint64_t twopk = (uint64_t)(int64_t)k << 52;
    return from_bits(twopk + bits(small_part));
}

static JRT_ATTR double JM(jm_log1p)(double x) {
    if (x > -1.0) {
        if (x == INFINITY) return x;
        if (-1.1102230246251565e-16 < x && x < 1.1102230246251565e-16) return x;
        if (-0.06058693718652422 < x && x < 0.06449445891785943) return JM(jm_log_proc2)(x, 0);
        double z = 1.0 + x;
        uint64_t zu = bits(z);
        double s = from_bits(0x7fe0000000000000ull - (zu & 0xfff0000000000000ull));
        int64_t m = (int64_t)((zu >> 52) & 0x07ff) - 1023;
        double c = m > 0 ? 1.0 - (z - x) : x - (z - 1.0);
        double y = from_bits((zu & 0x000fffffffffffffull) | 0x3ff0000000000000ull);
        double mf = (double)m;
        double big_f = (y + 3.5184372088832e13) - 3.5184372088832e13;
        double f = (y - big_f) + c * s;
        return JM(jm_log_proc1)(y, mf, big_f, f, 0);
    } else if (x == -1.0) {
        return -INFINITY;
    }
    return NAN;
}

static JRT_ATTR double JM(jm_expm1)(double x) {
    if (x >= -0.2876820724517809 && x <= 0.22314355131420976) {
        static const double P[9] = {0.16666666666666632, 0.04166666666666556, 0.008333333333401227, 0.001388888889068783, 0.00019841269447671544,
                                    2.480157691845342e-5, 2.7558212415361945e-6, 2.758218402815439e-7, 2.4360682937111612e-8};
        double p = P[8];
        for (int i = 7; i >= 0; i--) p = JRT_FMA(x, p, P[i]);
        double hi = p, lo = 0.0;
        const double pis[2] = {0.5, 1.0};
        for (int i = 0; i < 2; i++) {
            double pi = pis[i];
            double prod = hi * x;
            double err = JRT_FMA(hi, x, -prod);
            hi = pi + prod;
            lo = JRT_FMA(lo, x, prod - (hi - pi) + err);
        }
        return JRT_FMA(x, hi, x * lo);
    }
    if (!(fabs(x) <= 37.42994775023705)) {
        if (x != x) return x;
        if (x > 709.7827128933841) return INFINITY;
        if (x < -37.42994775023705) return -1.0;
    }
    double n_float = JRT_FMA(x, 369.3299304675746, JM_MAGIC_ROUND);
    int32_t n = (int32_t)(uint32_t)bits(n_float);
    n_float = n_float - JM_MAGIC_ROUND;
    double r = JRT_FMA(n_float, -0.002707606173999011, x);
    r = JRT_FMA(n_float, -6.327543041662719e-14, r);
    int64_t k = (int64_t)(n >> 8);
    uint64_t j = JRT_J_TABLE[n & 255];
    double ju = from_bits(0x3FF0000000000000ull | (j & (UINT64_MAX >> 12)));
    double jl = from_bits(0x3C00000000000000ull | (j >> 8));
    double p = r * JRT_FMA(r, JRT_FMA(r, JRT_FMA(r, 0.04166666857598777, 0.1666666857598779), 0.4999999999999997), 0.9999999999999912);
    double twopk = from_bits((uint64_t)(1023 + k) << 52);
    double twopnk = from_bits((uint64_t)(1023 - k) << 52);
    if (k >= 106) return from_bits((uint64_t)(1022 + k) << 52) * (ju + JRT_FMA(ju, p, jl)) * 2.0;
    if (k >= 53) return twopk * (ju + JRT_FMA(ju, p, jl - twopnk));
    if (k <= -2) return twopk * (ju + JRT_FMA(ju, p, jl)) - 1.0;
    return twopk * ((ju - twopnk) + JRT_FMA(ju, p, jl));
}

static JRT_ATTR inline void JM(jm_two_mul)(double x, double y, double *hi, double *lo) {
    double xy = x * y;
    *hi = xy;
    *lo = JRT_FMA(x, y, -xy);
}

static JRT_ATTR double JM(jm_pow_int)(double x, int64_t n) {
    if (n == 0) return 1.0;
    double y = 1.0, xnlo = 0.0, ynlo = 0.0;
    if (n == 3) return x * x * x;
    if (n < 0) {
        double rx = 1.0 / x;
        if (n == -2) return rx * rx;
        if (isfinite(x)) xnlo = -JRT_FMA(x, rx, -1.0) * rx;
        x = rx;
        n = (int64_t)(0 - (uint64_t)n);
    }
    uint64_t un = (uint64_t)n;
    while (un > 1) {
        if (un & 1) {
            double err = JRT_FMA(y, xnlo, x * ynlo);
            double a, b;
            JM(jm_two_mul)(x, y, &a, &b);
            y = a;
            ynlo = b + err;
        }
        double err = x * 2.0 * xnlo;
        double a, b;
        JM(jm_two_mul)(x, x, &a, &b);
        x = a;
        xnlo = b + err;
        un >>= 1;
    }
    double err = JRT_FMA(y, xnlo, x * ynlo);
    if (isfinite(x) && isfinite(err)) return JRT_FMA(x, y, err);
    return x * y;
}

static JRT_ATTR void JM(jm_log_ext)(uint64_t xu, double *ohi, double *olo) {
    int64_t tmp = (int64_t)(xu - 0x3fe6955500000000ull);
    double z = from_bits(xu - ((uint64_t)tmp & 0xfff0000000000000ull));
    double k = (double)(tmp >> 52);
    int idx = (int)((tmp >> 45) & 127);
    uint64_t t = JRT_T_LOG_COMPACT[idx][0];
    double logctail = from_bits(JRT_T_LOG_COMPACT[idx][1]);
    double invc = from_bits(((t & 0xff) | 0x1ff00) << 45);
    double logc = from_bits(t & ~(uint64_t)0xff);
    double r = JRT_FMA(z, invc, -1.0);
    double t1 = JRT_FMA(k, 0.6931471805598903, logc);
    double t2 = t1 + r;
    double lo1 = JRT_FMA(k, 5.497923018708371e-14, logctail);
    double lo2 = t1 - t2 + r;
    double ar = -0.5 * r;
    double ar2, lo3;
    JM(jm_two_mul)(r, ar, &ar2, &lo3);
    double hi = t2 + ar2;
    double lo4 = t2 - hi + ar2;
    static const double c[6] = {-0.6666666666666679, 0.5000000000000007, -0.3999999997661988, 0.33333333317438696, -0.28572740711487526, 0.25001038159188854};
    double p = c[5];
    for (int i = 4; i >= 0; i--) p = JRT_FMA(r, p, c[i]);
    double lo = lo1 + lo2 + lo3 + JRT_FMA(r * ar2, p, lo4);
    *ohi = hi;
    *olo = lo;
}

static JRT_ATTR double JM(jm_exp_lo)(double x, double xlo) {
    double n_float = JRT_FMA(x, 369.3299304675746, JM_MAGIC_ROUND);
    int32_t n = (int32_t)(uint32_t)bits(n_float);
    n_float = n_float - JM_MAGIC_ROUND;
    double r = JRT_FMA(n_float, -0.002707606173999011, x);
    r = JRT_FMA(n_float, -6.327543041662719e-14, r);
    int32_t k = n >> 8;
    uint64_t j = JRT_J_TABLE[n & 255];
    double ju = from_bits(0x3FF0000000000000ull | (j & (UINT64_MAX >> 12)));
    double jl = from_bits(0x3C00000000000000ull | (j >> 8));
    double kern = r * JRT_FMA(r, JRT_FMA(r, JRT_FMA(r, 0.04166666857598777, 0.1666666857598779), 0.4999999999999997), 0.9999999999999912);
    double very_small = JRT_FMA(kern, ju * xlo, jl);
    double hi = 1.0 + kern;
    double lo = (1.0 - hi) + kern;
    double small_part = JRT_FMA(ju, hi, JRT_FMA(ju, lo + xlo, very_small));
    if (!(fabs(x) <= 708.3964185322641)) {
        if (x != x) return x;
        if (x >= 709.7827128933841) return INFINITY;
        if (x <= -745.1332191019412) return 0.0;
        if (k <= -53) {
            uint64_t twopk = ((uint64_t)(int64_t)k + 53) << 52;
            return from_bits(twopk + bits(small_part)) * from_bits(0x3CA0000000000000ull);
        }
    }
    uint64_t twopk = (uint64_t)(int64_t)k << 52;
    return from_bits(twopk + bits(small_part));
}

static JRT_ATTR double JM(jm_pow)(double x, double y) {
    uint64_t xu = bits(x);
    if (xu == bits(1.0)) return 1.0;
    if (!(fabs(y) < 6.917529027641082e18)) {
        if (y != y) return y;
        y = (y > 0 ? 1.0 : -1.0) * 6.917529027641082e18;
    }
    int64_t yint = (int64_t)y;
    if (y == (double)yint) return JM(jm_pow_int)(x, yint);
    if ((2 * xu) == 0) return y > 0.0 ? 0.0 : INFINITY;
    if (x < 0.0) return NAN;
    if (!isfinite(x)) return (y > 0.0 || x != x) ? x : 0.0;
    if (xu < (1ull << 52)) {
        xu = bits(x * 4503599627370496.0);
        xu &= ~(1ull << 63);
        xu = xu - (52ull << 52);
    }
    double logxhi, logxlo, xyhi, xylo;
    JM(jm_log_ext)(xu, &logxhi, &logxlo);
    JM(jm_two_mul)(logxhi, y, &xyhi, &xylo);
    xylo = JRT_FMA(logxlo, y, xylo);
    double hi = xyhi + xylo;
    return JM(jm_exp_lo)(hi, xylo - (hi - xyhi));
}

#undef JM
