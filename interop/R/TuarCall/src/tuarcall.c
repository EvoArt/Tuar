/* TuarCall: the only C in the package. Loads the Tuar library (tuarembed) at run time and exposes its
 * message API to R; the wire format and the event loop are in R (R/wire.R, R/tuarcall.R). */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

typedef int (*init_t)(const char *, char **);
typedef int (*send_t)(const uint8_t *, size_t, int);
typedef int (*recv_t)(int, uint8_t **, size_t *);
typedef void (*free_t)(uint8_t *, size_t);
typedef void (*freestr_t)(char *);
typedef void (*void_t)(void);
typedef uint32_t (*ver_t)(void);

static send_t p_send = NULL;
static recv_t p_recv = NULL;
static free_t p_free = NULL;
static void_t p_interrupt = NULL;

static void *sym(void *h, const char *name) {
#ifdef _WIN32
    void *p = (void *)GetProcAddress((HMODULE)h, name);
#else
    void *p = dlsym(h, name);
#endif
    if (!p) Rf_error("the Tuar library has no symbol %s (is it an old build?)", name);
    return p;
}

/* .Call("jcall_load", path, opts): load the library, start Tuar; returns the wire version. */
SEXP jcall_load(SEXP path, SEXP opts) {
    if (p_send) return Rf_ScalarInteger(-1);
    const char *p = Rf_translateCharUTF8(STRING_ELT(path, 0));
#ifdef _WIN32
    int n = MultiByteToWideChar(CP_UTF8, 0, p, -1, NULL, 0);
    wchar_t *w = (wchar_t *)R_alloc(n, sizeof(wchar_t));
    MultiByteToWideChar(CP_UTF8, 0, p, -1, w, n);
    void *h = (void *)LoadLibraryExW(w, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!h) Rf_error("cannot load the Tuar library %s (Windows error %lu)", p, (unsigned long)GetLastError());
#else
    void *h = dlopen(p, RTLD_NOW | RTLD_LOCAL);
    if (!h) Rf_error("cannot load the Tuar library: %s", dlerror());
#endif
    init_t init = (init_t)sym(h, "tuarembed_init");
    freestr_t freestr = (freestr_t)sym(h, "tuarembed_free_str");
    ver_t ver = (ver_t)sym(h, "tuarembed_wire_version");
    send_t s = (send_t)sym(h, "tuarembed_send");
    recv_t r = (recv_t)sym(h, "tuarembed_recv");
    free_t f = (free_t)sym(h, "tuarembed_free");
    void_t i = (void_t)sym(h, "tuarembed_interrupt");
    char *err = NULL;
    if (init(Rf_translateCharUTF8(STRING_ELT(opts, 0)), &err) != 0) {
        char msg[1024];
        snprintf(msg, sizeof msg, "%s", err ? err : "unknown error");
        if (err) freestr(err);
        Rf_error("Tuar failed to start: %s", msg);
    }
    p_send = s;
    p_recv = r;
    p_free = f;
    p_interrupt = i;
    return Rf_ScalarInteger((int)ver());
}

/* .Call("jcall_send", raw, kind) */
SEXP jcall_send(SEXP msg, SEXP kind) {
    if (!p_send) Rf_error("Tuar is not running (call tuar_setup())");
    if (p_send(RAW(msg), (size_t)XLENGTH(msg), Rf_asInteger(kind)) != 0) Rf_error("Tuar is not running");
    return R_NilValue;
}

/* .Call("jcall_recv", timeout_ms) -> list(kind, raw or NULL) */
SEXP jcall_recv(SEXP timeout) {
    if (!p_recv) Rf_error("Tuar is not running (call tuar_setup())");
    uint8_t *buf = NULL;
    size_t len = 0;
    int k = p_recv(Rf_asInteger(timeout), &buf, &len);
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(out, 0, Rf_ScalarInteger(k));
    if (k > 0) {
        SEXP r = Rf_allocVector(RAWSXP, (R_xlen_t)len);
        SET_VECTOR_ELT(out, 1, r);
        if (len) memcpy(RAW(r), buf, len);
        p_free(buf, len);
    }
    UNPROTECT(1);
    return out;
}

SEXP jcall_interrupt(void) {
    if (p_interrupt) p_interrupt();
    return R_NilValue;
}

SEXP jcall_loaded(void) { return Rf_ScalarLogical(p_send != NULL); }

static const R_CallMethodDef calls[] = {
    {"jcall_load", (DL_FUNC)&jcall_load, 2},
    {"jcall_send", (DL_FUNC)&jcall_send, 2},
    {"jcall_recv", (DL_FUNC)&jcall_recv, 1},
    {"jcall_interrupt", (DL_FUNC)&jcall_interrupt, 0},
    {"jcall_loaded", (DL_FUNC)&jcall_loaded, 0},
    {NULL, NULL, 0}};

void R_init_TuarCall(DllInfo *dll) {
    R_registerRoutines(dll, NULL, calls, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
}
