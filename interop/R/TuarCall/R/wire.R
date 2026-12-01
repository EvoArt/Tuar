# The interop wire format (docs/interop.md in the Tuar repository), written and read with binary
# connections. Little-endian; 64-bit integers are handled as pairs of 32-bit words because R
# has no 64-bit integer type.

.T <- list(NOTHING = 0L, BOOL = 1L, INT = 2L, FLOAT = 3L, STRING = 4L, SYMBOL = 5L, CHAR = 6L,
           ARRAY = 7L, TUPLE = 8L, NAMEDTUPLE = 9L, HANDLE = 10L, DATAFRAME = 11L, RANGE = 12L,
           MISSING = 13L)
.E <- list(ANY = 0L, BOOL = 1L, INT = 2L, FLOAT = 3L, STRING = 4L)
.OP <- list(EVAL = 1L, CALL = 2L, GETPROP = 3L, SHOW = 4L, RELEASE = 5L, ASSIGN = 6L, PROPNAMES = 7L)
.F_HANDLE <- 1L
.F_DISPLAY <- 2L
.RT_J <- 0L
.RT_JULIA <- 1L
.RT_R <- 2L

# ------------------------------------------------------------------------------- writing

w8 <- function(con, x) writeBin(as.raw(x), con)
w64 <- function(con, x) {
    # non-negative counts and ids (< 2^53)
    x <- as.double(x)
    hi <- floor(x / 4294967296)
    lo <- x - hi * 4294967296
    lo <- ifelse(lo >= 2147483648, lo - 4294967296, lo)
    writeBin(as.integer(rbind(lo, hi)), con, size = 4L, endian = "little")
}
wi64 <- function(con, x) {
    # R integers as Int64
    x <- as.integer(x)
    writeBin(as.vector(rbind(x, ifelse(x < 0L, -1L, 0L))), con, size = 4L, endian = "little")
}
wf64 <- function(con, x) writeBin(as.double(x), con, size = 8L, endian = "little")
wstr <- function(con, s) {
    b <- charToRaw(enc2utf8(s))
    w64(con, length(b))
    writeBin(b, con)
}
wstrs <- function(con, xs) for (s in xs) wstr(con, if (is.na(s)) "" else s)

encode_handle_r <- function(con, x) {
    id <- .register(x)
    w8(con, .T$HANDLE); w8(con, .RT_R); w64(con, id)
    w8(con, if (is.function(x)) 1L else 0L)
    wstr(con, class(x)[1])
}

encode_jobject <- function(con, o) {
    w8(con, .T$HANDLE); w8(con, .subset2(o, "owner")); w64(con, .subset2(o, "id"))
    w8(con, if (.subset2(o, "callable")) 1L else 0L)
    wstr(con, .subset2(o, "typename"))
}

array_header <- function(con, e, x) {
    w8(con, .T$ARRAY); w8(con, e)
    d <- dim(x)
    if (is.null(d)) d <- length(x)
    w64(con, length(d))
    for (k in d) w64(con, k)
}

# NA but not NaN (R's NaN is a value; NA is missing)
is_na <- function(x) if (is.double(x)) is.na(x) & !is.nan(x) else is.na(x)

# the element type of an atomic vector without NAs
elt_of <- function(x) {
    if (is.logical(x)) .E$BOOL
    else if (is.integer(x)) .E$INT
    else if (is.double(x)) .E$FLOAT
    else if (is.character(x)) .E$STRING
    else NULL
}

write_elts <- function(con, e, x) {
    if (e == .E$BOOL) writeBin(as.raw(as.integer(x)), con)
    else if (e == .E$INT) wi64(con, x)
    else if (e == .E$FLOAT) wf64(con, x)
    else wstrs(con, x)
}

encode_scalar <- function(con, x) {
    if (is_na(x)) return(w8(con, .T$MISSING))
    if (is.logical(x)) { w8(con, .T$BOOL); w8(con, as.integer(x)) }
    else if (is.integer(x)) { w8(con, .T$INT); wi64(con, x) }
    else if (is.double(x)) { w8(con, .T$FLOAT); wf64(con, x) }
    else { w8(con, .T$STRING); wstr(con, x) }
}

encode_atomic <- function(con, x) {
    if (is.factor(x)) x <- as.character(x)
    if (inherits(x, "Date")) x <- format(x)
    e <- elt_of(x)
    if (is.null(e)) return(encode_handle_r(con, x))
    if (length(x) == 1L && is.null(dim(x)) && !inherits(x, "AsIs")) return(encode_scalar(con, x))
    na <- is_na(x)
    if (any(na)) {
        # Vector{Any} with missing where R has NA
        array_header(con, .E$ANY, x)
        for (k in seq_along(x)) encode_scalar(con, x[[k]])
        return(invisible())
    }
    array_header(con, e, x)
    write_elts(con, e, x)
}

encode_dataframe <- function(con, x) {
    w8(con, .T$DATAFRAME)
    w64(con, length(x)); w64(con, nrow(x))
    for (n in names(x)) {
        wstr(con, n)
        col <- x[[n]]
        if (is.factor(col)) col <- as.character(col)
        if (inherits(col, "Date")) col <- format(col)
        e <- if (is.atomic(col)) elt_of(col) else NULL
        if (is.null(e)) {
            encode(con, as.list(col))
            w8(con, 0L)
            next
        }
        na <- is_na(col)
        if (any(na)) col[na] <- if (e == .E$STRING) "" else if (e == .E$BOOL) FALSE else 0
        array_header(con, e, as.vector(col))
        write_elts(con, e, col)
        if (any(na)) { w8(con, 1L); writeBin(as.raw(na), con) } else w8(con, 0L)
    }
}

# Encode an R value for Tuar.
encode <- function(con, x) {
    if (is.null(x)) return(w8(con, .T$NOTHING))
    if (inherits(x, "TuarObject")) return(encode_jobject(con, x))
    if (is.function(x) && !is.null(attr(x, "jobject"))) return(encode_jobject(con, attr(x, "jobject")))
    if (is.data.frame(x)) return(encode_dataframe(con, x))
    if (is.atomic(x) && !is.complex(x) && !is.raw(x)) return(encode_atomic(con, x))
    if (is.list(x) && !is.object(x)) {
        nm <- names(x)
        if (!is.null(nm) && length(x) > 0L && all(nzchar(nm))) {
            w8(con, .T$NAMEDTUPLE); w64(con, length(x))
            for (k in nm) wstr(con, k)
            for (v in x) encode(con, v)
        } else {
            w8(con, .T$ARRAY); w8(con, .E$ANY); w64(con, 1L); w64(con, length(x))
            for (v in x) encode(con, v)
        }
        return(invisible())
    }
    encode_handle_r(con, x)
}

# ------------------------------------------------------------------------------- reading

r8 <- function(con) as.integer(readBin(con, "raw", 1L))
r64 <- function(con, n = 1L) {
    v <- readBin(con, "integer", 2L * n, size = 4L, endian = "little")
    lo <- v[c(TRUE, FALSE)]; hi <- v[c(FALSE, TRUE)]
    lo <- ifelse(lo < 0, lo + 4294967296, lo)
    hi * 4294967296 + lo
}
# Int64 values: R integers when they all fit, else doubles
ri64 <- function(con, n = 1L) {
    v <- r64(con, n)  # the high word is read signed, so this is already the signed value
    if (all(abs(v) <= .Machine$integer.max)) as.integer(v) else v
}
rf64 <- function(con, n = 1L) readBin(con, "double", n, size = 8L, endian = "little")
rstr <- function(con) {
    n <- r64(con)
    if (n == 0) return("")
    s <- rawToChar(readBin(con, "raw", n))
    Encoding(s) <- "UTF-8"
    s
}

# Simplify a list of decoded elements to an atomic vector when every element is a scalar
# (nothing/missing become NA), as R users expect from a Tuar vector.
simplify <- function(xs) {
    if (length(xs) == 0L) return(xs)
    ok <- vapply(xs, function(v) is.null(v) || (is.atomic(v) && length(v) == 1L && is.null(attr(v, "class"))), TRUE)
    if (!all(ok)) return(xs)
    xs[vapply(xs, is.null, TRUE)] <- NA
    unlist(xs, use.names = FALSE)
}

decode_array <- function(con) {
    e <- r8(con)
    nd <- r64(con)
    dims <- if (nd > 0) r64(con, nd) else numeric(0)
    n <- prod(dims)
    x <- if (e == .E$BOOL) as.logical(as.integer(readBin(con, "raw", n)))
         else if (e == .E$INT) ri64(con, n)
         else if (e == .E$FLOAT) rf64(con, n)
         else if (e == .E$STRING) vapply(seq_len(n), function(i) rstr(con), "")
         else simplify(lapply(seq_len(n), function(i) decode(con)))
    if (length(dims) >= 2L) dim(x) <- dims
    x
}

decode_dataframe <- function(con) {
    ncol <- r64(con); nrow <- r64(con)
    cols <- vector("list", ncol)
    nms <- character(ncol)
    for (k in seq_len(ncol)) {
        nms[k] <- rstr(con)
        col <- decode(con)
        if (r8(con) == 1L) {
            m <- as.logical(as.integer(readBin(con, "raw", nrow)))
            col[m] <- NA
        }
        cols[[k]] <- col
    }
    names(cols) <- nms
    as.data.frame(cols, stringsAsFactors = FALSE, check.names = FALSE, optional = TRUE)
}

decode <- function(con) {
    t <- r8(con)
    switch(as.character(t),
        "0" = NULL,
        "13" = NA,
        "1" = r8(con) != 0L,
        "2" = ri64(con),
        "3" = rf64(con),
        "4" = rstr(con),
        "5" = rstr(con),
        "6" = intToUtf8(readBin(con, "integer", 1L, size = 4L, endian = "little")),
        "7" = decode_array(con),
        "8" = { n <- r64(con); lapply(seq_len(n), function(i) decode(con)) },
        "9" = {
            n <- r64(con)
            ks <- vapply(seq_len(n), function(i) rstr(con), "")
            vs <- lapply(seq_len(n), function(i) decode(con))
            names(vs) <- ks
            vs
        },
        "10" = {
            owner <- r8(con); id <- r64(con); flags <- r8(con); tname <- rstr(con)
            if (owner == .RT_R) .lookup(id) else jobject(id, owner, tname, bitwAnd(flags, 1L) != 0L)
        },
        "11" = decode_dataframe(con),
        "12" = {
            a <- ri64(con); s <- ri64(con); b <- ri64(con)
            if ((s > 0 && b < a) || (s < 0 && b > a)) integer(0) else seq(a, b, by = s)
        },
        stop("Tuar bridge: unknown value tag ", t))
}

# ----------------------------------------------------------------------- messages

new_msg <- function(op, flags = 0L) {
    con <- rawConnection(raw(0), "wb")
    w8(con, op); w8(con, flags)
    con
}
finish_msg <- function(con) {
    v <- rawConnectionValue(con)
    close(con)
    v
}
