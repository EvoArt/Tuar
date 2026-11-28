# JCall: R calling J (in the same process, through the jembed library).

.state <- new.env(parent = emptyenv())
.state$started <- FALSE
.state$objects <- new.env(parent = emptyenv())   # R objects held by J: id -> object
.state$counts <- new.env(parent = emptyenv())
.state$next_id <- 1
.state$pending <- numeric(0)                      # J handles R no longer uses

# ------------------------------------------------------------------- R objects held by J

.register <- function(x) {
    id <- .state$next_id
    .state$next_id <- id + 1
    assign(format(id, scientific = FALSE), x, envir = .state$objects)
    id
}
.lookup <- function(id) {
    if (id == 0) return(globalenv())
    key <- format(id, scientific = FALSE)
    if (!exists(key, envir = .state$objects, inherits = FALSE)) stop("R object #", id, " was already released")
    get(key, envir = .state$objects, inherits = FALSE)
}
.release <- function(id) {
    key <- format(id, scientific = FALSE)
    if (exists(key, envir = .state$objects, inherits = FALSE)) rm(list = key, envir = .state$objects)
}

# ------------------------------------------------------------------- J objects held by R

jobject <- function(id, owner, typename, callable) {
    o <- new.env(parent = emptyenv())
    o$id <- id
    o$owner <- owner
    o$typename <- typename
    o$callable <- callable
    class(o) <- "JObject"
    reg.finalizer(o, function(e) .state$pending <- c(.state$pending, .subset2(e, "id")))
    if (callable) {
        f <- function(...) j_call(o, ...)
        attr(f, "jobject") <- o
        class(f) <- c("JFunction", "function")
        return(f)
    }
    o
}

# ------------------------------------------------------------------------- the library

.libname <- function() {
    if (.Platform$OS.type == "windows") "jembed.dll"
    else if (Sys.info()[["sysname"]] == "Darwin") "libjembed.dylib"
    else "libjembed.so"
}

.find_lib <- function() {
    p <- Sys.getenv("JCALL_LIB")
    if (nzchar(p)) return(p)
    cands <- character(0)
    j <- Sys.which(if (.Platform$OS.type == "windows") "j.exe" else "j")
    if (nzchar(j)) {
        j <- normalizePath(j, mustWork = FALSE)
        src <- file.path(dirname(j), "j.source")
        if (file.exists(src)) {
            b <- trimws(sub("^﻿", "", readLines(src, warn = FALSE, encoding = "UTF-8")[1]))
            cands <- c(cands, file.path(dirname(b), .libname()))
        }
        cands <- c(cands, file.path(dirname(j), .libname()))
    }
    for (c in cands) if (file.exists(c)) return(c)
    stop("cannot find the J library (", .libname(), "); build J (`cargo build --release`), put `j` on the PATH, ",
         "or set the JCALL_LIB environment variable. Looked in: ", paste(cands, collapse = ", "))
}

# Windows locks a loaded DLL: load a copy, so `cargo build` can still replace the build.
.shadow_copy <- function(path) {
    if (.Platform$OS.type != "windows") return(path)
    info <- file.info(path)
    dir <- file.path(tempdir(), "jcall")
    dir.create(dir, showWarnings = FALSE)
    dst <- file.path(dir, sprintf("jembed-%d-%d.dll", as.integer(info$mtime), as.integer(info$size)))
    if (!file.exists(dst)) file.copy(path, dst)
    dst
}

#' Start J (done automatically on first use).
j_setup <- function(lib = NULL, color = FALSE, width = getOption("width", 80)) {
    if (.state$started) return(invisible(TRUE))
    path <- if (is.null(lib)) .find_lib() else lib
    opts <- sprintf("host=r;color=%d;width=%d", as.integer(color), as.integer(width))
    v <- .Call("jcall_load", .shadow_copy(normalizePath(path)), opts, PACKAGE = "JCall")
    if (v >= 0 && v != 1L) stop("the J library speaks wire format ", v, "; this JCall speaks 1. Update one of them.")
    .state$started <- TRUE
    .state$lib <- path
    invisible(TRUE)
}

.ensure <- function() if (!.state$started) j_setup()

.flush_pending <- function() {
    ids <- .state$pending
    if (length(ids) == 0L) return(invisible())
    .state$pending <- numeric(0)
    con <- new_msg(.OP$RELEASE)
    w64(con, length(ids))
    for (id in ids) w64(con, id)
    .exchange(finish_msg(con))
    invisible()
}

# Send a request and run the event loop until its reply: print J's output, serve J's
# callbacks (J calling R). Waits in short slices so Ctrl-C works.
.exchange <- function(msg) {
    .Call("jcall_send", msg, 0L, PACKAGE = "JCall")
    interrupted <- FALSE
    repeat {
        ev <- tryCatch(.Call("jcall_recv", 50L, PACKAGE = "JCall"),
                       interrupt = function(e) { .Call("jcall_interrupt", PACKAGE = "JCall"); interrupted <<- TRUE; list(0L) })
        k <- ev[[1]]
        if (k == 0L) next
        if (k < 0L) stop("J stopped responding")
        if (k == 1L) {
            if (interrupted) stop("interrupted")
            return(ev[[2]])
        }
        if (k == 2L) {
            cat(rawToChar(ev[[2]]))
        } else if (k == 3L) {
            reply <- .serve(ev[[2]])
            .Call("jcall_send", reply, 1L, PACKAGE = "JCall")
        }
    }
}

# Send a request built by `body(con)` and decode the reply (J errors become R errors).
.request <- function(op, flags = 0L, body = function(con) NULL) {
    .ensure()
    .flush_pending()
    con <- new_msg(op, flags)
    body(con)
    reply <- .exchange(finish_msg(con))
    rc <- rawConnection(reply, "rb")
    on.exit(close(rc))
    status <- r8(rc)
    v <- decode(rc)
    if (status != 0L) stop(structure(class = c("JError", "error", "condition"),
                                     list(message = paste0("J: ", v), call = NULL)))
    v
}

# ------------------------------------------------------------------ requests from J

.serve <- function(msg) {
    out <- rawConnection(raw(0), "wb")
    on.exit(close(out))
    res <- tryCatch({
        con <- rawConnection(msg, "rb")
        on.exit(close(con), add = TRUE)
        op <- r8(con); flags <- r8(con)
        v <- switch(as.character(op),
            "1" = {
                code <- rstr(con)
                r <- withVisible(eval(parse(text = code, keep.source = FALSE), globalenv()))
                if (bitwAnd(flags, .F_DISPLAY) != 0L) { if (r$visible) print(r$value); NULL } else r$value
            },
            "2" = {
                f <- decode(con); args <- decode(con); kw <- decode(con)
                if (is.character(f)) f <- get(f, envir = globalenv(), mode = "function")
                do.call(f, c(args, kw))
            },
            "3" = { o <- decode(con); n <- rstr(con); if (is.environment(o)) get(n, envir = o) else o[[n]] },
            "4" = { o <- decode(con); ml <- r8(con); paste(utils::capture.output(print(o)), collapse = "\n") },
            "5" = { n <- r64(con); for (id in r64(con, n)) .release(id); NULL },
            "6" = { n <- rstr(con); assign(n, decode(con), envir = globalenv()); NULL },
            "7" = { o <- decode(con); names(o) },
            stop("unknown operation ", op))
        list(ok = TRUE, v = v, handle = bitwAnd(flags, .F_HANDLE) != 0L)
    }, error = function(e) list(ok = FALSE, v = conditionMessage(e)))
    w8(out, if (res$ok) 0L else 1L)
    if (res$ok && isTRUE(res$handle)) encode_handle_r(out, res$v) else encode(out, res$v)
    rawConnectionValue(out)
}

# ---------------------------------------------------------------------------- the API

.ret_flags <- function(need_return) if (match.arg(need_return, c("R", "J")) == "J") .F_HANDLE else 0L

#' Evaluate J code; the value of the last expression, converted to R (`need_return = "J"`: as
#' a JObject).
j_eval <- function(code, need_return = c("R", "J")) {
    .vis(.request(.OP$EVAL, .ret_flags(need_return), function(con) wstr(con, paste(code, collapse = "\n"))))
}

#' Evaluate J code and display the result as J's REPL does (unless the code ends with `;`).
j_command <- function(code) {
    invisible(.request(.OP$EVAL, .F_DISPLAY, function(con) wstr(con, paste(code, collapse = "\n"))))
}

#' Call J function `f` (a name, or a JObject / J function) with R arguments; named arguments
#' are keyword arguments.
j_call <- function(f, ..., need_return = c("R", "J")) {
    args <- list(...)
    nm <- names(args)
    if (is.null(nm)) nm <- rep("", length(args))
    pos <- args[!nzchar(nm)]
    kw <- args[nzchar(nm)]
    .vis(.request(.OP$CALL, .ret_flags(need_return), function(con) {
        if (is.character(f)) { w8(con, .T$STRING); wstr(con, f) } else encode(con, f)
        w8(con, .T$TUPLE); w64(con, length(pos))
        for (a in pos) encode(con, a)
        w8(con, .T$NAMEDTUPLE); w64(con, length(kw))
        for (k in names(kw)) wstr(con, k)
        for (a in kw) encode(con, a)
    }))
}

# J's `nothing` (R's NULL) is returned invisibly
.vis <- function(v) if (is.null(v)) invisible(v) else v

#' Set J global `name` to an R value.
j_assign <- function(name, value) {
    invisible(.request(.OP$ASSIGN, 0L, function(con) { wstr(con, name); encode(con, value) }))
}

#' The value of J global `name`.
j_get <- function(name) {
    if (!grepl("^[A-Za-z_][A-Za-z0-9_.!]*$", name)) stop("`", name, "` is not a J name")
    j_eval(name)
}

#' Is `name` defined in J?
j_exists <- function(name) {
    if (!grepl("^[A-Za-z_][A-Za-z0-9_.!]*$", name)) return(FALSE)
    tryCatch({ j_eval(paste0(name, ";"), "J"); TRUE }, error = function(e) FALSE)
}

#' Run a J source file.
j_source <- function(file) j_eval(paste(readLines(file, warn = FALSE, encoding = "UTF-8"), collapse = "\n"))

#' A J struct as a named list of its (converted) properties.
j_convert <- function(x) if (inherits(x, "JObject")) as.list(x) else x

#' A small J REPL in the R console (empty line or `exit` to leave).
j_console <- function() {
    .ensure()
    cat("J console: type J code; an empty line or `exit` returns to R.\n")
    repeat {
        line <- readline("j> ")
        if (!nzchar(trimws(line)) || trimws(line) == "exit") break
        tryCatch(j_command(line), error = function(e) message(conditionMessage(e)))
    }
    invisible()
}

# J's global namespace: J$mean(c(1, 2, 3)), J$pi
J <- structure(list(), class = "JNamespace")

`$.JNamespace` <- function(x, name) j_get(name)
print.JNamespace <- function(x, ...) { cat("<J namespace: J$name gives J's global `name`>\n"); invisible(x) }

# ----------------------------------------------------------------------- JObject methods

.show <- function(x, multiline) {
    if (!.state$started) return(paste0("<J object of type ", .subset2(x, "typename"), ">"))
    .request(.OP$SHOW, 0L, function(con) { encode(con, x); w8(con, as.integer(multiline)) })
}

print.JObject <- function(x, ...) { cat(.show(x, TRUE), "\n", sep = ""); invisible(x) }
format.JObject <- function(x, ...) .show(x, FALSE)
print.JFunction <- function(x, ...) { cat(.show(attr(x, "jobject"), TRUE), "\n", sep = ""); invisible(x) }
`$.JObject` <- function(x, name) .request(.OP$GETPROP, 0L, function(con) { encode(con, x); wstr(con, name) })
`[[.JObject` <- function(x, i, ...) {
    if (is.character(i) && length(list(...)) == 0L) return(`$.JObject`(x, i))
    j_call("getindex", x, i, ...)
}
names.JObject <- function(x) .request(.OP$PROPNAMES, 0L, function(con) encode(con, x))
length.JObject <- function(x) 1L
as.list.JObject <- function(x, ...) {
    ks <- names(x)
    stats::setNames(lapply(ks, function(k) `$.JObject`(x, k)), ks)
}
