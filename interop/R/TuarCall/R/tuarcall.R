# TuarCall: R calling Tuar (in the same process, through the tuarembed library).

.state <- new.env(parent = emptyenv())
.state$started <- FALSE
.state$objects <- new.env(parent = emptyenv())   # R objects held by Tuar: id -> object
.state$counts <- new.env(parent = emptyenv())
.state$next_id <- 1
.state$pending <- numeric(0)                      # Tuar handles R no longer uses

# ------------------------------------------------------------------- R objects held by Tuar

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

# ------------------------------------------------------------------- Tuar objects held by R

jobject <- function(id, owner, typename, callable) {
    o <- new.env(parent = emptyenv())
    o$id <- id
    o$owner <- owner
    o$typename <- typename
    o$callable <- callable
    class(o) <- "TuarObject"
    reg.finalizer(o, function(e) .state$pending <- c(.state$pending, .subset2(e, "id")))
    if (callable) {
        f <- function(...) tuar_call(o, ...)
        attr(f, "jobject") <- o
        class(f) <- c("TuarFunction", "function")
        return(f)
    }
    o
}

# ------------------------------------------------------------------------- the library

.libname <- function() {
    if (.Platform$OS.type == "windows") "tuarembed.dll"
    else if (Sys.info()[["sysname"]] == "Darwin") "libtuarembed.dylib"
    else "libtuarembed.so"
}

.find_lib <- function() {
    p <- Sys.getenv("TUARCALL_LIB")
    if (nzchar(p)) return(p)
    cands <- character(0)
    j <- Sys.which(if (.Platform$OS.type == "windows") "tuar.exe" else "tuar")
    if (nzchar(j)) {
        j <- normalizePath(j, mustWork = FALSE)
        src <- file.path(dirname(j), "tuar.source")
        if (file.exists(src)) {
            b <- trimws(sub("^﻿", "", readLines(src, warn = FALSE, encoding = "UTF-8")[1]))
            cands <- c(cands, file.path(dirname(b), .libname()))
        }
        cands <- c(cands, file.path(dirname(j), .libname()))
    }
    for (c in cands) if (file.exists(c)) return(c)
    stop("cannot find the Tuar library (", .libname(), "); build Tuar (`cargo build --release`), put `tuar` on the PATH, ",
         "or set the TUARCALL_LIB environment variable. Looked in: ", paste(cands, collapse = ", "))
}

# Windows locks a loaded DLL: load a copy, so `cargo build` can still replace the build.
.shadow_copy <- function(path) {
    if (.Platform$OS.type != "windows") return(path)
    info <- file.info(path)
    dir <- file.path(tempdir(), "jcall")
    dir.create(dir, showWarnings = FALSE)
    dst <- file.path(dir, sprintf("tuarembed-%d-%d.dll", as.integer(info$mtime), as.integer(info$size)))
    if (!file.exists(dst)) file.copy(path, dst)
    dst
}

#' Start Tuar (done automatically on first use).
tuar_setup <- function(lib = NULL, color = FALSE, width = getOption("width", 80)) {
    if (.state$started) return(invisible(TRUE))
    path <- if (is.null(lib)) .find_lib() else lib
    opts <- sprintf("host=r;color=%d;width=%d", as.integer(color), as.integer(width))
    v <- .Call("jcall_load", .shadow_copy(normalizePath(path)), opts, PACKAGE = "TuarCall")
    if (v >= 0 && v != 1L) stop("the Tuar library speaks wire format ", v, "; this TuarCall speaks 1. Update one of them.")
    .state$started <- TRUE
    .state$lib <- path
    invisible(TRUE)
}

.ensure <- function() if (!.state$started) tuar_setup()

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

# Send a request and run the event loop until its reply: print Tuar's output, serve Tuar's
# callbacks (Tuar calling R). Waits in short slices so Ctrl-C works.
.exchange <- function(msg) {
    .Call("jcall_send", msg, 0L, PACKAGE = "TuarCall")
    interrupted <- FALSE
    repeat {
        ev <- tryCatch(.Call("jcall_recv", 50L, PACKAGE = "TuarCall"),
                       interrupt = function(e) { .Call("jcall_interrupt", PACKAGE = "TuarCall"); interrupted <<- TRUE; list(0L) })
        k <- ev[[1]]
        if (k == 0L) next
        if (k < 0L) stop("Tuar stopped responding")
        if (k == 1L) {
            if (interrupted) stop("interrupted")
            return(ev[[2]])
        }
        if (k == 2L) {
            cat(rawToChar(ev[[2]]))
        } else if (k == 3L) {
            reply <- .serve(ev[[2]])
            .Call("jcall_send", reply, 1L, PACKAGE = "TuarCall")
        }
    }
}

# Send a request built by `body(con)` and decode the reply (Tuar errors become R errors).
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
    if (status != 0L) stop(structure(class = c("TuarError", "error", "condition"),
                                     list(message = paste0("Tuar: ", v), call = NULL)))
    v
}

# ------------------------------------------------------------------ requests from Tuar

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

.ret_flags <- function(need_return) if (match.arg(need_return, c("R", "Tuar")) == "Tuar") .F_HANDLE else 0L

#' Evaluate Tuar code; the value of the last expression, converted to R (`need_return = "Tuar"`: as
#' a TuarObject).
tuar_eval <- function(code, need_return = c("R", "Tuar")) {
    .vis(.request(.OP$EVAL, .ret_flags(need_return), function(con) wstr(con, paste(code, collapse = "\n"))))
}

#' Evaluate Tuar code and display the result as Tuar's REPL does (unless the code ends with `;`).
tuar_command <- function(code) {
    invisible(.request(.OP$EVAL, .F_DISPLAY, function(con) wstr(con, paste(code, collapse = "\n"))))
}

#' Call Tuar function `f` (a name, or a TuarObject / Tuar function) with R arguments; named arguments
#' are keyword arguments.
tuar_call <- function(f, ..., need_return = c("R", "Tuar")) {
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

# Tuar's `nothing` (R's NULL) is returned invisibly
.vis <- function(v) if (is.null(v)) invisible(v) else v

#' Set Tuar global `name` to an R value.
tuar_assign <- function(name, value) {
    invisible(.request(.OP$ASSIGN, 0L, function(con) { wstr(con, name); encode(con, value) }))
}

#' The value of Tuar global `name`.
tuar_get <- function(name) {
    if (!grepl("^[A-Za-z_][A-Za-z0-9_.!]*$", name)) stop("`", name, "` is not a Tuar name")
    tuar_eval(name)
}

#' Is `name` defined in Tuar?
tuar_exists <- function(name) {
    if (!grepl("^[A-Za-z_][A-Za-z0-9_.!]*$", name)) return(FALSE)
    tryCatch({ tuar_eval(paste0(name, ";"), "Tuar"); TRUE }, error = function(e) FALSE)
}

#' Run a Tuar source file.
tuar_source <- function(file) tuar_eval(paste(readLines(file, warn = FALSE, encoding = "UTF-8"), collapse = "\n"))

#' A Tuar struct as a named list of its (converted) properties.
tuar_convert <- function(x) if (inherits(x, "TuarObject")) as.list(x) else x

#' A small Tuar REPL in the R console (empty line or `exit` to leave).
tuar_console <- function() {
    .ensure()
    cat("Tuar console: type Tuar code; an empty line or `exit` returns to R.\n")
    repeat {
        line <- readline("tuar> ")
        if (!nzchar(trimws(line)) || trimws(line) == "exit") break
        tryCatch(tuar_command(line), error = function(e) message(conditionMessage(e)))
    }
    invisible()
}

# Tuar's global namespace: Tuar$mean(c(1, 2, 3)), Tuar$pi
Tuar <- structure(list(), class = "TuarNamespace")

`$.TuarNamespace` <- function(x, name) tuar_get(name)
print.TuarNamespace <- function(x, ...) { cat("<Tuar namespace: Tuar$name gives Tuar's global `name`>\n"); invisible(x) }

# ----------------------------------------------------------------------- TuarObject methods

.show <- function(x, multiline) {
    if (!.state$started) return(paste0("<Tuar object of type ", .subset2(x, "typename"), ">"))
    .request(.OP$SHOW, 0L, function(con) { encode(con, x); w8(con, as.integer(multiline)) })
}

print.TuarObject <- function(x, ...) { cat(.show(x, TRUE), "\n", sep = ""); invisible(x) }
format.TuarObject <- function(x, ...) .show(x, FALSE)
print.TuarFunction <- function(x, ...) { cat(.show(attr(x, "jobject"), TRUE), "\n", sep = ""); invisible(x) }
`$.TuarObject` <- function(x, name) .request(.OP$GETPROP, 0L, function(con) { encode(con, x); wstr(con, name) })
`[[.TuarObject` <- function(x, i, ...) {
    if (is.character(i) && length(list(...)) == 0L) return(`$.TuarObject`(x, i))
    tuar_call("getindex", x, i, ...)
}
names.TuarObject <- function(x) .request(.OP$PROPNAMES, 0L, function(con) encode(con, x))
length.TuarObject <- function(x) 1L
as.list.TuarObject <- function(x, ...) {
    ks <- names(x)
    stats::setNames(lapply(ks, function(k) `$.TuarObject`(x, k)), ks)
}
