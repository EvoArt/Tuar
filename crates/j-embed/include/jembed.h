/* jembed: J as a shared library (jembed.dll / libjembed.so / libjembed.dylib).
 *
 * Messages use the interop wire format described in docs/interop.md. A host sends a request,
 * then calls jembed_recv until it returns JEMBED_DONE (the reply), showing JEMBED_OUTPUT text
 * and answering each JEMBED_CALLBACK (J asking the host to do something) with a JEMBED_REPLY.
 * While serving a callback the host may send further requests; they nest.
 *
 * All functions may be called from any one host thread at a time.
 */
#ifndef JEMBED_H
#define JEMBED_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* jembed_send kinds */
#define JEMBED_REQUEST 0
#define JEMBED_REPLY 1

/* jembed_recv results */
#define JEMBED_TIMEOUT 0
#define JEMBED_DONE 1
#define JEMBED_OUTPUT 2
#define JEMBED_CALLBACK 3
#define JEMBED_ERROR (-1)

/* Start J. opts: ";"-separated key=value pairs: host=julia|r (the host runtime, which then
 * serves J's julia_eval etc.), color=1, width=N. 0 on success (also if already running),
 * -1 on failure with *err set (free with jembed_free_str). */
int jembed_init(const char *opts, char **err);

/* Send a message (copied). kind: JEMBED_REQUEST or JEMBED_REPLY. 0, or -1 if J is not running. */
int jembed_send(const uint8_t *buf, size_t len, int kind);

/* Next event, waiting up to timeout_ms (< 0: forever). Sets *buf/*len except on
 * JEMBED_TIMEOUT/JEMBED_ERROR; free with jembed_free. */
int jembed_recv(int timeout_ms, uint8_t **buf, size_t *len);

void jembed_free(uint8_t *buf, size_t len);
void jembed_free_str(char *s);

/* Interrupt the running J computation (it raises InterruptException). */
void jembed_interrupt(void);

const char *jembed_version(void);
uint32_t jembed_wire_version(void);

#ifdef __cplusplus
}
#endif

#endif
