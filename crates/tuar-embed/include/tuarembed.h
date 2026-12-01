/* tuarembed: Tuar as a shared library (tuarembed.dll / libtuarembed.so / libtuarembed.dylib).
 *
 * Messages use the interop wire format described in docs/interop.md. A host sends a request,
 * then calls tuarembed_recv until it returns TUAREMBED_DONE (the reply), showing TUAREMBED_OUTPUT text
 * and answering each TUAREMBED_CALLBACK (Tuar asking the host to do something) with a TUAREMBED_REPLY.
 * While serving a callback the host may send further requests; they nest.
 *
 * All functions may be called from any one host thread at a time.
 */
#ifndef TUAREMBED_H
#define TUAREMBED_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* tuarembed_send kinds */
#define TUAREMBED_REQUEST 0
#define TUAREMBED_REPLY 1

/* tuarembed_recv results */
#define TUAREMBED_TIMEOUT 0
#define TUAREMBED_DONE 1
#define TUAREMBED_OUTPUT 2
#define TUAREMBED_CALLBACK 3
#define TUAREMBED_ERROR (-1)

/* Start Tuar. opts: ";"-separated key=value pairs: host=julia|r (the host runtime, which then
 * serves Tuar's julia_eval etc.), color=1, width=N. 0 on success (also if already running),
 * -1 on failure with *err set (free with tuarembed_free_str). */
int tuarembed_init(const char *opts, char **err);

/* Send a message (copied). kind: TUAREMBED_REQUEST or TUAREMBED_REPLY. 0, or -1 if Tuar is not running. */
int tuarembed_send(const uint8_t *buf, size_t len, int kind);

/* Next event, waiting up to timeout_ms (< 0: forever). Sets *buf/*len except on
 * TUAREMBED_TIMEOUT/TUAREMBED_ERROR; free with tuarembed_free. */
int tuarembed_recv(int timeout_ms, uint8_t **buf, size_t *len);

void tuarembed_free(uint8_t *buf, size_t len);
void tuarembed_free_str(char *s);

/* Interrupt the running Tuar computation (it raises InterruptException). */
void tuarembed_interrupt(void);

const char *tuarembed_version(void);
uint32_t tuarembed_wire_version(void);

#ifdef __cplusplus
}
#endif

#endif
