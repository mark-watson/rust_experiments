/*
 * webkit_rust.h — C API for webkit-rust
 *
 * A minimal C interface to macOS Cocoa + WKWebView, designed to be
 * called from Rust via FFI.
 *
 * Thread safety: All functions must be called from the main thread.
 */

#ifndef WEBKIT_RUST_H
#define WEBKIT_RUST_H

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handle to a webkit-rust application instance */
typedef void* wkrst_app_t;

/*
 * Callback type for bridge invocations from JavaScript.
 *
 * When JS calls window.webkit_rust.invoke(command, payload),
 * this callback fires.
 *
 * The callback must return a malloc'd JSON string (the bridge will free it),
 * or NULL to indicate no response / error.
 */
typedef const char* (*wkrst_bridge_callback_t)(const char* command,
                                               const char* payload,
                                               void* userdata);

/* ── Lifecycle ───────────────────────────────────────────────── */

wkrst_app_t wkrst_create(const char* title, int width, int height);
void wkrst_run(wkrst_app_t app);
void wkrst_quit(wkrst_app_t app);
void wkrst_destroy(wkrst_app_t app);

/* ── Content Loading ─────────────────────────────────────────── */

void wkrst_load_html(wkrst_app_t app, const char* html);
void wkrst_load_url(wkrst_app_t app, const char* url);
void wkrst_load_file(wkrst_app_t app, const char* path);

/* ── JavaScript ──────────────────────────────────────────────── */

void wkrst_eval_js(wkrst_app_t app, const char* js);

/* ── Bridge ──────────────────────────────────────────────────── */

void wkrst_set_bridge_callback(wkrst_app_t app,
                               wkrst_bridge_callback_t callback,
                               void* userdata);

/* ── Window Management ───────────────────────────────────────── */

void wkrst_set_title(wkrst_app_t app, const char* title);
void wkrst_set_size(wkrst_app_t app, int width, int height);
void wkrst_set_resizable(wkrst_app_t app, int resizable);

#ifdef __cplusplus
}
#endif

#endif /* WEBKIT_RUST_H */
