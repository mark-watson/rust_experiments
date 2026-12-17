//! # webkit-rust
//!
//! A lightweight Rust framework for building native macOS desktop apps with WebKit (WKWebView),
//! ported from the Common Lisp `webkit-cl` library.
//!
//! It enables HTML/CSS/JavaScript interfaces running inside a system `WKWebView` to communicate
//! bidirectionally with Rust backend logic via a JSON-based bridge.
//!
//! ## Rust Concepts Covered
//!
//! - **C FFI (Foreign Function Interface)**: Interacting with native Apple Cocoa and WebKit APIs compiled via `build.rs`.
//! - **Unsafe Rust & Raw Pointers**: Safe encapsulation of raw C pointers (`*mut c_void`) into Rust structures.
//! - **Interior Mutability**: Using `Rc<RefCell<T>>` for sharing and mutating application state inside event-driven callbacks.
//! - **Custom Callback Dispatch**: Marshalling dynamically registered Rust closures through C-compatible function pointer callbacks.
//! - **JSON Serialization/Deserialization**: Using `serde_json::Value` to bridge types bidirectionally.
//! - **RAII (Resource Acquisition Is Initialization)**: Using the `Drop` trait to clean up Objective-C windows and WebViews.
//! - **Thread Safety & Catching Panics**: Shielding C FFI callers from Rust panics using `catch_unwind`.

#![cfg(target_os = "macos")]

use serde_json::Value;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};

/// Convert a Rust string for FFI, naming the argument in the panic message.
///
/// C strings cannot contain interior NUL bytes; failing loudly here beats
/// truncating silently or panicking deep inside FFI with no context.
fn to_cstring(s: &str, what: &str) -> CString {
    CString::new(s).unwrap_or_else(|_| panic!("{what} must not contain NUL bytes"))
}

// ---------------------------------------------------------------------------
// Native FFI Declarations
// ---------------------------------------------------------------------------

extern "C" {
    fn wkrst_create(title: *const c_char, width: c_int, height: c_int) -> *mut c_void;
    fn wkrst_run(app: *mut c_void);
    fn wkrst_quit(app: *mut c_void);
    fn wkrst_destroy(app: *mut c_void);
    fn wkrst_load_html(app: *mut c_void, html: *const c_char);
    fn wkrst_load_url(app: *mut c_void, url: *const c_char);
    fn wkrst_load_file(app: *mut c_void, path: *const c_char);
    fn wkrst_eval_js(app: *mut c_void, js: *const c_char);
    fn wkrst_set_bridge_callback(
        app: *mut c_void,
        callback: Option<
            unsafe extern "C" fn(*const c_char, *const c_char, *mut c_void) -> *const c_char,
        >,
        userdata: *mut c_void,
    );
    fn wkrst_set_title(app: *mut c_void, title: *const c_char);
    fn wkrst_set_size(app: *mut c_void, width: c_int, height: c_int);
    fn wkrst_set_resizable(app: *mut c_void, resizable: c_int);
}

// ---------------------------------------------------------------------------
// Inner App State
// ---------------------------------------------------------------------------

struct WebKitAppInner {
    handle: *mut c_void,
    handlers: HashMap<String, Box<dyn Fn(Value) -> Value + 'static>>,
}

impl Drop for WebKitAppInner {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                wkrst_destroy(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

// ---------------------------------------------------------------------------
// WebKitApp Safe Interface
// ---------------------------------------------------------------------------

/// A handle to a native Cocoa window with an embedded WebKit WKWebView and a JS bridge.
pub struct WebKitApp {
    inner: Box<WebKitAppInner>,
}

impl WebKitApp {
    /// Creates a new Cocoa window with WebKit view, initial title, and dimensions.
    pub fn new(title: &str, width: i32, height: i32) -> Self {
        let c_title = to_cstring(title, "window title");
        let handle = unsafe { wkrst_create(c_title.as_ptr(), width, height) };
        assert!(
            !handle.is_null(),
            "Failed to create native Cocoa/WebKit app window"
        );

        let mut app = Self {
            inner: Box::new(WebKitAppInner {
                handle,
                handlers: HashMap::new(),
            }),
        };

        // Connect the master FFI dispatcher, passing a pointer to the inner heap structure as userdata
        let inner_ptr = app.inner.as_mut() as *mut WebKitAppInner as *mut c_void;
        unsafe {
            wkrst_set_bridge_callback(handle, Some(bridge_dispatch), inner_ptr);
        }

        app
    }

    /// Starts the application's Cocoa event runloop.
    /// Blocks the main thread until the window is closed or `quit` is requested.
    ///
    /// Takes `&self`: while the runloop runs, the bridge callback reads the
    /// handler table through a shared reference, so no `&mut` may be live.
    pub fn run(&self) {
        unsafe {
            wkrst_run(self.inner.handle);
        }
    }

    /// Request the event runloop to quit, closing the window.
    pub fn quit(&self) {
        unsafe {
            wkrst_quit(self.inner.handle);
        }
    }

    /// Load raw HTML content directly into the web view.
    pub fn load_html(&self, html: &str) {
        let c_html = to_cstring(html, "HTML content");
        unsafe {
            wkrst_load_html(self.inner.handle, c_html.as_ptr());
        }
    }

    /// Navigate the web view to a URL (e.g. "<https://example.com>" or "file:///...").
    pub fn load_url(&self, url: &str) {
        let c_url = to_cstring(url, "URL");
        unsafe {
            wkrst_load_url(self.inner.handle, c_url.as_ptr());
        }
    }

    /// Load a local HTML file path relative to the current directory or absolute.
    pub fn load_file(&self, path: &str) {
        let c_path = to_cstring(path, "file path");
        unsafe {
            wkrst_load_file(self.inner.handle, c_path.as_ptr());
        }
    }

    /// Evaluate JavaScript code within the web view context (fire-and-forget).
    pub fn eval_js(&self, js: &str) {
        let c_js = to_cstring(js, "JavaScript source");
        unsafe {
            wkrst_eval_js(self.inner.handle, c_js.as_ptr());
        }
    }

    /// Change the window title dynamically.
    pub fn set_title(&self, title: &str) {
        let c_title = to_cstring(title, "window title");
        unsafe {
            wkrst_set_title(self.inner.handle, c_title.as_ptr());
        }
    }

    /// Resize the window dimensions dynamically.
    pub fn set_size(&self, width: i32, height: i32) {
        unsafe {
            wkrst_set_size(self.inner.handle, width, height);
        }
    }

    /// Toggle window resizability.
    pub fn set_resizable(&self, resizable: bool) {
        unsafe {
            wkrst_set_resizable(self.inner.handle, if resizable { 1 } else { 0 });
        }
    }

    /// Registers a bridge message command handler.
    ///
    /// JavaScript can invoke this handler with:
    /// ```javascript
    /// const response = await window.webkit_rust.invoke("command_name", { arg1: "value" });
    /// ```
    pub fn register_handler<F>(&mut self, command: &str, handler: F)
    where
        F: Fn(Value) -> Value + 'static,
    {
        self.inner
            .handlers
            .insert(command.to_string(), Box::new(handler));
    }
}

// ---------------------------------------------------------------------------
// Bridge FFI Dispatcher
// ---------------------------------------------------------------------------

unsafe extern "C" fn bridge_dispatch(
    command: *const c_char,
    payload: *const c_char,
    userdata: *mut c_void,
) -> *const c_char {
    // Any null pointer from the C side means "no answer possible".
    // Dereferencing them would be undefined behaviour.
    if userdata.is_null() || command.is_null() || payload.is_null() {
        return std::ptr::null();
    }

    // Cast the userdata back to the WebKitAppInner it points to. A shared
    // (`&`) reference is all we need to look up a handler, and it is the
    // only kind that is sound here: `run(&self)` is also borrowing the app.
    let inner = &*(userdata as *const WebKitAppInner);

    // Read the strings from raw pointers safely
    let cmd_str = CStr::from_ptr(command).to_string_lossy().into_owned();
    let payload_str = CStr::from_ptr(payload).to_string_lossy();

    // Parse incoming JSON payload
    let payload_json: Value = serde_json::from_str(&payload_str).unwrap_or(Value::Null);

    // Call registered handler
    let result_json = if let Some(handler) = inner.handlers.get(&cmd_str) {
        // Shield the C runloop against Rust panics
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handler(payload_json)));

        match result {
            Ok(val) => val,
            Err(_) => {
                serde_json::json!({
                    "error": "Rust bridge handler panicked"
                })
            }
        }
    } else {
        serde_json::json!({
            "error": format!("Unknown command: {}", cmd_str)
        })
    };

    // Serialize output JSON
    let result_str = serde_json::to_string(&result_json).unwrap_or_else(|_| "null".to_string());

    // Allocate on standard heap using malloc so Objective-C ARC/free can safely reclaim it
    let bytes = result_str.as_bytes();
    let len = bytes.len();
    let buf = libc::malloc(len + 1) as *mut u8;
    if buf.is_null() {
        return std::ptr::null();
    }

    std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, len);
    buf.add(len).write(0); // Null terminator

    buf as *const c_char
}

// ---------------------------------------------------------------------------
// Tests (pure-Rust dispatcher logic; no window is created)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a dispatcher state without creating a native window.
    fn test_inner() -> Box<WebKitAppInner> {
        let mut inner = Box::new(WebKitAppInner {
            handle: std::ptr::null_mut(),
            handlers: HashMap::new(),
        });
        inner
            .handlers
            .insert("echo".to_string(), Box::new(|payload: Value| payload));
        inner
            .handlers
            .insert("panics".to_string(), Box::new(|_: Value| panic!("boom")));
        inner
    }

    /// Call the dispatcher and reclaim the malloc'd reply as a String.
    /// Returns None for a null reply.
    unsafe fn dispatch(inner: &mut WebKitAppInner, command: &str, payload: &str) -> Option<String> {
        let inner_ptr = inner as *mut WebKitAppInner as *mut c_void;
        let cmd = CString::new(command).unwrap();
        let body = CString::new(payload).unwrap();
        let ret = bridge_dispatch(cmd.as_ptr(), body.as_ptr(), inner_ptr);
        if ret.is_null() {
            return None;
        }
        let s = CStr::from_ptr(ret).to_string_lossy().into_owned();
        libc::free(ret as *mut c_void);
        Some(s)
    }

    #[test]
    fn test_dispatch_echo() {
        let mut inner = test_inner();
        let reply = unsafe { dispatch(&mut inner, "echo", r#"{"a":1}"#) }.unwrap();
        assert_eq!(reply, r#"{"a":1}"#);
    }

    #[test]
    fn test_dispatch_invalid_json_yields_null() {
        let mut inner = test_inner();
        let reply = unsafe { dispatch(&mut inner, "echo", "not json{{{") }.unwrap();
        assert_eq!(reply, "null");
    }

    #[test]
    fn test_dispatch_unknown_command() {
        let mut inner = test_inner();
        let reply = unsafe { dispatch(&mut inner, "nope", "{}") }.unwrap();
        assert!(reply.contains("Unknown command"));
    }

    #[test]
    fn test_dispatch_handler_panic_is_contained() {
        let mut inner = test_inner();
        let reply = unsafe { dispatch(&mut inner, "panics", "{}") }.unwrap();
        assert!(reply.contains("panicked"));
    }

    #[test]
    fn test_dispatch_null_pointers() {
        let mut inner = test_inner();
        let inner_ptr = &mut *inner as *mut WebKitAppInner as *mut c_void;
        let cmd = CString::new("echo").unwrap();
        let body = CString::new("{}").unwrap();
        unsafe {
            assert!(bridge_dispatch(cmd.as_ptr(), body.as_ptr(), std::ptr::null_mut()).is_null());
            assert!(bridge_dispatch(std::ptr::null(), body.as_ptr(), inner_ptr).is_null());
            assert!(bridge_dispatch(cmd.as_ptr(), std::ptr::null(), inner_ptr).is_null());
        }
    }

    #[test]
    #[should_panic(expected = "NUL bytes")]
    fn test_to_cstring_rejects_nul() {
        let _ = to_cstring("a\0b", "test value");
    }
}
