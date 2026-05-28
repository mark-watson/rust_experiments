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

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use serde_json::Value;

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
        callback: Option<unsafe extern "C" fn(*const c_char, *const c_char, *mut c_void) -> *const c_char>,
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
        let c_title = CString::new(title).unwrap();
        let handle = unsafe { wkrst_create(c_title.as_ptr(), width, height) };
        assert!(!handle.is_null(), "Failed to create native Cocoa/WebKit app window");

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
    pub fn run(&mut self) {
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
        let c_html = CString::new(html).unwrap();
        unsafe {
            wkrst_load_html(self.inner.handle, c_html.as_ptr());
        }
    }

    /// Navigate the web view to a URL (e.g. "https://example.com" or "file:///...").
    pub fn load_url(&self, url: &str) {
        let c_url = CString::new(url).unwrap();
        unsafe {
            wkrst_load_url(self.inner.handle, c_url.as_ptr());
        }
    }

    /// Load a local HTML file path relative to the current directory or absolute.
    pub fn load_file(&self, path: &str) {
        let c_path = CString::new(path).unwrap();
        unsafe {
            wkrst_load_file(self.inner.handle, c_path.as_ptr());
        }
    }

    /// Evaluate JavaScript code within the web view context (fire-and-forget).
    pub fn eval_js(&self, js: &str) {
        let c_js = CString::new(js).unwrap();
        unsafe {
            wkrst_eval_js(self.inner.handle, c_js.as_ptr());
        }
    }

    /// Change the window title dynamically.
    pub fn set_title(&self, title: &str) {
        let c_title = CString::new(title).unwrap();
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
        self.inner.handlers.insert(command.to_string(), Box::new(handler));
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
    if userdata.is_null() {
        return std::ptr::null();
    }

    // Cast the userdata back to the stable WebKitAppInner reference
    let inner = &mut *(userdata as *mut WebKitAppInner);

    // Read the strings from raw pointers safely
    let cmd_str = CStr::from_ptr(command).to_string_lossy().into_owned();
    let payload_str = CStr::from_ptr(payload).to_string_lossy();

    // Parse incoming JSON payload
    let payload_json: Value = serde_json::from_str(&payload_str).unwrap_or(Value::Null);

    // Call registered handler
    let result_json = if let Some(handler) = inner.handlers.get(&cmd_str) {
        // Shield the C runloop against Rust panics
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            handler(payload_json)
        }));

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
