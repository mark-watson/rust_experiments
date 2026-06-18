# User Interfaces: Native Desktop Apps with WebKit

The AI tools we have built throughout this book are powerful, but command-line interfaces are not always the best way to expose capabilities to end users. If we want to build interactive chat windows, entity visualization graphs, or math engines, we need a graphical user interface (GUI).

In this chapter, we build a lightweight framework for creating native macOS desktop applications. This project is ported from the Common Lisp `webkit-cl` library. It uses the system's native Cocoa windowing library and WebKit engine (`WKWebView`) to render UI pages built with standard HTML, CSS, and JavaScript, while routing application logic to a fast, compiled Rust backend.

The source code for this chapter is in the **webkit-rust** crate.


## Crate Dependencies

The **webkit-rust** crate compiles only on macOS. It uses a custom `build.rs` script to compile Objective-C wrapper source files, and links the system's `Cocoa` and `WebKit` frameworks.

```toml
[package]
name = "webkit-rust"
version = "0.1.0"
edition = "2021"
links = "webkit_rust"

[dependencies]
libc = "0.2"
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"

[build-dependencies]
cc = "1.0"
```

The accompanying `build.rs` script compiles the Objective-C source file (`src/webkit_rust.m`) using the `cc` build dependency:

```rust
fn main() {
    #[cfg(target_os = "macos")]
    {
        cc::Build::new()
            .file("src/webkit_rust.m")
            .flag("-fmodules")
            .flag("-fcxx-modules")
            .compile("webkit_rust");

        println!("cargo:rustc-link-lib=framework=Cocoa");
        println!("cargo:rustc-link-lib=framework=WebKit");
    }
}
```


## C FFI and Unsafe Pointer Encapsulation

To talk to the Objective-C WebKit wrapper, we define raw `extern "C"` functions corresponding to the symbols compiled by our build script:

```rust
#![cfg(target_os = "macos")]

use std::os::raw::{c_char, c_int, c_void};

extern "C" {
    fn wkrst_create(title: *const c_char, width: c_int, height: c_int) -> *mut c_void;
    fn wkrst_run(app: *mut c_void);
    fn wkrst_quit(app: *mut c_void);
    fn wkrst_destroy(app: *mut c_void);
    fn wkrst_load_html(app: *mut c_void, html: *const c_char);
    fn wkrst_eval_js(app: *mut c_void, js: *const c_char);
    fn wkrst_set_bridge_callback(
        app: *mut c_void,
        callback: Option<unsafe extern "C" fn(*const c_char, *const c_char, *mut c_void) -> *const c_char>,
        userdata: *mut c_void,
    );
}
```

We encapsulate the raw pointers inside a safe Rust structure that handles initialization and resource cleanup:

```rust
use std::collections::HashMap;
use serde_json::Value;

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

pub struct WebKitApp {
    inner: Box<WebKitAppInner>,
}
```

### Rust Concept: `Drop` Trait and RAII

`WebKitAppInner` implements the `Drop` trait. When a `WebKitApp` variable falls out of scope, Rust automatically runs the `drop` method. This calls our native C function `wkrst_destroy(self.handle)` to deallocate the Objective-C window and WebKit view resources. This design pattern (Resource Acquisition Is Initialization, or RAII) prevents memory leaks and pointer corruption without requiring manual cleanup calls.


## Bidirectional JSON Bridge

To route user actions from the HTML interface to the Rust backend, we register command handler closures inside our application. JavaScript code inside the WebKit engine can trigger these handlers asynchronously.

We implement the safe constructor and registration methods:

```rust
use std::ffi::CString;

impl WebKitApp {
    pub fn new(title: &str, width: i32, height: i32) -> Self {
        let c_title = CString::new(title).unwrap();
        let handle = unsafe { wkrst_create(c_title.as_ptr(), width, height) };
        assert!(!handle.is_null(), "Failed to create native App window");

        let mut app = Self {
            inner: Box::new(WebKitAppInner {
                handle,
                handlers: HashMap::new(),
            }),
        };

        // Pass a raw pointer to our inner heap structure as userdata
        let inner_ptr = app.inner.as_mut() as *mut WebKitAppInner as *mut c_void;
        unsafe {
            wkrst_set_bridge_callback(handle, Some(bridge_dispatch), inner_ptr);
        }

        app
    }

    pub fn run(&mut self) {
        unsafe { wkrst_run(self.inner.handle); }
    }

    pub fn load_html(&self, html: &str) {
        let c_html = CString::new(html).unwrap();
        unsafe { wkrst_load_html(self.inner.handle, c_html.as_ptr()); }
    }

    pub fn eval_js(&self, js: &str) {
        let c_js = CString::new(js).unwrap();
        unsafe { wkrst_eval_js(self.inner.handle, c_js.as_ptr()); }
    }

    pub fn register_handler<F>(&mut self, command: &str, handler: F)
    where
        F: Fn(Value) -> Value + 'static,
    {
        self.inner.handlers.insert(command.to_string(), Box::new(handler));
    }
}
```

The bridge communication is handled by the `bridge_dispatch` callback function. Because it is invoked from the native Objective-C runtime, it is marked `unsafe extern "C"` and shields the runloop from any Rust panics using `catch_unwind`:

```rust
use std::ffi::CStr;

unsafe extern "C" fn bridge_dispatch(
    command: *const c_char,
    payload: *const c_char,
    userdata: *mut c_void,
) -> *const c_char {
    if userdata.is_null() {
        return std::ptr::null();
    }

    // Cast the userdata pointer back to our Rust structure reference
    let inner = &mut *(userdata as *mut WebKitAppInner);

    let cmd_str = CStr::from_ptr(command).to_string_lossy().into_owned();
    let payload_str = CStr::from_ptr(payload).to_string_lossy();
    let payload_json: Value = serde_json::from_str(&payload_str).unwrap_or(Value::Null);

    let result_json = if let Some(handler) = inner.handlers.get(&cmd_str) {
        // Run the closure inside a panic barrier
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            handler(payload_json)
        }));

        match result {
            Ok(val) => val,
            Err(_) => serde_json::json!({ "error": "Rust bridge handler panicked" }),
        }
    } else {
        serde_json::json!({ "error": format!("Unknown command: {}", cmd_str) })
    };

    let result_str = serde_json::to_string(&result_json).unwrap_or_else(|_| "null".to_string());
    let bytes = result_str.as_bytes();
    let len = bytes.len();

    // Allocate memory on the standard system heap so Cocoa's free can clean it up
    let buf = libc::malloc(len + 1) as *mut u8;
    if buf.is_null() {
        return std::ptr::null();
    }

    std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, len);
    buf.add(len).write(0); // Null terminator

    buf as *const c_char
}
```


## Running the Counter Example

The `examples/counter_app.rs` program registers an increment/decrement bridge handler and updates the UI state dynamically:

```rust
use webkit_rust::WebKitApp;
use serde_json::json;
use std::sync::{Arc, Mutex};

fn main() {
    let mut app = WebKitApp::new("Counter Demo", 400, 300);

    // Shared counter state protected by a mutex
    let counter = Arc::new(Mutex::new(0));

    // Register increment command
    let c1 = counter.clone();
    app.register_handler("increment", move |_| {
        let mut num = c1.lock().unwrap();
        *num += 1;
        json!({ "count": *num })
    });

    let html = r#"<!DOCTYPE html>
<html>
<head>
<style>
  body { font-family: sans-serif; text-align: center; padding: 40px; background: #1a1a1a; color: white; }
  button { padding: 10px 20px; font-size: 16px; margin: 10px; background: #6200ee; color: white; border: none; border-radius: 4px; }
</style>
</head>
<body>
  <h1>Count: <span id="val">0</span></h1>
  <button onclick="inc()">Increment</button>
  <script>
    async function inc() {
      // Call our registered Rust handler
      const res = await window.webkit_rust.invoke("increment", {});
      document.getElementById("val").innerText = res.count;
    }
  </script>
</body>
</html>"#;

    app.load_html(html);
    app.run();
}
```

To run this example on a macOS system:

```bash
cargo run --example counter_app -p webkit-rust
```

This compiles the Objective-C helper code, opens a native desktop window, loads the HTML markup, and connects the button clicks to the Rust mutex logic.


## Wrap-up

The **webkit-rust** crate shows:

- Building hybrid graphical interfaces using **unsafe FFI** boundaries.
- Protecting the runtime against FFI crashes using `std::panic::catch_unwind`.
- Managing low-level memory cleanup automatically using the `Drop` trait.

You now have a complete set of tools to compile, search, analyze, and build interactive interfaces for artificial intelligence applications in Rust!
