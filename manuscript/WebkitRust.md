# User Interfaces: Native Desktop Apps with WebKit

The AI tools we have built throughout this book are powerful command-line systems, but command-line interfaces are not always the right delivery mechanism. A text categorization engine gains enormous practical value when non-technical users can paste documents into a clean text box and read highlighted results. An entity recognition system becomes far more useful when the output is an interactive tag cloud rather than a list of strings. A local LLM assistant is more approachable with a proper chat interface than with `stdin`/`stdout`.

Building graphical user interfaces in Rust presents a classic tradeoff. Pure native GUI frameworks (like `iced`, `egui`, or platform-specific bindings) give you maximum performance and native look-and-feel, but require you to learn a new widget model and rebuild all the UI expertise most developers already have as web knowledge — CSS layout, responsive design, animations, rich text formatting. Electron-style frameworks (wrapping your app in a bundled Chromium) sidestep this by letting you write standard HTML/CSS/JavaScript, but ship a 200 MB runtime for every deployment.

The **webkit-rust** crate takes a middle path: use the platform's *built-in* web rendering engine to display web-technology UI, with a compiled Rust backend for business logic. On macOS, the platform already ships WebKit (`WKWebView`) — the same engine that powers Safari. We get full HTML5/CSS3/JavaScript for UI without bundling any browser runtime, and we get Rust's performance and safety for the logic that matters. The resulting application is small, native-feeling, and requires no Chromium dependency.

This hybrid approach is not unique to macOS. Tauri — a popular cross-platform desktop application framework in the Rust ecosystem — follows the same architecture: WebView for rendering, Rust for the backend, a JSON bridge for communication. Our `webkit-rust` crate is a minimal, educational implementation of the same core pattern.

In this chapter we build the framework, then demonstrate it with three example applications: a static Hello World, an interactive counter that uses a Rust-backed JSON bridge, and a file browser that reads the local filesystem from Rust and displays Markdown content in the WebView.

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


## Hello World Example

The `examples/hello_world.rs` program demonstrates the minimal setup required to open a native macOS window with WebKit-rendered HTML content. It creates a window, loads an inline HTML page styled with modern CSS (glassmorphism, gradients, animations), and runs the Cocoa event loop — no bridge handlers needed:

```rust
use webkit_rust::WebKitApp;

fn main() {
    println!("Starting webkit-rust Hello World example...");

    let mut app = WebKitApp::new("Hello webkit-rust", 600, 400);

    let html = r#"<!DOCTYPE html>
<html>
<head>
<meta charset='utf-8'>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    color: #e0e0e0;
    display: flex;
    align-items: center;
    justify-content: center;
    height: 100vh;
    overflow: hidden;
  }
  .card {
    text-align: center;
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 24px;
    padding: 48px 64px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    animation: fadeIn 0.8s ease-out;
  }
  @keyframes fadeIn {
    from { opacity: 0; transform: translateY(20px) scale(0.95); }
    to   { opacity: 1; transform: translateY(0) scale(1); }
  }
  h1 {
    font-size: 2.5em;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 12px;
  }
  p {
    font-size: 1.1em;
    color: rgba(255,255,255,0.6);
    line-height: 1.6;
  }
  .badge {
    display: inline-block;
    margin-top: 20px;
    padding: 6px 16px;
    font-size: 0.85em;
    background: rgba(167,139,250,0.15);
    border: 1px solid rgba(167,139,250,0.3);
    border-radius: 999px;
    color: #a78bfa;
  }
</style>
</head>
<body>
  <div class='card'>
    <h1>Hello, webkit-rust!</h1>
    <p>A native macOS window powered by Rust<br>
       and WebKit (WKWebView).</p>
    <span class='badge'>Rust + Cocoa + WebKit</span>
  </div>
</body>
</html>"#;

    app.load_html(html);
    app.run();

    println!("App loop terminated successfully.");
}
```

To run this example on a macOS system:

```bash
cargo run --example hello_world -p webkit-rust
```

This is the simplest possible **webkit-rust** application: create a window, load HTML, and start the native event loop. No JavaScript-to-Rust bridge communication is used — the HTML content is purely presentational.


## Running the Counter Example

The `examples/counter_app.rs` program, covered earlier in the "Bidirectional JSON Bridge" section, registers an increment handler and updates the UI state dynamically through the bridge:

```rust
use webkit_rust::WebKitApp;
use serde_json::json;
use std::sync::{Arc, Mutex};

fn main() {
    let mut app = WebKitApp::new("Counter Demo", 400, 300);

    let counter = Arc::new(Mutex::new(0));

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

This compiles the Objective-C helper code, opens a native desktop window, loads the HTML markup, and connects the button clicks to the Rust mutex logic through the JSON bridge.


## Markdown Viewer Example

The `examples/markdown_viewer.rs` program demonstrates a more realistic application: a split-pane Markdown file browser that lists `.md` files from the filesystem and renders their contents. It registers two bridge handlers — `list-files` to scan the workspace directory for Markdown files, and `read-file` to load and return file contents:

```rust
use std::fs;
use std::path::Path;
use serde_json::json;
use webkit_rust::WebKitApp;

fn main() {
    println!("Starting webkit-rust Markdown Viewer app...");

    let mut app = WebKitApp::new("Markdown Viewer — webkit-rust", 900, 700);

    app.register_handler("list-files", |_payload| {
        let dir = ".";

        let mut files = Vec::new();
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file() && path.extension().map_or(false, |ext| ext == "md") {
                    if let Some(p_str) = path.to_str() {
                        files.push(p_str.to_string());
                    }
                }
            }
        }

        if files.is_empty() {
            if let Ok(entries) = fs::read_dir("webkit-rust") {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_file() && path.extension().map_or(false, |ext| ext == "md") {
                        if let Some(p_str) = path.to_str() {
                            files.push(p_str.to_string());
                        }
                    }
                }
            }
        }

        json!({ "files": files })
    });

    app.register_handler("read-file", |payload| {
        let path_str = payload.get("path").and_then(|v| v.as_str()).unwrap_or("");

        let path = Path::new(path_str);
        if path.exists() && path.is_file() {
            match fs::read_to_string(path) {
                Ok(content) => json!({ "content": content, "path": path_str }),
                Err(e) => json!({ "error": format!("Could not read file: {}", e) }),
            }
        } else {
            json!({ "error": format!("File not found: {}", path_str) })
        }
    });

    // HTML with sidebar file list and content viewer pane
    // ... (full HTML/CSS/JS in the source file)

    app.load_html(html);
    app.run();

    println!("App loop terminated successfully.");
}
```

The JavaScript side uses two `window.webkit_rust.invoke()` calls: `list-files` populates a sidebar with clickable file entries, and `read-file` fetches and displays the selected file's content in the main viewer pane.

To run this example on a macOS system:

```bash
cargo run --example markdown_viewer -p webkit-rust
```

This example shows how multiple bridge handlers can cooperate to build a functional desktop tool — scanning the local filesystem from Rust, sending results to the WebKit UI, and responding to user selections.


## Wrap-up

The **webkit-rust** crate demonstrates the most advanced Rust patterns in this book:

- **Unsafe FFI boundaries** — calling Objective-C via `extern "C"` declarations that the Rust type system cannot verify, wrapped in a safe public API that it can.
- **RAII and `Drop`** — the `Drop` trait guarantees that every native window created is destroyed when the `WebKitApp` goes out of scope, eliminating the entire class of resource-leak bugs that plague manual cleanup in C.
- **`catch_unwind` for FFI safety** — preventing a Rust panic from propagating across a C ABI boundary, where it would be undefined behavior.
- **`Box<dyn Fn(Value) -> Value>`** — storing heterogeneous closures as trait objects in a `HashMap`, enabling an open-ended set of named command handlers.

The `unsafe` keyword appears extensively here, which may seem at odds with Rust's safety reputation. It is not a contradiction — `unsafe` is a scoping mechanism that tells the compiler "this region contains operations I am taking responsibility for verifying, because you cannot." The public API of `WebKitApp` is entirely safe: users register handlers, load HTML, and call `run()` — none of which requires them to think about raw pointers or ABI compatibility. The `unsafe` is encapsulated in the implementation, not exposed to the user.

This is the fundamental architecture of the Rust ecosystem's relationship with unsafe code: platform and library crates absorb the `unsafe` so that application code above them can be `safe`. The entire Linux kernel interface, the entire C standard library, every system call — all accessed safely by Rust application code through carefully audited `unsafe` wrappers.

You now have a complete toolkit: text processing, classical AI algorithms, statistical reasoning, symbolic mathematics, knowledge graph queries, local LLM integration, and graphical interfaces. The final chapter surveys what has been built and suggests where to go next — because the most interesting applications are the ones that combine several of these pieces into something that could not be built with any single tool alone.
