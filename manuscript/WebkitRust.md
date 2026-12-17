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
    // Only compile on macOS, as WKWebView and Cocoa are Apple-specific frameworks.
    #[cfg(target_os = "macos")]
    {
        let mut build = cc::Build::new();
        build.file("src/webkit_rust.m").flag("-fobjc-arc");

        // Enable Web Inspector in debug builds
        if std::env::var("PROFILE").unwrap_or_default() == "debug" {
            build.define("DEBUG", "1");
        }

        build.compile("webkit_rust");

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

`WebKitAppInner` implements the `Drop` trait. When a `WebKitApp` variable falls out of scope, Rust automatically runs the `drop` method. This calls our native C function `wkrst_destroy(self.handle)`. That function runs on the main thread, disconnects the bridge handler and callback, stops loading, closes the window, and clears the retained Objective-C fields before freeing the C wrapper. The explicit cleanup matters: `free()` alone does not release Objective-C objects stored in a C struct. This is the Resource Acquisition Is Initialization (RAII) pattern applied carefully at an FFI boundary, rather than an automatic consequence of calling `free`.


## Bidirectional JSON Bridge

To route user actions from the HTML interface to the Rust backend, we register command handler closures inside our application. JavaScript code inside the WebKit engine can trigger these handlers asynchronously.

We implement the safe constructor and registration methods:

```rust
use std::ffi::CString;

/// Convert a Rust string for FFI, naming the argument in the panic message.
///
/// C strings cannot contain interior NUL bytes; failing loudly here beats
/// truncating silently or panicking deep inside FFI with no context.
fn to_cstring(s: &str, what: &str) -> CString {
    CString::new(s).unwrap_or_else(|_| panic!("{what} must not contain NUL bytes"))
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

    /// Load raw HTML content directly into the web view.
    pub fn load_html(&self, html: &str) {
        let c_html = to_cstring(html, "HTML content");
        unsafe {
            wkrst_load_html(self.inner.handle, c_html.as_ptr());
        }
    }

    /// Evaluate JavaScript code within the web view context (fire-and-forget).
    pub fn eval_js(&self, js: &str) {
        let c_js = to_cstring(js, "JavaScript source");
        unsafe {
            wkrst_eval_js(self.inner.handle, c_js.as_ptr());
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

    // ... load_url, load_file, quit, set_title, set_size, set_resizable
}
```

C strings end at the first NUL (zero) byte, so a Rust string containing one cannot be passed to C unchanged, and `CString::new` returns an error for it. The `to_cstring` helper turns that error into a panic message that names the offending argument ("HTML content must not contain NUL bytes"), which is much easier to debug than a bare `unwrap()` failure.

Notice that `run` takes `&self`, not `&mut self`. While the Cocoa runloop is running, JavaScript can call back into Rust at any moment through `bridge_dispatch`, which reads the handler table through the raw `userdata` pointer. Rust's aliasing rules say that while a `&mut` reference to some data is alive, no other reference to that data may be used — even one created from a raw pointer in `unsafe` code. If `run` held `&mut self` for the whole runloop, every callback would break that rule, which is undefined behavior even if it seems to work. With `run(&self)` and a shared `&` reference in the dispatcher, all the references alive at the same time are shared, read-only ones, which is allowed.

The bridge communication is handled by the `bridge_dispatch` callback function. Because it is invoked from the native Objective-C runtime, it is marked `unsafe extern "C"` and shields the runloop from any Rust panics using `catch_unwind`:

```rust
use std::ffi::CStr;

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
```

A few safety points in `bridge_dispatch` deserve attention. It checks every incoming pointer for null before dereferencing it, because dereferencing a null pointer is undefined behavior. It converts `userdata` with `&*(userdata as *const WebKitAppInner)` — a *shared* reference, for the aliasing reason explained above; looking up a handler only needs to read. And it returns the reply in memory allocated with `libc::malloc`, because the Objective-C side releases it with C's `free`: memory must always be freed by the same allocator that allocated it, so a Rust `String` or `CString` cannot simply be handed across.


## Hello World Example

The `examples/hello_world.rs` program demonstrates the minimal setup required to open a native macOS window with WebKit-rendered HTML content. It creates a window, loads an inline HTML page styled with modern CSS (glassmorphism, gradients, animations), and runs the Cocoa event loop — no bridge handlers needed:

```rust
use webkit_rust::WebKitApp;

fn main() {
    println!("Starting webkit-rust Hello World example...");

    let app = WebKitApp::new("Hello webkit-rust", 600, 400);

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

The `examples/counter_app.rs` program registers five handlers (`increment`, `decrement`, `reset`, `get-count`, and `get-system-info`) that share one counter and update the UI through the bridge. The page's buttons call them with, for example, `await window.webkit_rust.invoke('increment', {})`. The listing below omits the long HTML string:

```rust
use serde_json::json;
use std::cell::RefCell;
use std::rc::Rc;
use webkit_rust::WebKitApp;

fn main() {
    println!("Starting webkit-rust Counter App bridge example...");

    // Create the window
    let mut app = WebKitApp::new("Counter — webkit-rust", 500, 520);

    // Share state using Rc + RefCell for closure captures
    let counter = Rc::new(RefCell::new(0));

    // Register bridge handlers
    let c = Rc::clone(&counter);
    app.register_handler("increment", move |_payload| {
        let mut val = c.borrow_mut();
        *val += 1;
        println!("[Rust] Handler 'increment' called. New count = {}", *val);
        json!({ "count": *val })
    });

    let c = Rc::clone(&counter);
    app.register_handler("decrement", move |_payload| {
        let mut val = c.borrow_mut();
        *val -= 1;
        println!("[Rust] Handler 'decrement' called. New count = {}", *val);
        json!({ "count": *val })
    });

    let c = Rc::clone(&counter);
    app.register_handler("reset", move |_payload| {
        let mut val = c.borrow_mut();
        *val = 0;
        println!("[Rust] Handler 'reset' called. Count reset to 0");
        json!({ "count": *val })
    });

    let c = Rc::clone(&counter);
    app.register_handler("get-count", move |_payload| {
        let val = c.borrow();
        json!({ "count": *val })
    });

    app.register_handler("get-system-info", |_payload| {
        println!("[Rust] Handler 'get-system-info' called.");
        json!({
            "language": "Rust",
            "version": env!("CARGO_PKG_VERSION"),
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
        })
    });

    // Beautiful UI with interactive counter controls
    let html = r#"<!DOCTYPE html>
    ... HTML, CSS, and JavaScript omitted; see the example file ...
    "#;

    app.load_html(html);
    app.run();

    println!("App loop terminated successfully.");
}
```

To run this example on a macOS system:

```bash
cargo run --example counter_app -p webkit-rust
```

This compiles the Objective-C helper code, opens a native desktop window, loads the HTML markup, and connects the button clicks to the Rust handlers through the JSON bridge.

The shared counter is an `Rc<RefCell<i32>>`. Each handler closure must own what it captures (`register_handler` requires `'static` closures), so every handler gets its own clone of the `Rc` — a cheap reference-counted pointer to the *same* counter, not a copy of the number. `RefCell` then allows mutation through those shared pointers: `borrow_mut()` returns a guard that gives temporary write access, and `borrow()` gives read access, with Rust checking at runtime that no two writers overlap. We don't need the thread-safe `Arc<Mutex<i32>>` here because every handler runs on the main Cocoa thread.


## Markdown Viewer Example

The `examples/markdown_viewer.rs` program demonstrates a more realistic application: a split-pane Markdown file browser that lists `.md` files from the filesystem and renders their contents. It registers two bridge handlers — `list-files` to scan the workspace directory for Markdown files, and `read-file` to load and return file contents. Again, the listing omits the HTML string:

```rust
use serde_json::json;
use std::fs;
use std::path::Path;
use webkit_rust::WebKitApp;

fn main() {
    println!("Starting webkit-rust Markdown Viewer app...");

    // Create a 900x700 window
    let mut app = WebKitApp::new("Markdown Viewer — webkit-rust", 900, 700);

    // Register file listing handler
    app.register_handler("list-files", |_payload| {
        let dir = "."; // Current directory
        println!("[Rust] Listing files in directory: {}", dir);

        let mut files = Vec::new();
        // Traverse the current workspace directory for Markdown files
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file() && path.extension().is_some_and(|ext| ext == "md") {
                    if let Some(p_str) = path.to_str() {
                        files.push(p_str.to_string());
                    }
                }
            }
        }

        // Also check one level deep or standard folders if needed, but listing current directory is standard.
        // Let's also scan "webkit-rust" subdirectory if we are running from root workspace
        if files.is_empty() {
            if let Ok(entries) = fs::read_dir("webkit-rust") {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_file() && path.extension().is_some_and(|ext| ext == "md") {
                        if let Some(p_str) = path.to_str() {
                            files.push(p_str.to_string());
                        }
                    }
                }
            }
        }

        json!({ "files": files })
    });

    // Register file reading handler
    app.register_handler("read-file", |_payload| {
        let path_str = _payload.get("path").and_then(|v| v.as_str()).unwrap_or("");
        println!("[Rust] Reading file: {}", path_str);

        let path = Path::new(path_str);
        if path.exists() && path.is_file() {
            match fs::read_to_string(path) {
                Ok(content) => {
                    json!({
                        "content": content,
                        "path": path_str
                    })
                }
                Err(e) => {
                    json!({ "error": format!("Could not read file: {}", e) })
                }
            }
        } else {
            json!({ "error": format!("File not found or invalid: {}", path_str) })
        }
    });

    // Beautiful UI with file selector sidebar and viewer pane
    let html = r#"<!DOCTYPE html>
    ... HTML, CSS, and JavaScript omitted; see the example file ...
    "#;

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
- **RAII and `Drop`** — the `Drop` trait guarantees that the teardown path runs when the `WebKitApp` goes out of scope. The native function must explicitly disconnect callbacks and release the retained Objective-C fields; calling `free()` on the C wrapper alone would leak them.
- **`catch_unwind` for FFI safety** — preventing a Rust panic from propagating across a C ABI boundary, where it would be undefined behavior.
- **`Box<dyn Fn(Value) -> Value>`** — storing heterogeneous closures as trait objects in a `HashMap`, enabling an open-ended set of named command handlers.

The `unsafe` keyword appears extensively here, which may seem at odds with Rust's safety reputation. It is not a contradiction — `unsafe` is a scoping mechanism that tells the compiler "this region contains operations I am taking responsibility for verifying, because you cannot." The public API of `WebKitApp` is entirely safe: users register handlers, load HTML, and call `run()` — none of which requires them to think about raw pointers or ABI compatibility. The `unsafe` is encapsulated in the implementation, not exposed to the user.

This is the fundamental architecture of the Rust ecosystem's relationship with unsafe code: platform and library crates absorb the `unsafe` so that application code above them can be `safe`. The entire Linux kernel interface, the entire C standard library, every system call — all accessed safely by Rust application code through carefully audited `unsafe` wrappers.

You now have a complete toolkit: text processing, classical AI algorithms, statistical reasoning, symbolic mathematics, knowledge graph queries, local LLM integration, and graphical interfaces. Two chapters later show two further directions: calling Rust from Python, and coordinating several conversational LLM agents with asynchronous messages. The final chapter surveys what has been built and suggests where to go next, because the most interesting applications are the ones that combine several of these pieces into something that could not be built with any single tool alone.
