# webkit-rust

A lightweight Rust framework for building native macOS desktop apps with WebKit (WKWebView), ported from Common Lisp `webkit-cl`.

Your Rust code controls the native window, registers command handlers, and communicates with the web UI through a bidirectional, JSON-based message-passing bridge.

## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| C FFI (Foreign Function Interface) | Binding to compiled Objective-C/Cocoa bridge |
| Unsafe Rust & Raw Pointers | Wrapping raw pointers safely in `WebKitApp` and `WebKitAppInner` |
| ARC Compilation in `build.rs` | Compiling Objective-C with ARC (`-fobjc-arc` flag) |
| Interior Mutability | Mutating captured state inside `Fn` handlers using `Rc<RefCell<T>>` |
| JSON Serialization | Exchanging messages using `serde_json::Value` |
| RAII Resource Cleanup | Implementing `Drop` trait on inner structs to free C allocations |
| FFI Panic Shielding | Wrapping handlers in `std::panic::catch_unwind` |

## API

| Method | Description |
|--------|-------------|
| `WebKitApp::new(title, width, height)` | Initialize Cocoa application window and `WKWebView` |
| `run()` | Start the event runloop (blocks the thread) |
| `quit()` | Request the application to quit |
| `load_html(html)` | Load inline HTML string |
| `load_url(url)` | Navigate WebView to a URL (http, https, file) |
| `load_file(path)` | Load local HTML file |
| `eval_js(js)` | Run JavaScript in WebView context (fire-and-forget) |
| `set_title(title)` | Change the window title |
| `set_size(width, height)` | Resize the window |
| `set_resizable(resizable)` | Toggle window resizability |
| `register_handler(command, handler)` | Register a JS callback message handler closure |

## Setup & Running Examples

This crate only runs on **macOS** and compiles the Objective-C source file using the system clang compiler.

To run the simple Hello World example:
```bash
cargo run -p webkit-rust --example hello_world
```

To run the Counter bridge app:
```bash
cargo run -p webkit-rust --example counter_app
```

To run the Markdown Viewer (file-system bridge app):
```bash
cargo run -p webkit-rust --example markdown_viewer
```

## Source

Ported from [loving-common-lisp/src/webkit-cl](https://github.com/mark-watson/loving-common-lisp).

## License

Copyright Mark Watson. Apache 2 License.
