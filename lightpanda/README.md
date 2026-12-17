# lightpanda

A Rust client for the [Lightpanda](https://github.com/lightpanda-io/browser) headless browser, ported from Common Lisp `lightpanda`.

Shells out to the Lightpanda binary to fetch JS-rendered web pages. No server process required.

## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| `std::process::Command` | Spawning the `lightpanda` binary |
| `std::env::var()` | Reading `LIGHTPANDA_BINARY` env var |
| Builder pattern | `FetchOptions` with chained setters |
| `Default` trait | `FetchOptions::default()` / `DumpFormat::default()` |
| `Display` / `FromStr` | `DumpFormat`, `WaitUntil`, `StripMode` enums |
| Custom error enum | `LightpandaError` with Io, Utf8, ProcessFailed variants |
| `From` trait | Error conversion for `?` operator |

## API

| Function | Description |
|----------|-------------|
| `fetch_url(url, &opts)` | Fetch JS-rendered content → `String` |
| `extract_links(html)` | Extract `href` link strings from HTML |
| `fetch_and_extract_links(url, &opts)` | Fetch + extract links in one call |
| `lightpanda_binary()` | Get the configured binary path |

### FetchOptions Builder

```rust
use lightpanda::{FetchOptions, DumpFormat, WaitUntil, StripMode};

let opts = FetchOptions::new()
    .dump(DumpFormat::Markdown)      // html, markdown, semantic_tree, semantic_tree_text
    .obey_robots(true)               // respect robots.txt
    .wait_until(WaitUntil::NetworkIdle)
    .wait_ms(3000)
    .strip_modes(vec![StripMode::Js, StripMode::Css])
    .with_base(true)
    .with_frames(true)
    .log_level("info");
```

## Dependencies

- [`lightpanda`](https://github.com/lightpanda-io/browser/releases/tag/nightly) binary on your PATH

## Configuration

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `LIGHTPANDA_BINARY` | `lightpanda` | Path to the lightpanda binary |
| `LIGHTPANDA_DISABLE_TELEMETRY` | — | Set to `true` to disable telemetry |

## Build & Test

```bash
# Unit tests (offline)
cargo test -p lightpanda

# Integration tests (requires lightpanda on PATH)
cargo test -p lightpanda -- --ignored
```

## Library Example

```rust,no_run
use lightpanda::{fetch_url, FetchOptions, DumpFormat};

// Fetch HTML (default)
let html = fetch_url("https://example.com", &FetchOptions::default()).unwrap();
println!("{html}");

// Fetch as Markdown (great for LLM input)
let opts = FetchOptions::new().dump(DumpFormat::Markdown);
let md = fetch_url("https://example.com", &opts).unwrap();

// Fetch and extract links
let links = lightpanda::fetch_and_extract_links(
    "https://example.com",
    &FetchOptions::default(),
).unwrap();
```

## CLI Tool

The crate also provides a CLI binary (`lightpanda-cli`):

```bash
# Fetch HTML
cargo run --bin lightpanda-cli -- https://example.com

# Fetch as Markdown
cargo run --bin lightpanda-cli -- --format markdown https://markwatson.com/

# Extract links only
cargo run --bin lightpanda-cli -- --links-only https://markwatson.com/

# Fetch with stripped JS/CSS
cargo run --bin lightpanda-cli -- --format html --strip js,css https://example.com

# Full help
cargo run --bin lightpanda-cli -- --help
```

Run the library example (requires `lightpanda` on PATH):

```bash
cargo run --example lightpanda-example -- https://markwatson.com/
```

## Source

Ported from [loving-common-lisp/src/lightpanda](https://github.com/mark-watson/loving-common-lisp).

## License

Copyright Mark Watson. Apache 2 License.
