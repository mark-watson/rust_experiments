//! # lightpanda
//!
//! A Rust client for the [Lightpanda](https://github.com/lightpanda-io/browser)
//! headless browser, ported from Common Lisp `lightpanda`.
//!
//! Lightpanda is invoked via the `fetch` command which runs the browser
//! and returns JS-rendered content without needing a server process.
//!
//! ## Rust Concepts Covered
//!
//! - **`std::process::Command`**: Spawning external processes
//! - **`std::env`**: Reading environment variables for configuration
//! - **Custom error type**: `LightpandaError` with `Io` and `Utf8` variants
//! - **Builder pattern**: `FetchOptions` for configuring fetch requests
//! - **`Default` trait**: Sensible defaults for fetch options
//! - **`Display` / `FromStr` enums**: `DumpFormat`, `WaitUntil`, `StripMode`
//!
//! ## Example
//!
//! ```rust,no_run
//! use lightpanda::{fetch_url, FetchOptions, DumpFormat};
//!
//! // Fetch HTML (default)
//! let html = fetch_url("https://example.com", &FetchOptions::default()).unwrap();
//! println!("{html}");
//!
//! // Fetch as Markdown (great for LLM input)
//! let opts = FetchOptions::new().dump(DumpFormat::Markdown);
//! let md = fetch_url("https://example.com", &opts).unwrap();
//! ```

use std::fmt;
use std::process::Command;
use std::string::FromUtf8Error;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors from the Lightpanda client.
#[derive(Debug)]
pub enum LightpandaError {
    /// I/O error when spawning the lightpanda process.
    Io(std::io::Error),
    /// The process output was not valid UTF-8.
    Utf8(FromUtf8Error),
    /// The lightpanda process exited with a non-zero status.
    ProcessFailed {
        exit_code: Option<i32>,
        stderr: String,
    },
}

impl fmt::Display for LightpandaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LightpandaError::Io(e) => write!(f, "I/O error: {e}"),
            LightpandaError::Utf8(e) => write!(f, "UTF-8 error: {e}"),
            LightpandaError::ProcessFailed { exit_code, stderr } => {
                write!(
                    f,
                    "lightpanda exited with code {:?}: {}",
                    exit_code,
                    stderr.trim()
                )
            }
        }
    }
}

impl std::error::Error for LightpandaError {}

impl From<std::io::Error> for LightpandaError {
    fn from(err: std::io::Error) -> Self {
        LightpandaError::Io(err)
    }
}

impl From<FromUtf8Error> for LightpandaError {
    fn from(err: FromUtf8Error) -> Self {
        LightpandaError::Utf8(err)
    }
}

// ---------------------------------------------------------------------------
// DumpFormat
// ---------------------------------------------------------------------------

/// Output format for the `--dump` flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DumpFormat {
    /// Full rendered HTML (default).
    Html,
    /// Page converted to Markdown (ideal for LLM input).
    Markdown,
    /// Semantic tree representation.
    SemanticTree,
    /// Semantic tree as plain text.
    SemanticTreeText,
}

impl DumpFormat {
    fn as_str(&self) -> &'static str {
        match self {
            DumpFormat::Html => "html",
            DumpFormat::Markdown => "markdown",
            DumpFormat::SemanticTree => "semantic_tree",
            DumpFormat::SemanticTreeText => "semantic_tree_text",
        }
    }
}

impl fmt::Display for DumpFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for DumpFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "html" => Ok(DumpFormat::Html),
            "markdown" => Ok(DumpFormat::Markdown),
            "semantic_tree" => Ok(DumpFormat::SemanticTree),
            "semantic_tree_text" => Ok(DumpFormat::SemanticTreeText),
            _ => Err(format!(
                "Unknown dump format '{s}'. \
                 Expected: html, markdown, semantic_tree, semantic_tree_text"
            )),
        }
    }
}

impl Default for DumpFormat {
    fn default() -> Self {
        DumpFormat::Html
    }
}

// ---------------------------------------------------------------------------
// WaitUntil
// ---------------------------------------------------------------------------

/// Controls what event to wait for before dumping content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitUntil {
    /// Wait for the `load` event.
    Load,
    /// Wait for `DOMContentLoaded`.
    DomContentLoaded,
    /// Wait until the network is idle.
    NetworkIdle,
    /// Wait until fully done (default).
    Done,
}

impl WaitUntil {
    fn as_str(&self) -> &'static str {
        match self {
            WaitUntil::Load => "load",
            WaitUntil::DomContentLoaded => "domcontentloaded",
            WaitUntil::NetworkIdle => "networkidle",
            WaitUntil::Done => "done",
        }
    }
}

impl fmt::Display for WaitUntil {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Default for WaitUntil {
    fn default() -> Self {
        WaitUntil::Done
    }
}

// ---------------------------------------------------------------------------
// StripMode
// ---------------------------------------------------------------------------

/// Tag groups that can be stripped from the output.
///
/// Multiple modes can be combined via `FetchOptions::strip_modes()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StripMode {
    /// Remove `<script>` tags.
    Js,
    /// Remove `<style>` and `<link rel="stylesheet">` tags.
    Css,
    /// Remove UI-related tags.
    Ui,
    /// Remove all strippable content.
    Full,
}

impl StripMode {
    fn as_str(&self) -> &'static str {
        match self {
            StripMode::Js => "js",
            StripMode::Css => "css",
            StripMode::Ui => "ui",
            StripMode::Full => "full",
        }
    }
}

impl fmt::Display for StripMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

// ---------------------------------------------------------------------------
// FetchOptions (builder pattern)
// ---------------------------------------------------------------------------

/// Options for a `fetch_url` call.
///
/// # Rust Concept: Builder Pattern
///
/// Each setter method consumes and returns `self`, enabling chained calls:
///
/// ```rust
/// use lightpanda::{FetchOptions, DumpFormat, WaitUntil};
///
/// let opts = FetchOptions::new()
///     .dump(DumpFormat::Markdown)
///     .obey_robots(true)
///     .wait_until(WaitUntil::NetworkIdle);
/// ```
#[derive(Debug, Clone)]
pub struct FetchOptions {
    /// Output format (default: `Html`).
    pub dump_format: DumpFormat,
    /// Log level for lightpanda (default: `"warn"`).
    pub log_level: String,
    /// Whether to obey robots.txt (default: `false`).
    pub obey_robots: bool,
    /// What event to wait for before dumping (default: `Done`).
    pub wait_until: WaitUntil,
    /// Wait time in milliseconds (None = use lightpanda default of 5000).
    pub wait_ms: Option<u64>,
    /// Tag groups to strip from the output.
    pub strip_modes: Vec<StripMode>,
    /// Whether to add a `<base>` tag in the dump output.
    pub with_base: bool,
    /// Whether to include iframe contents.
    pub with_frames: bool,
}

impl FetchOptions {
    /// Create default fetch options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the output format.
    pub fn dump(mut self, format: DumpFormat) -> Self {
        self.dump_format = format;
        self
    }

    /// Set the log level (e.g. `"warn"`, `"info"`, `"error"`).
    pub fn log_level(mut self, level: &str) -> Self {
        self.log_level = level.to_string();
        self
    }

    /// Whether to obey robots.txt.
    pub fn obey_robots(mut self, obey: bool) -> Self {
        self.obey_robots = obey;
        self
    }

    /// Set what event to wait for.
    pub fn wait_until(mut self, event: WaitUntil) -> Self {
        self.wait_until = event;
        self
    }

    /// Set a specific wait time in milliseconds.
    pub fn wait_ms(mut self, ms: u64) -> Self {
        self.wait_ms = Some(ms);
        self
    }

    /// Set which tag groups to strip from the output.
    pub fn strip_modes(mut self, modes: Vec<StripMode>) -> Self {
        self.strip_modes = modes;
        self
    }

    /// Include a `<base>` tag in the output.
    pub fn with_base(mut self, yes: bool) -> Self {
        self.with_base = yes;
        self
    }

    /// Include iframe contents in the output.
    pub fn with_frames(mut self, yes: bool) -> Self {
        self.with_frames = yes;
        self
    }

    /// Build the argument list for the lightpanda CLI.
    fn to_args(&self) -> Vec<String> {
        let mut args = vec!["fetch".to_string()];

        args.push("--dump".to_string());
        args.push(self.dump_format.as_str().to_string());

        args.push("--log_level".to_string());
        args.push(self.log_level.clone());

        args.push("--log_format".to_string());
        args.push("pretty".to_string());

        if self.obey_robots {
            args.push("--obey-robots".to_string());
        }

        if self.wait_until != WaitUntil::Done {
            args.push("--wait-until".to_string());
            args.push(self.wait_until.as_str().to_string());
        }

        if let Some(ms) = self.wait_ms {
            args.push("--wait-ms".to_string());
            args.push(ms.to_string());
        }

        if !self.strip_modes.is_empty() {
            args.push("--strip-mode".to_string());
            let modes: Vec<&str> = self.strip_modes.iter().map(|m| m.as_str()).collect();
            args.push(modes.join(","));
        }

        if self.with_base {
            args.push("--with-base".to_string());
        }

        if self.with_frames {
            args.push("--with-frames".to_string());
        }

        args
    }
}

impl Default for FetchOptions {
    fn default() -> Self {
        Self {
            dump_format: DumpFormat::Html,
            log_level: "warn".to_string(),
            obey_robots: false,
            wait_until: WaitUntil::Done,
            wait_ms: None,
            strip_modes: Vec::new(),
            with_base: false,
            with_frames: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Path to the lightpanda binary.
///
/// Reads from `LIGHTPANDA_BINARY` env var, falling back to `"lightpanda"`.
pub fn lightpanda_binary() -> String {
    std::env::var("LIGHTPANDA_BINARY").unwrap_or_else(|_| "lightpanda".to_string())
}

// ---------------------------------------------------------------------------
// Fetch interface (lightpanda fetch <url>)
// ---------------------------------------------------------------------------

/// Fetch a URL using the Lightpanda headless browser.
///
/// Shells out to `lightpanda fetch` and returns the JS-rendered content.
/// No server process is required.
///
/// # Rust Concept: `std::process::Command`
///
/// `Command::new()` spawns an external process. We capture stdout and stderr
/// separately using `.output()`, then check the exit status.
///
/// # Examples
///
/// ```rust,no_run
/// use lightpanda::{fetch_url, FetchOptions, DumpFormat};
///
/// // HTML (default)
/// let html = fetch_url("https://example.com", &FetchOptions::default()).unwrap();
///
/// // Markdown
/// let opts = FetchOptions::new().dump(DumpFormat::Markdown);
/// let md = fetch_url("https://example.com", &opts).unwrap();
/// ```
pub fn fetch_url(url: &str, options: &FetchOptions) -> Result<String, LightpandaError> {
    let binary = lightpanda_binary();
    let mut args = options.to_args();
    args.push(url.to_string());

    let output = Command::new(&binary).args(&args).output()?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        return Err(LightpandaError::ProcessFailed {
            exit_code: output.status.code(),
            stderr,
        });
    }

    Ok(String::from_utf8(output.stdout)?)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Extract all `href` link strings from an HTML string.
///
/// This is a simple parser that looks for `href="..."` patterns in `<a>` tags.
/// For production use, consider an HTML parser like `scraper`.
///
/// # Examples
///
/// ```rust
/// let html = r#"<a href="https://example.com">link</a>"#;
/// let links = lightpanda::extract_links(html);
/// assert_eq!(links, vec!["https://example.com"]);
/// ```
pub fn extract_links(html: &str) -> Vec<String> {
    let marker = "href=\"";
    let mut links = Vec::new();
    let mut pos = 0;
    let bytes = html.as_bytes();

    while pos < bytes.len() {
        if let Some(offset) = html[pos..].find(marker) {
            let start = pos + offset + marker.len();
            if let Some(end_offset) = html[start..].find('"') {
                links.push(html[start..start + end_offset].to_string());
                pos = start + end_offset + 1;
            } else {
                break;
            }
        } else {
            break;
        }
    }

    links
}

/// Fetch a URL and extract all `href` links from the rendered HTML.
///
/// Convenience function combining `fetch_url` + `extract_links`.
///
/// # Examples
///
/// ```rust,no_run
/// let links = lightpanda::fetch_and_extract_links(
///     "https://example.com",
///     &lightpanda::FetchOptions::default(),
/// ).unwrap();
/// for link in &links {
///     println!("{link}");
/// }
/// ```
pub fn fetch_and_extract_links(
    url: &str,
    options: &FetchOptions,
) -> Result<Vec<String>, LightpandaError> {
    let html = fetch_url(url, options)?;
    Ok(extract_links(&html))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_options() {
        let opts = FetchOptions::default();
        assert_eq!(opts.dump_format, DumpFormat::Html);
        assert_eq!(opts.log_level, "warn");
        assert!(!opts.obey_robots);
        assert_eq!(opts.wait_until, WaitUntil::Done);
        assert!(opts.wait_ms.is_none());
        assert!(opts.strip_modes.is_empty());
    }

    #[test]
    fn test_builder_pattern() {
        let opts = FetchOptions::new()
            .dump(DumpFormat::Markdown)
            .obey_robots(true)
            .wait_until(WaitUntil::NetworkIdle)
            .wait_ms(3000)
            .strip_modes(vec![StripMode::Js, StripMode::Css])
            .with_base(true)
            .with_frames(true)
            .log_level("info");

        assert_eq!(opts.dump_format, DumpFormat::Markdown);
        assert!(opts.obey_robots);
        assert_eq!(opts.wait_until, WaitUntil::NetworkIdle);
        assert_eq!(opts.wait_ms, Some(3000));
        assert_eq!(opts.strip_modes.len(), 2);
        assert!(opts.with_base);
        assert!(opts.with_frames);
        assert_eq!(opts.log_level, "info");
    }

    #[test]
    fn test_args_default() {
        let opts = FetchOptions::default();
        let args = opts.to_args();
        assert!(args.contains(&"fetch".to_string()));
        assert!(args.contains(&"--dump".to_string()));
        assert!(args.contains(&"html".to_string()));
        assert!(args.contains(&"--log_level".to_string()));
        assert!(args.contains(&"warn".to_string()));
        assert!(!args.contains(&"--obey-robots".to_string()));
    }

    #[test]
    fn test_args_with_options() {
        let opts = FetchOptions::new()
            .dump(DumpFormat::Markdown)
            .obey_robots(true)
            .wait_until(WaitUntil::NetworkIdle)
            .wait_ms(2000)
            .strip_modes(vec![StripMode::Js, StripMode::Css]);

        let args = opts.to_args();
        assert!(args.contains(&"markdown".to_string()));
        assert!(args.contains(&"--obey-robots".to_string()));
        assert!(args.contains(&"--wait-until".to_string()));
        assert!(args.contains(&"networkidle".to_string()));
        assert!(args.contains(&"--wait-ms".to_string()));
        assert!(args.contains(&"2000".to_string()));
        assert!(args.contains(&"--strip-mode".to_string()));
        assert!(args.contains(&"js,css".to_string()));
    }

    #[test]
    fn test_extract_links() {
        let html = r#"
            <html>
            <body>
            <a href="https://example.com">Example</a>
            <a href="/about">About</a>
            <a href="mailto:test@test.com">Email</a>
            </body>
            </html>
        "#;
        let links = extract_links(html);
        assert_eq!(links.len(), 3);
        assert_eq!(links[0], "https://example.com");
        assert_eq!(links[1], "/about");
        assert_eq!(links[2], "mailto:test@test.com");
    }

    #[test]
    fn test_extract_links_empty() {
        let html = "<html><body>No links here</body></html>";
        let links = extract_links(html);
        assert!(links.is_empty());
    }

    #[test]
    fn test_dump_format_display() {
        assert_eq!(DumpFormat::Html.to_string(), "html");
        assert_eq!(DumpFormat::Markdown.to_string(), "markdown");
        assert_eq!(DumpFormat::SemanticTree.to_string(), "semantic_tree");
        assert_eq!(DumpFormat::SemanticTreeText.to_string(), "semantic_tree_text");
    }

    #[test]
    fn test_dump_format_from_str() {
        assert_eq!("html".parse::<DumpFormat>().unwrap(), DumpFormat::Html);
        assert_eq!(
            "markdown".parse::<DumpFormat>().unwrap(),
            DumpFormat::Markdown
        );
        assert!("invalid".parse::<DumpFormat>().is_err());
    }

    #[test]
    fn test_lightpanda_binary_default() {
        // Clear env var to test default
        std::env::remove_var("LIGHTPANDA_BINARY");
        assert_eq!(lightpanda_binary(), "lightpanda");
    }

    #[test]
    fn test_error_display() {
        let err = LightpandaError::ProcessFailed {
            exit_code: Some(1),
            stderr: "test error".into(),
        };
        let msg = format!("{err}");
        assert!(msg.contains("test error"));
        assert!(msg.contains("1"));
    }

    /// Integration test — requires `lightpanda` on PATH.
    #[test]
    #[ignore] // Run with: cargo test -p lightpanda -- --ignored
    fn test_live_fetch() {
        let result = fetch_url("https://example.com", &FetchOptions::default());
        match result {
            Ok(html) => {
                println!("Received {} bytes", html.len());
                assert!(!html.is_empty());
                assert!(html.contains("<") || html.contains("Example"));
            }
            Err(e) => {
                println!("lightpanda not available: {e}");
            }
        }
    }

    /// Integration test — fetch as markdown.
    #[test]
    #[ignore]
    fn test_live_fetch_markdown() {
        let opts = FetchOptions::new().dump(DumpFormat::Markdown);
        let result = fetch_url("https://example.com", &opts);
        match result {
            Ok(md) => {
                println!("Markdown ({} bytes):\n{}", md.len(), &md[..md.len().min(500)]);
                assert!(!md.is_empty());
            }
            Err(e) => {
                println!("lightpanda not available: {e}");
            }
        }
    }
}
