fn main() {
    // Only compile on macOS, as WKWebView and Cocoa are Apple-specific frameworks.
    #[cfg(target_os = "macos")]
    {
        let mut build = cc::Build::new();
        build.file("src/webkit_rust.m")
             .flag("-fobjc-arc");

        // Enable Web Inspector in debug builds
        if std::env::var("PROFILE").unwrap_or_default() == "debug" {
            build.define("DEBUG", "1");
        }

        build.compile("webkit_rust");

        println!("cargo:rustc-link-lib=framework=Cocoa");
        println!("cargo:rustc-link-lib=framework=WebKit");
    }
}
