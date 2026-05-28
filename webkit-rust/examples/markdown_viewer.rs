use std::fs;
use std::path::Path;
use serde_json::json;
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
                if path.is_file() && path.extension().map_or(false, |ext| ext == "md") {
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
<html>
<head>
<meta charset='utf-8'>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, system-ui, sans-serif;
    background: #111;
    color: #e5e5e5;
    display: flex;
    height: 100vh;
  }
  .sidebar {
    width: 260px;
    min-width: 260px;
    background: #1a1a1a;
    border-right: 1px solid rgba(255,255,255,0.06);
    display: flex;
    flex-direction: column;
    overflow-y: auto;
  }
  .sidebar-header {
    padding: 20px 16px 12px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: rgba(255,255,255,0.3);
  }
  .file-item {
    padding: 10px 16px;
    font-size: 0.9rem;
    cursor: pointer;
    color: rgba(255,255,255,0.6);
    transition: all 0.15s;
    border-left: 3px solid transparent;
  }
  .file-item:hover {
    background: rgba(255,255,255,0.04);
    color: white;
  }
  .file-item.active {
    background: rgba(124,58,237,0.1);
    color: #a78bfa;
    border-left-color: #7c3aed;
  }
  .file-item .name {
    font-weight: 500;
  }
  .file-item .path {
    font-size: 0.75rem;
    color: rgba(255,255,255,0.25);
    margin-top: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .content {
    flex: 1;
    padding: 32px 48px;
    overflow-y: auto;
    font-size: 0.95rem;
    line-height: 1.7;
  }
  .content pre {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 8px;
    padding: 16px 20px;
    overflow-x: auto;
    font-family: 'SF Mono', 'Fira Code', monospace;
    font-size: 0.85rem;
    white-space: pre-wrap;
    word-wrap: break-word;
    color: #c4b5fd;
  }
  .empty-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    height: 100%;
    color: rgba(255,255,255,0.2);
    font-size: 1.1rem;
    gap: 8px;
  }
  .empty-state .icon {
    font-size: 3rem;
    margin-bottom: 8px;
  }
</style>
</head>
<body>
  <div class='sidebar'>
    <div class='sidebar-header'>Markdown Files</div>
    <div id='file-list'>
      <div class='empty-state' style='height:200px;font-size:0.85rem;'>
        Loading workspace...
      </div>
    </div>
  </div>
  <div class='content' id='content'>
    <div class='empty-state'>
      <div class='icon'>📄</div>
      <div>Select a file to view</div>
      <div style='font-size:0.85rem;color:rgba(255,255,255,0.15)'>
        Markdown files fetched from the Rust workspace filesystem
      </div>
    </div>
  </div>

  <script>
    const fileList = document.getElementById('file-list');
    const content = document.getElementById('content');

    function escapeHtml(str) {
      return str.replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;');
    }

    function basename(path) {
      return path.split('/').pop().split('\\').pop();
    }

    async function loadFileList() {
      try {
        const result = await window.webkit_rust.invoke('list-files', {});
        if (result.files && result.files.length > 0) {
          fileList.innerHTML = result.files.map(f => {
            const escapedPath = f.replace(/\\/g, '\\\\').replace(/'/g, "\\'");
            return '<div class="file-item" onclick="loadFile(\'' + escapedPath + '\')">' +
                   '<div class="name">' + escapeHtml(basename(f)) + '</div>' +
                   '<div class="path">' + escapeHtml(f) + '</div>' +
                   '</div>';
          }).join('');
        } else {
          fileList.innerHTML =
            '<div class="empty-state" style="height:200px;font-size:0.85rem;">' +
            'No .md files found</div>';
        }
      } catch(e) {
        fileList.innerHTML =
          '<div class="empty-state" style="height:200px;font-size:0.85rem;">' +
          'Error loading files: ' + e + '</div>';
      }
    }

    async function loadFile(path) {
      // Highlight active item
      document.querySelectorAll('.file-item').forEach(el => {
        el.classList.remove('active');
        if (el.querySelector('.path').textContent === path) {
          el.classList.add('active');
        }
      });

      try {
        const result = await window.webkit_rust.invoke('read-file', { path: path });
        if (result.error) {
          content.innerHTML = '<div class="empty-state">' + escapeHtml(result.error) + '</div>';
        } else {
          content.innerHTML = '<pre>' + escapeHtml(result.content) + '</pre>';
        }
      } catch(e) {
        content.innerHTML = '<div class="empty-state">Error loading file content</div>';
      }
    }

    // Load file list on startup
    setTimeout(loadFileList, 300);
  </script>
</body>
</html>"#;

    app.load_html(html);
    app.run();

    println!("App loop terminated successfully.");
}
