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
<html>
<head>
<meta charset='utf-8'>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, system-ui, sans-serif;
    background: #0a0a0a;
    color: #fafafa;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    height: 100vh;
    gap: 32px;
    user-select: none;
    -webkit-user-select: none;
  }
  .counter-display {
    font-size: 6rem;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    letter-spacing: -4px;
    background: linear-gradient(180deg, #fff 0%, rgba(255,255,255,0.5) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    transition: transform 0.15s ease;
    min-width: 200px;
    text-align: center;
  }
  .counter-display.bump {
    transform: scale(1.1);
  }
  .controls {
    display: flex;
    gap: 12px;
  }
  button {
    font-size: 1.1rem;
    font-weight: 600;
    padding: 12px 28px;
    border: none;
    border-radius: 12px;
    cursor: pointer;
    transition: all 0.2s ease;
    font-family: inherit;
  }
  button:active {
    transform: scale(0.95);
  }
  .btn-primary {
    background: linear-gradient(135deg, #7c3aed, #a855f7);
    color: white;
    box-shadow: 0 4px 14px rgba(124,58,237,0.4);
  }
  .btn-primary:hover {
    box-shadow: 0 6px 20px rgba(124,58,237,0.6);
    transform: translateY(-1px);
  }
  .btn-primary:active {
    transform: scale(0.95) translateY(0);
  }
  .btn-danger {
    background: linear-gradient(135deg, #dc2626, #ef4444);
    color: white;
    box-shadow: 0 4px 14px rgba(220,38,38,0.3);
  }
  .btn-danger:hover {
    box-shadow: 0 6px 20px rgba(220,38,38,0.5);
    transform: translateY(-1px);
  }
  .btn-secondary {
    background: rgba(255,255,255,0.08);
    color: rgba(255,255,255,0.7);
    border: 1px solid rgba(255,255,255,0.1);
  }
  .btn-secondary:hover {
    background: rgba(255,255,255,0.12);
    color: white;
  }
  .info {
    font-size: 0.8rem;
    color: rgba(255,255,255,0.3);
    text-align: center;
    line-height: 1.6;
  }
  .info span {
    color: rgba(255,255,255,0.5);
  }
  h2 {
    font-size: 0.9rem;
    font-weight: 500;
    color: rgba(255,255,255,0.4);
    letter-spacing: 3px;
    text-transform: uppercase;
  }
</style>
</head>
<body>
  <h2>Counter</h2>
  <div class='counter-display' id='counter'>0</div>
  <div class='controls'>
    <button class='btn-danger' onclick='decrement()'>− Minus</button>
    <button class='btn-secondary' onclick='reset()'>Reset</button>
    <button class='btn-primary' onclick='increment()'>+ Plus</button>
  </div>
  <div class='info' id='info'>Loading backend system info...</div>

  <script>
    const display = document.getElementById('counter');
    const info = document.getElementById('info');

    function updateDisplay(count) {
      display.textContent = count;
      display.classList.add('bump');
      setTimeout(() => display.classList.remove('bump'), 150);
    }

    async fn_init() {
      try {
        const result = await window.webkit_rust.invoke('get-count', {});
        updateDisplay(result.count);
        
        const sysInfo = await window.webkit_rust.invoke('get-system-info', {});
        info.innerHTML =
          'Backend: <span>' + sysInfo.language + ' v' + sysInfo.version + '</span>' +
          '<br>Platform: <span>' + sysInfo.os + ' (' + sysInfo.arch + ')</span>';
      } catch(e) {
        info.textContent = 'JS ↔ Rust bridge connection failed';
      }
    }

    async function increment() {
      const result = await window.webkit_rust.invoke('increment', {});
      updateDisplay(result.count);
    }

    async function decrement() {
      const result = await window.webkit_rust.invoke.apply(null, ['decrement', {}]);
      updateDisplay(result.count);
    }

    async function reset() {
      const result = await window.webkit_rust.invoke('reset', {});
      updateDisplay(result.count);
    }

    // Trigger startup load
    setTimeout(fn_init, 200);
  </script>
</body>
</html>"#;

    app.load_html(html);
    app.run();

    println!("App loop terminated successfully.");
}
