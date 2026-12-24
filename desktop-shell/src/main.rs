#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::env;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use muda::{Menu, PredefinedMenuItem, Submenu};
use tao::dpi::LogicalSize;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder};
use tao::window::WindowBuilder;
use wry::WebViewBuilder;

#[derive(Debug, Clone)]
enum AppEvent {
    BackendReady(String),
    BackendFailed(String),
}

const SPLASH_HTML: &str = r#"<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8" />
<style>
  html, body {
    margin: 0; width: 100%; height: 100%;
    background: #0a0c10; color: #f1f3f7;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    display: flex; align-items: center; justify-content: center;
    user-select: none;
  }
  .box { text-align: center; max-width: 420px; padding: 28px; }
  .logo {
    width: 52px; height: 52px; margin: 0 auto 16px; border-radius: 14px;
    background: linear-gradient(135deg, #2563eb 0%, #0ea5e9 100%);
    box-shadow: 0 6px 24px rgba(37,99,235,0.4);
    display: flex; align-items: center; justify-content: center;
    font-size: 24px; font-weight: 700;
  }
  .title { font-size: 17px; font-weight: 650; margin-bottom: 6px; }
  .sub { font-size: 13px; color: #9ca4b4; line-height: 1.5; }
  .bar {
    margin-top: 18px; width: 220px; height: 4px; border-radius: 4px;
    background: rgba(255,255,255,0.1); overflow: hidden; margin-left: auto; margin-right: auto;
  }
  .fill {
    width: 45%; height: 100%; background: #3b82f6;
    animation: slide 1.1s infinite ease-in-out;
  }
  @keyframes slide {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(260%); }
  }
</style>
</head>
<body>
  <div class="box">
    <div class="logo">✦</div>
    <div class="title">RestorePhoto Studio</div>
    <div class="sub" id="msg">Starte lokale Restaurierungs- &amp; OKLab-Engine …</div>
    <div class="bar"><div class="fill"></div></div>
  </div>
</body>
</html>"#;

fn pick_free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(8420)
}

fn resolve_project_root() -> PathBuf {
    if let Ok(explicit) = env::var("RESTOREPHOTO_ROOT") {
        let p = PathBuf::from(explicit);
        if p.is_dir() {
            return p;
        }
    }

    if let Ok(exe) = env::current_exe() {
        // Inside macOS RestorePhoto.app/Contents/MacOS/restorephoto-studio:
        // check Resources/project_root.txt if packaged, or walk up parents in dev builds
        if let Some(macos_dir) = exe.parent() {
            let marker = macos_dir.join("../Resources/project_root.txt");
            if let Ok(txt) = std::fs::read_to_string(&marker) {
                let candidate = PathBuf::from(txt.trim());
                if candidate.is_dir() {
                    return candidate;
                }
            }
        }

        let mut cur: Option<&Path> = exe.parent();
        while let Some(dir) = cur {
            if dir.join("pyproject.toml").is_file() && dir.join("src/restorephoto").is_dir() {
                return dir.to_path_buf();
            }
            cur = dir.parent();
        }
    }

    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn resolve_python_executable(root: &Path) -> PathBuf {
    if let Ok(py) = env::var("RESTOREPHOTO_PYTHON") {
        let p = PathBuf::from(py);
        if p.is_file() {
            return p;
        }
    }

    #[cfg(target_os = "windows")]
    {
        let win_venv_w = root.join(".venv\\Scripts\\pythonw.exe");
        if win_venv_w.is_file() {
            return win_venv_w;
        }
        let win_venv = root.join(".venv\\Scripts\\python.exe");
        if win_venv.is_file() {
            return win_venv;
        }
        PathBuf::from("python")
    }

    #[cfg(not(target_os = "windows"))]
    {
        let unix_venv = root.join(".venv/bin/python");
        if unix_venv.is_file() {
            return unix_venv;
        }
        PathBuf::from("python3")
    }
}

fn augmented_path_env() -> String {
    let existing = env::var("PATH").unwrap_or_default();
    #[cfg(target_os = "macos")]
    {
        let home = env::var("HOME").unwrap_or_default();
        let extra = format!(
            "/opt/homebrew/bin:/usr/local/bin:{}/.local/bin:{}/.cargo/bin",
            home, home
        );
        if existing.is_empty() {
            extra
        } else {
            format!("{}:{}", extra, existing)
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        existing
    }
}

fn spawn_python_backend(root: &Path, port: u16) -> Result<Child, String> {
    let python = resolve_python_executable(root);
    let mut cmd = Command::new(&python);
    cmd.current_dir(root)
        .args([
            "-m",
            "restorephoto.server",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
        ])
        .env("PATH", augmented_path_env())
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    let ui_dist = root.join("desktop-ui/dist");
    if ui_dist.is_dir() {
        cmd.env("RESTOREPHOTO_UI_DIST", &ui_dist);
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    cmd.spawn()
        .map_err(|e| format!("Python-Backend konnte nicht gestartet werden ({:?}): {}", python, e))
}

fn check_health(port: u16) -> bool {
    let addr: SocketAddr = format!("127.0.0.1:{}", port).parse().unwrap();
    if let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(250)) {
        let _ = stream.set_read_timeout(Some(Duration::from_millis(350)));
        let req = format!(
            "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
            port
        );
        if stream.write_all(req.as_bytes()).is_ok() {
            let mut resp = String::new();
            let _ = stream.read_to_string(&mut resp);
            return resp.contains("200 OK") && resp.contains("\"ok\":true");
        }
    }
    false
}

fn build_native_menu() -> Menu {
    let menu = Menu::new();
    let app_submenu = Submenu::new("RestorePhoto", true);
    let _ = app_submenu.append(&PredefinedMenuItem::about(None, None));
    let _ = app_submenu.append(&PredefinedMenuItem::separator());
    let _ = app_submenu.append(&PredefinedMenuItem::hide(None));
    let _ = app_submenu.append(&PredefinedMenuItem::hide_others(None));
    let _ = app_submenu.append(&PredefinedMenuItem::show_all(None));
    let _ = app_submenu.append(&PredefinedMenuItem::separator());
    let _ = app_submenu.append(&PredefinedMenuItem::quit(None));

    let edit_submenu = Submenu::new("Bearbeiten", true);
    let _ = edit_submenu.append(&PredefinedMenuItem::undo(None));
    let _ = edit_submenu.append(&PredefinedMenuItem::redo(None));
    let _ = edit_submenu.append(&PredefinedMenuItem::separator());
    let _ = edit_submenu.append(&PredefinedMenuItem::cut(None));
    let _ = edit_submenu.append(&PredefinedMenuItem::copy(None));
    let _ = edit_submenu.append(&PredefinedMenuItem::paste(None));
    let _ = edit_submenu.append(&PredefinedMenuItem::select_all(None));

    let window_submenu = Submenu::new("Fenster", true);
    let _ = window_submenu.append(&PredefinedMenuItem::minimize(None));
    let _ = window_submenu.append(&PredefinedMenuItem::maximize(None));
    let _ = window_submenu.append(&PredefinedMenuItem::close_window(None));

    let _ = menu.append(&app_submenu);
    let _ = menu.append(&edit_submenu);
    let _ = menu.append(&window_submenu);
    menu
}

fn stop_backend(child_slot: &Arc<Mutex<Option<Child>>>) {
    if let Ok(mut guard) = child_slot.lock() {
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn main() {
    let root = resolve_project_root();
    let port = pick_free_port();
    let url = format!("http://127.0.0.1:{}/", port);

    let event_loop = EventLoopBuilder::<AppEvent>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    let menu = build_native_menu();
    #[cfg(target_os = "macos")]
    menu.init_for_nsapp();

    let window = WindowBuilder::new()
        .with_title("RestorePhoto Studio")
        .with_inner_size(LogicalSize::new(1380.0, 880.0))
        .with_min_inner_size(LogicalSize::new(1024.0, 660.0))
        .build(&event_loop)
        .expect("Failed to create desktop window");

    #[cfg(target_os = "windows")]
    {
        use tao::platform::windows::WindowExtWindows;
        unsafe {
            let _ = menu.init_for_hwnd(window.hwnd() as isize);
        }
    }

    let webview = WebViewBuilder::new()
        .with_html(SPLASH_HTML)
        .with_devtools(true)
        .build(&window)
        .expect("Failed to create native WebView");

    let backend_child: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
    match spawn_python_backend(&root, port) {
        Ok(child) => {
            *backend_child.lock().unwrap() = Some(child);
            let target_url = url.clone();
            thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(25);
                while Instant::now() < deadline {
                    if check_health(port) {
                        let _ = proxy.send_event(AppEvent::BackendReady(target_url));
                        return;
                    }
                    thread::sleep(Duration::from_millis(150));
                }
                let _ = proxy.send_event(AppEvent::BackendFailed(
                    "Zeitüberschreitung beim Start der lokalen Python-Engine.".to_string(),
                ));
            });
        }
        Err(err_msg) => {
            let _ = proxy.send_event(AppEvent::BackendFailed(err_msg));
        }
    }

    let cleanup_ref = Arc::clone(&backend_child);
    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;

        match event {
            Event::UserEvent(AppEvent::BackendReady(ready_url)) => {
                let _ = webview.load_url(&ready_url);
            }
            Event::UserEvent(AppEvent::BackendFailed(err)) => {
                let escaped = err.replace('\'', "\\'").replace('\n', " ");
                let _ = webview.evaluate_script(&format!(
                    "document.getElementById('msg').innerText = 'Startfehler: {}';",
                    escaped
                ));
            }
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                stop_backend(&cleanup_ref);
                *control_flow = ControlFlow::Exit;
            }
            Event::LoopDestroyed => {
                stop_backend(&cleanup_ref);
            }
            _ => {}
        }
    });
}
