#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_DIR="$HOME/.config/systemd/user"
APP_DIR="$HOME/.local/share/applications"
AUTOSTART_DIR="$HOME/.config/autostart"
SERVICE_FILE="$SERVICE_DIR/yt-clean-pipeline.service"
DESKTOP_FILE="$APP_DIR/yt-clean-pipeline.desktop"

chmod +x "$PROJECT_DIR/scripts/start.sh"
mkdir -p "$SERVICE_DIR" "$APP_DIR" "$AUTOSTART_DIR"

# Install desktop launcher (opens web UI, ensures service is up)
cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=YT Clean Pipeline
Comment=Remove background music from YouTube videos
Exec=bash -c 'systemctl --user start yt-clean-pipeline.service 2>/dev/null || true; xdg-open http://127.0.0.1:8765'
Icon=multimedia-volume-control
Terminal=false
Categories=AudioVideo;Video;
EOF

if command -v systemctl >/dev/null 2>&1 && systemctl --user status >/dev/null 2>&1; then
    cat > "$SERVICE_FILE" <<EOF
[Unit]
Description=YT Clean Pipeline Local Web Service
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$PROJECT_DIR
Environment="PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
ExecStart=$PROJECT_DIR/scripts/start.sh
Restart=always
RestartSec=3

[Install]
WantedBy=default.target
EOF
    systemctl --user daemon-reload
    systemctl --user enable --now yt-clean-pipeline.service
    echo "systemd --user service installed and started."
else
    # Fallback autostart entry if systemd user bus is unavailable
    cp "$DESKTOP_FILE" "$AUTOSTART_DIR/yt-clean-pipeline.desktop"
    nohup "$PROJECT_DIR/scripts/start.sh" >"$PROJECT_DIR/data/server.log" 2>&1 &
    echo "Started background server (systemd user bus unavailable; installed XDG autostart fallback)."
fi
