#!/usr/bin/env bash
# Install and start the trading-nimble user service (run on the GPU server, after `make setup`).
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$HOME/.config/systemd/user"
cp "$repo/deploy/trading-nimble.service" "$HOME/.config/systemd/user/trading-nimble.service"
systemctl --user daemon-reload
systemctl --user enable trading-nimble
systemctl --user restart trading-nimble
echo "installed; logs: journalctl --user -u trading-nimble -f"
echo "linger (needed to start after a reboot without login): $(loginctl show-user "$USER" -p Linger --value 2>/dev/null || echo unknown)"
