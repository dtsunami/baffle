#!/usr/bin/env bash
# =============================================================================
# `scripts/update-pi-appliance.sh` — Atomic Rollback-Safe Pi 4 / Pi 5 Updater
#
# Upgrades `/opt/baffle` in place while preserving `/var/lib/baffle` (`vault.enc`,
# `appliance_auth.json`, SIP threads, audit chains) and `/etc/baffle/appliance.env`:
#   1. Stages the new release into `/opt/baffle.next` and installs production deps.
#   2. Atomically rotates `/opt/baffle` -> `/opt/baffle.prev` and `.next` -> `/opt/baffle`.
#   3. Restarts `baffle-appliance.service` and probes `/api/appliance/status`.
#   4. Automatically rolls back to `/opt/baffle.prev` if the healthcheck fails!
#
# Usage:
#   sudo bash ./scripts/update-pi-appliance.sh [--src /path/to/new/baffle]
# =============================================================================
set -euo pipefail

REPO_SRC="$(cd "$(dirname "$0")/.." && pwd)"
INSTALL_DIR="/opt/baffle"
STAGE_DIR="/opt/baffle.next"
PREV_DIR="/opt/baffle.prev"
CONF_ENV="/etc/baffle/appliance.env"

while [ $# -gt 0 ]; do
  case "$1" in
    --src) REPO_SRC="${2:?}"; shift 2 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

[ "$(id -u)" = "0" ] || { echo "Please run as root: sudo bash $0" >&2; exit 1; }
[ -f "$REPO_SRC/package.json" ] || { echo "Invalid source directory: $REPO_SRC" >&2; exit 1; }

PORT=8080
HOST="127.0.0.1"
if [ -f "$CONF_ENV" ]; then
  PORT="$(awk -F= '/^BAFFLE_APPLIANCE_PORT=/ {print $2}' "$CONF_ENV" | tr -d '[:space:]')"
  CFG_HOST="$(awk -F= '/^BAFFLE_APPLIANCE_HOST=/ {print $2}' "$CONF_ENV" | tr -d '[:space:]')"
  [ -n "$PORT" ] || PORT=8080
  if [ -n "$CFG_HOST" ] && [ "$CFG_HOST" != "0.0.0.0" ]; then
    HOST="$CFG_HOST"
  fi
fi

echo "==> [1/4] Staging new release from ${REPO_SRC} -> ${STAGE_DIR}..."
rm -rf "$STAGE_DIR"
install -d -m 755 "$STAGE_DIR"
rsync -a --delete \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude 'test/fixtures' \
  "$REPO_SRC/" "$STAGE_DIR/"

# Preserve existing local Piper neural binary across upgrades if present
if [ -d "$INSTALL_DIR/piper" ] && [ ! -d "$STAGE_DIR/piper" ]; then
  cp -a "$INSTALL_DIR/piper" "$STAGE_DIR/piper"
fi

(cd "$STAGE_DIR" && npm install --omit=dev --ignore-scripts --no-audit --no-fund)
chown -R root:root "$STAGE_DIR"
chmod 755 "$STAGE_DIR/bin/baffle.js" "$STAGE_DIR/scripts/baffle-firstboot.sh" "$STAGE_DIR/scripts/update-pi-appliance.sh"

echo "==> [2/4] Atomically rotating ${INSTALL_DIR} (backup: ${PREV_DIR})..."
rm -rf "$PREV_DIR"
if [ -d "$INSTALL_DIR" ]; then
  mv "$INSTALL_DIR" "$PREV_DIR"
fi
mv "$STAGE_DIR" "$INSTALL_DIR"

echo "==> [3/4] Restarting baffle-appliance.service..."
systemctl restart baffle-appliance.service

echo "==> [4/4] Verifying healthcheck on http://${HOST}:${PORT}/api/appliance/status..."
HEALTH_OK=0
for _ in 1 2 3 4 5 6 7 8 9 10; do
  if curl -fsS --max-time 2 "http://${HOST}:${PORT}/api/appliance/status" >/dev/null 2>&1; then
    HEALTH_OK=1
    break
  fi
  sleep 1.5
done

if [ "$HEALTH_OK" = "1" ]; then
  echo "✓ Upgrade healthy! Previous release retained at ${PREV_DIR} for manual rollback if needed."
  exit 0
fi

echo "✗ Healthcheck failed — rolling back to ${PREV_DIR}..." >&2
if [ -d "$PREV_DIR" ]; then
  rm -rf "${INSTALL_DIR}.failed"
  mv "$INSTALL_DIR" "${INSTALL_DIR}.failed"
  mv "$PREV_DIR" "$INSTALL_DIR"
  systemctl restart baffle-appliance.service || true
fi
exit 1