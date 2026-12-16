#!/usr/bin/env bash
# =============================================================================
# Baffle Pi-hole-Grade 1-Command Installer for Raspberry Pi 4 & Raspberry Pi 5
# (`scripts/install-pi-appliance.sh`)
#
# Supports BOTH:
#   - Raspberry Pi 4 (2GB / 4GB / 8GB, ARM64 Debian 12 Bookworm or Debian 13 Trixie, USB 3.0 SSD)
#   - Raspberry Pi 5 (4GB / 8GB / 16GB, ARM64 Debian 12/13, PCIe M.2 NVMe HAT or USB 3.0 SSD)
#
# Usage (1 command on fresh Raspberry Pi OS Lite 64-bit):
#   sudo bash ./scripts/install-pi-appliance.sh [--port 8080] [--hostname baffle] [--with-chromium]
#
# What it does (idempotent, non-clobbering, zero C compilation required):
#   1. Detects Pi 4 vs Pi 5 hardware & checks SD-card vs USB/NVMe SSD storage.
#   2. Installs Node.js 22 LTS (ARM64), ffmpeg, espeak-ng, avahi-daemon (for http://baffle.local),
#      and logrotate — ZERO 30-minute Asterisk C build needed (pure-JS SIP + 2-leg RTP hairpin!).
#   3. On Pi 5 (or `--with-chromium`), installs system `/usr/bin/chromium` for local Web maneuvers.
#   4. Creates unprivileged `baffle` system account + `/var/lib/baffle` (`0700`) persistent vault/state.
#   5. Installs & enables hardened `baffle-firstboot.service` + `baffle-appliance.service`
#      (`NoNewPrivileges=yes`, `ProtectSystem=strict`, tailored Pi 4 / Pi 5 `MemoryMax`).
#   6. Prints a Pi-hole-style completion card with `http://baffle.local:8080` ready for 1-click claim!
# =============================================================================
set -euo pipefail

PORT=8080
BIND=""
HOSTNAME_ALIAS="baffle"
WITH_CHROMIUM="auto"
WITH_WHISPER="auto"
WITH_PIPER="auto"
REPO_SRC="$(cd "$(dirname "$0")/.." && pwd)"
INSTALL_DIR="/opt/baffle"
STATE_DIR="/var/lib/baffle"
CONF_DIR="/etc/baffle"

while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="${2:-8080}"; shift 2 ;;
    --bind) BIND="${2:-}"; shift 2 ;;
    --hostname) HOSTNAME_ALIAS="${2:-baffle}"; shift 2 ;;
    --with-chromium) WITH_CHROMIUM="yes"; shift ;;
    --no-chromium) WITH_CHROMIUM="no"; shift ;;
    --with-whisper) WITH_WHISPER="yes"; shift ;;
    --no-whisper) WITH_WHISPER="no"; shift ;;
    --with-piper) WITH_PIPER="yes"; shift ;;
    --no-piper) WITH_PIPER="no"; shift ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

[ "$(id -u)" = "0" ] || { echo "Please run as root: sudo bash $0" >&2; exit 1; }

# --- 1. Hardware & Storage Detection (Pi 4 vs Pi 5) --------------------------
DT_MODEL="Linux ARM64 Host"
if [ -r /proc/device-tree/model ]; then
  DT_MODEL="$(tr -d '\0' </proc/device-tree/model)"
fi

RAM_MB="$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)"
ROOT_DEV="$(findmnt -n -o SOURCE / 2>/dev/null || echo unknown)"

PI_TIER="pi4"
MEM_MAX="1024M"
if echo "$DT_MODEL" | grep -qi "Raspberry Pi 5"; then
  PI_TIER="pi5"
  MEM_MAX="2560M"
elif [ "$RAM_MB" -ge 7000 ]; then
  PI_TIER="pi5"
  MEM_MAX="2048M"
elif [ "$RAM_MB" -lt 3500 ]; then
  MEM_MAX="640M"
fi

echo "======================================================================"
echo "  Baffle Home Appliance Installer"
echo "  Hardware : ${DT_MODEL} (${RAM_MB} MB RAM -> profile: ${PI_TIER})"
echo "  Storage  : ${ROOT_DEV}"
echo "======================================================================"

if echo "$ROOT_DEV" | grep -qi "mmcblk"; then
  echo "  [!] Note: Root filesystem is on microSD (${ROOT_DEV})."
  echo "      For 24/7 longevity, USB 3.0 SSD (Pi 4) or M.2 NVMe SSD (Pi 5) is recommended."
fi

# --- 2. OS Packages & Node.js 22 LTS -----------------------------------------
echo "==> [1/6] Installing system audio, mDNS (baffle.local) & security packages..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y --no-install-recommends \
  ca-certificates curl gnupg jq ffmpeg espeak-ng sox \
  avahi-daemon libnss-mdns logrotate rsync

if ! command -v node >/dev/null 2>&1 || [ "$(node -v | tr -d 'v' | cut -d. -f1)" -lt 22 ]; then
  echo "==> [2/6] Installing Node.js 22 LTS..."
  curl -fsSL https://deb.nodesource.com/setup_22.x | bash -
  apt-get install -y --no-install-recommends nodejs
else
  echo "==> [2/6] Node.js $(node -v) already installed."
fi

# Install system Chromium automatically on Pi 5 (>=4GB) or when explicitly requested
INSTALL_CHROMIUM=0
if [ "$WITH_CHROMIUM" = "yes" ]; then
  INSTALL_CHROMIUM=1
elif [ "$WITH_CHROMIUM" = "auto" ] && [ "$PI_TIER" = "pi5" ] && [ "$RAM_MB" -ge 3600 ]; then
  INSTALL_CHROMIUM=1
fi

if [ "$INSTALL_CHROMIUM" = "1" ]; then
  echo "==> [3/6] Installing system Chromium for local Accessibility-Tree Web maneuvers (${PI_TIER})..."
  apt-get install -y --no-install-recommends chromium || apt-get install -y --no-install-recommends chromium-browser || true
else
  echo "==> [3/6] Skipping heavy local Chromium on ${PI_TIER} (Pure-JS SIP Voice + Statutory Email active; pass --with-chromium to include)."
fi

# --- 3. Unprivileged `baffle` User & Persistent Directories ------------------
echo "==> [4/6] Provisioning unprivileged 'baffle' service user & directories..."
if ! id baffle >/dev/null 2>&1; then
  useradd --system --home-dir "$STATE_DIR" --create-home --shell /usr/sbin/nologin --groups audio baffle
fi

install -d -m 755 "$INSTALL_DIR"
install -d -m 750 -o root -g baffle "$CONF_DIR"
install -d -m 700 -o baffle -g baffle "$STATE_DIR"
install -d -m 750 -o baffle -g baffle /var/log/baffle

rsync -a --delete \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude 'test/fixtures' \
  "$REPO_SRC/" "$INSTALL_DIR/"

cd "$INSTALL_DIR"
npm install --omit=dev --ignore-scripts --no-audit --no-fund
chown -R root:root "$INSTALL_DIR"
chmod 755 "$INSTALL_DIR/bin/baffle.js" "$INSTALL_DIR/scripts/baffle-firstboot.sh"
[ -f "$INSTALL_DIR/scripts/update-pi-appliance.sh" ] && chmod 755 "$INSTALL_DIR/scripts/update-pi-appliance.sh"

# --- 3b. Optional Local Offline Speech Stack (Pi 5 `whisper.cpp` + `piper`) ---
WHISPER_MODEL_FILE="${STATE_DIR}/models/ggml-tiny.en.bin"
PIPER_BIN_FILE="${INSTALL_DIR}/piper/piper"
PIPER_MODEL_FILE="${STATE_DIR}/models/piper/en_US-lessac-low.onnx"

INSTALL_WHISPER=0
if [ "$WITH_WHISPER" = "yes" ]; then
  INSTALL_WHISPER=1
elif [ "$WITH_WHISPER" = "auto" ] && [ "$PI_TIER" = "pi5" ] && [ "$RAM_MB" -ge 7000 ]; then
  INSTALL_WHISPER=1
fi

if [ "$INSTALL_WHISPER" = "1" ]; then
  install -d -m 750 -o baffle -g baffle "${STATE_DIR}/models"
  if ! command -v whisper-cli >/dev/null 2>&1 && [ ! -x /usr/local/bin/whisper-cli ]; then
    echo "==> [4b/6] Building/installing local whisper.cpp (whisper-cli) for offline Pi 5 call screening..."
    if apt-get install -y --no-install-recommends git cmake g++ make >/dev/null 2>&1; then
      TMP_W="$(mktemp -d)"
      if git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git "$TMP_W/whisper.cpp" >/dev/null 2>&1; then
        cmake -B "$TMP_W/whisper.cpp/build" -S "$TMP_W/whisper.cpp" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF >/dev/null 2>&1 && \
          cmake --build "$TMP_W/whisper.cpp/build" --config Release -j "$(nproc)" >/dev/null 2>&1 || true
        if [ -x "$TMP_W/whisper.cpp/build/bin/whisper-cli" ]; then
          install -m 755 "$TMP_W/whisper.cpp/build/bin/whisper-cli" /usr/local/bin/whisper-cli
        fi
      fi
      rm -rf "$TMP_W"
    fi
  fi
  if [ -x /usr/local/bin/whisper-cli ] && [ ! -s "$WHISPER_MODEL_FILE" ]; then
    curl -fsSL -L "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en.bin" \
      -o "$WHISPER_MODEL_FILE" >/dev/null 2>&1 || rm -f "$WHISPER_MODEL_FILE"
    [ -s "$WHISPER_MODEL_FILE" ] && chown baffle:baffle "$WHISPER_MODEL_FILE" && chmod 640 "$WHISPER_MODEL_FILE"
  fi
fi

INSTALL_PIPER=0
if [ "$WITH_PIPER" = "yes" ]; then
  INSTALL_PIPER=1
elif [ "$WITH_PIPER" = "auto" ] && [ "$PI_TIER" = "pi5" ] && [ "$(uname -m)" = "aarch64" ]; then
  INSTALL_PIPER=1
fi

if [ "$INSTALL_PIPER" = "1" ]; then
  install -d -m 750 -o baffle -g baffle "${STATE_DIR}/models/piper"
  if [ ! -x "$PIPER_BIN_FILE" ]; then
    echo "==> [4c/6] Provisioning local neural Piper TTS (ARM64, fallback: espeak-ng)..."
    TMP_P="$(mktemp -d)"
    if curl -fsSL -L "https://github.com/rhasspy/piper/releases/latest/download/piper_linux_aarch64.tar.gz" \
      -o "$TMP_P/piper.tar.gz" >/dev/null 2>&1; then
      tar -xzf "$TMP_P/piper.tar.gz" -C "$INSTALL_DIR" >/dev/null 2>&1 || true
      chown -R root:root "$INSTALL_DIR/piper" 2>/dev/null || true
    fi
    rm -rf "$TMP_P"
  fi
  if [ -x "$PIPER_BIN_FILE" ] && [ ! -s "$PIPER_MODEL_FILE" ]; then
    VOICE_BASE="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/low/en_US-lessac-low.onnx"
    curl -fsSL -L "$VOICE_BASE" -o "$PIPER_MODEL_FILE" >/dev/null 2>&1 || rm -f "$PIPER_MODEL_FILE"
    curl -fsSL -L "${VOICE_BASE}.json" -o "${PIPER_MODEL_FILE}.json" >/dev/null 2>&1 || rm -f "${PIPER_MODEL_FILE}.json"
    chown -R baffle:baffle "${STATE_DIR}/models/piper" 2>/dev/null || true
  fi
fi

# --- 4. Bind Address & Config (`/etc/baffle/appliance.env`) ------------------
if [ -z "$BIND" ]; then
  BIND="$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") print $(i+1)}' | head -1)"
  [ -n "$BIND" ] || BIND="0.0.0.0"
fi

if [ ! -f "$CONF_DIR/appliance.env" ]; then
  cat >"$CONF_DIR/appliance.env" <<EOF
BAFFLE_HOME=${STATE_DIR}
BAFFLE_APPLIANCE_HOST=${BIND}
BAFFLE_APPLIANCE_PORT=${PORT}
BAFFLE_CHROMIUM_PATH=/usr/bin/chromium
BAFFLE_WHISPER_BIN=/usr/local/bin/whisper-cli
BAFFLE_WHISPER_MODEL=${WHISPER_MODEL_FILE}
BAFFLE_PIPER_BIN=${PIPER_BIN_FILE}
BAFFLE_PIPER_MODEL=${PIPER_MODEL_FILE}
NODE_OPTIONS=--max-old-space-size=$( [ "$PI_TIER" = "pi5" ] && echo "1024" || echo "512" )
EOF
  chown root:baffle "$CONF_DIR/appliance.env"
  chmod 640 "$CONF_DIR/appliance.env"
fi

# Configure mDNS (`http://baffle.local`) if requested
if [ -n "$HOSTNAME_ALIAS" ] && [ -d /etc/avahi/services ]; then
  cat >/etc/avahi/services/baffle.service <<EOF
<?xml version="1.0" standalone='no'?>
<!DOCTYPE service-group SYSTEM "avahi-service.dtd">
<service-group>
  <name replace-wildcards="yes">Baffle Sovereign Shield on %h</name>
  <service>
    <type>_http._tcp</type>
    <port>${PORT}</port>
  </service>
</service-group>
EOF
  systemctl restart avahi-daemon >/dev/null 2>&1 || true
fi

# --- 5. Log Rotation & Hardened systemd Services -----------------------------
echo "==> [5/6] Installing logrotate & hardened systemd units (MemoryMax=${MEM_MAX})..."
cat >/etc/logrotate.d/baffle-appliance <<'EOF'
/var/log/baffle/*.log {
    weekly
    rotate 8
    compress
    delaycompress
    missingok
    notifempty
    create 0640 baffle baffle
}
EOF

install -m 755 "$INSTALL_DIR/scripts/baffle-firstboot.sh" /usr/local/bin/baffle-firstboot.sh

cat >/etc/systemd/system/baffle-firstboot.service <<'EOF'
[Unit]
Description=Baffle First-Boot Unique Device Identity Provisioner
After=network-online.target
Wants=network-online.target
Before=baffle-appliance.service
ConditionPathExists=!/var/lib/baffle/.firstboot-done

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/local/bin/baffle-firstboot.sh
StandardOutput=journal+console
StandardError=journal+console

[Install]
WantedBy=multi-user.target
EOF

cat >/etc/systemd/system/baffle-appliance.service <<EOF
[Unit]
Description=Baffle Sovereign Home SIP Shield & Anti-Friction Appliance (${PI_TIER})
After=network-online.target baffle-firstboot.service avahi-daemon.service
Wants=network-online.target baffle-firstboot.service

[Service]
Type=simple
User=baffle
Group=baffle
EnvironmentFile=${CONF_DIR}/appliance.env
WorkingDirectory=${STATE_DIR}
ExecStart=/usr/bin/node ${INSTALL_DIR}/bin/baffle.js appliance --host \${BAFFLE_APPLIANCE_HOST} --port \${BAFFLE_APPLIANCE_PORT}
Restart=always
RestartSec=4

# Hardened systemd sandbox (modeled on orata-web.service)
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=yes
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectControlGroups=yes
RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX
ReadWritePaths=${STATE_DIR} /var/log/baffle
MemoryMax=${MEM_MAX}

[Install]
WantedBy=multi-user.target
EOF

echo "==> [6/6] Starting baffle-appliance..."
systemctl daemon-reload
systemctl enable baffle-firstboot.service >/dev/null 2>&1 || true
systemctl enable baffle-appliance.service >/dev/null 2>&1 || true
systemctl restart baffle-appliance.service

sleep 2
LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
[ -n "$LAN_IP" ] || LAN_IP="$BIND"
MDNS_HOST="$(hostname 2>/dev/null || echo baffle)"

cat <<EOF

  ╭────────────────────────────────────────────────────────────────────╮
  │  ✓ Baffle Home Appliance is LIVE (${PI_TIER^^})                             │
  │                                                                    │
  │    Open in any phone or laptop browser on your Wi-Fi:              │
  │      1. http://${MDNS_HOST}.local:${PORT}/                                │
  │      2. http://${LAN_IP}:${PORT}/                                  │
  │                                                                    │
  │    Next (1 Click): Paste your AI API key & cell number on screen!  │
  │    Logs: sudo journalctl -u baffle-appliance -f                    │
  ╰────────────────────────────────────────────────────────────────────╯

EOF