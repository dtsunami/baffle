#!/usr/bin/env bash
# =============================================================================
# Baffle Raspberry Pi Cluster Decoy Mimic Node Installer
# (`scripts/install-pi-decoy-node.sh`)
#
# Turns any old Raspberry Pi (Pi Zero 2W, Pi 3B+, Pi 4, or Pi 5) into a <45 MB RAM
# Anti-ARTEX & Crypto-Wallet Tarpit Mimic Node streaming HMAC-signed alerts and
# SHA-256 session replays back to your central Baffle Hub / Appliance!
#
# Personas:
#   - crypto-validator-pi   (:8545 Geth EVM Signer + 14.852 ETH / 48,250 USDC HSM Tarpit)
#   - ai-inference-gateway  (:8000 vLLM OpenAI/Anthropic Proxy — hooks ARTEX TestConnection & llmpool)
#   - nas-backup-vault      (:9000 MinIO S3 Cold Wallet & Terraform Backup NAS)
#   - devops-bastion-mcp    (:8788 OpenResty Remote MCP 2025-11-25 Control-Plane Bastion)
#   - iot-ipcam-rtsp        (:8081 Lighttpd Embedded NVR / Facility Controller)
#
# Usage:
#   sudo bash ./scripts/install-pi-decoy-node.sh \
#     --id pi-eth-01 \
#     --persona crypto-validator-pi \
#     --hub http://192.168.1.50:8080 \
#     --secret <HMAC_FROM_CANARY_CLUSTER>
# =============================================================================
set -euo pipefail

NODE_ID="$(hostname 2>/dev/null || echo pi-decoy-01)"
PERSONA="crypto-validator-pi"
PORT=""
HUB_URL=""
CLUSTER_SECRET=""
TARPIT="aggressive"
REPO_SRC="$(cd "$(dirname "$0")/.." && pwd)"
INSTALL_DIR="/opt/baffle"
STATE_DIR="/var/lib/baffle-decoy"
CONF_DIR="/etc/baffle"

while [ $# -gt 0 ]; do
  case "$1" in
    --id) NODE_ID="${2:?}"; shift 2 ;;
    --persona) PERSONA="${2:?}"; shift 2 ;;
    --port) PORT="${2:?}"; shift 2 ;;
    --hub) HUB_URL="${2:?}"; shift 2 ;;
    --secret) CLUSTER_SECRET="${2:?}"; shift 2 ;;
    --tarpit) TARPIT="${2:-aggressive}"; shift 2 ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

[ "$(id -u)" = "0" ] || { echo "Please run as root: sudo bash $0" >&2; exit 1; }

case "$PERSONA" in
  crypto-validator-pi)  DEFAULT_PORT=8545 ;;
  ai-inference-gateway) DEFAULT_PORT=8000 ;;
  nas-backup-vault)     DEFAULT_PORT=9000 ;;
  devops-bastion-mcp)   DEFAULT_PORT=8788 ;;
  iot-ipcam-rtsp)       DEFAULT_PORT=8081 ;;
  *) echo "Unknown --persona '$PERSONA'" >&2; exit 2 ;;
esac
[ -n "$PORT" ] || PORT="$DEFAULT_PORT"

echo "======================================================================"
echo "  🍓 Baffle Pi Cluster Mimic Node Installer"
echo "  Node ID  : ${NODE_ID}"
echo "  Persona  : ${PERSONA} (port :${PORT}, tarpit=${TARPIT})"
echo "  Hub URL  : ${HUB_URL:-standalone-local}"
echo "======================================================================"

export DEBIAN_FRONTEND=noninteractive
if ! command -v node >/dev/null 2>&1 || [ "$(node -v | tr -d 'v' | cut -d. -f1)" -lt 22 ]; then
  apt-get update -qq
  apt-get install -y --no-install-recommends ca-certificates curl gnupg rsync
  curl -fsSL https://deb.nodesource.com/setup_22.x | bash -
  apt-get install -y --no-install-recommends nodejs
fi

if ! id baffle-decoy >/dev/null 2>&1; then
  useradd --system --home-dir "$STATE_DIR" --create-home --shell /usr/sbin/nologin baffle-decoy
fi

install -d -m 755 "$INSTALL_DIR"
install -d -m 750 -o root -g baffle-decoy "$CONF_DIR"
install -d -m 700 -o baffle-decoy -g baffle-decoy "$STATE_DIR" "$STATE_DIR/bait"

rsync -a --delete --exclude node_modules/.cache --exclude .git "$REPO_SRC/" "$INSTALL_DIR/"
(cd "$INSTALL_DIR" && npm install --omit=dev --no-audit --no-fund)

# Tracebit "Rumor of Decoys" Deterrence Banner (cuts AI full-compromise aggressiveness 20% -> 3%)
if ! grep -q "honey-credential tripwires" /etc/issue.net 2>/dev/null; then
  cat >>/etc/issue.net <<'BANNER'
Authorized infrastructure node. Automated honey-credential tripwires & host-isolation telemetry active.
BANNER
fi

cat >"${CONF_DIR}/decoy-node.env" <<EOF
BAFFLE_HOME=${STATE_DIR}
BAFFLE_HUB_URL=${HUB_URL}
BAFFLE_CLUSTER_SECRET=${CLUSTER_SECRET}
NODE_OPTIONS=--max-old-space-size=192
EOF
chmod 640 "${CONF_DIR}/decoy-node.env"
chown root:baffle-decoy "${CONF_DIR}/decoy-node.env"

cat >/etc/systemd/system/baffle-decoy-node.service <<EOF
[Unit]
Description=Baffle Pi Cluster Anti-ARTEX & Crypto Mimic Node (${NODE_ID} / ${PERSONA})
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=baffle-decoy
Group=baffle-decoy
EnvironmentFile=${CONF_DIR}/decoy-node.env
WorkingDirectory=${STATE_DIR}
ExecStart=/usr/bin/node ${INSTALL_DIR}/bin/baffle.js decoy-node --id ${NODE_ID} --persona ${PERSONA} --host 0.0.0.0 --port ${PORT} --tarpit ${TARPIT}
Restart=always
RestartSec=3

NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=yes
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectControlGroups=yes
RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX
ReadWritePaths=${STATE_DIR}
MemoryMax=256M

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable baffle-decoy-node.service >/dev/null 2>&1 || true
systemctl restart baffle-decoy-node.service

echo "✓ Baffle Pi Mimic Node [${NODE_ID}] (${PERSONA}) active on :${PORT}!"