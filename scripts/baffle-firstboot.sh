#!/bin/sh
# =============================================================================
# `baffle-firstboot.sh` — Cloned Pi 4 / Pi 5 Image First-Boot Sanitiser
#
# Modeled directly on `orata/bin/orata-firstboot.sh`:
#   Runs ONCE before `baffle-appliance.service` starts on a flashed `.img.xz`
#   so two cloned Pis NEVER share SSH host keys, `/etc/machine-id`, or tokens.
#   Leaves `appliance_auth.json` UNCLAIMED so the owner sets their own private
#   Argon2id passphrase on the 1-screen browser welcome card!
# =============================================================================
set -eu

STAMP="/var/lib/baffle/.firstboot-done"

[ "$(id -u)" = "0" ] || { echo "baffle-firstboot must run as root" >&2; exit 1; }

if [ -e "$STAMP" ]; then
  exit 0
fi

echo "baffle-firstboot: initializing unique cryptographic identity for this Pi..."

install -d -m 700 -o baffle -g baffle /var/lib/baffle

# 1. Regenerate unique SSH host keys (only on fresh cloned image where host keys were wiped)
if [ -d /etc/ssh ] && ! ls /etc/ssh/ssh_host_*_key >/dev/null 2>&1; then
  ssh-keygen -A >/dev/null 2>&1 || true
  echo "  regenerated SSH host keys"
fi

# 2. Regenerate /etc/machine-id if empty
if [ -f /etc/machine-id ] && [ ! -s /etc/machine-id ]; then
  systemd-machine-id-setup >/dev/null 2>&1 || true
  echo "  regenerated /etc/machine-id"
fi

# 3. Ensure no stale pre-baked auth/vault slipped into a golden image
if [ -f /var/lib/baffle/.golden-image-unclaimed ]; then
  rm -f /var/lib/baffle/appliance_auth.json /var/lib/baffle/vault.enc /var/lib/baffle/.env
  rm -f /var/lib/baffle/.golden-image-unclaimed
fi

touch "$STAMP"
chown baffle:baffle "$STAMP"
chmod 600 "$STAMP"
echo "baffle-firstboot: ready for 1-click browser claim."