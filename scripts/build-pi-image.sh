#!/usr/bin/env bash
# =============================================================================
# `scripts/build-pi-image.sh` — Seal a Working Pi 4 / Pi 5 into a Clean,
# Distributable Raspberry Pi Imager `.img.xz` Golden Appliance!
#
# Implements `orata/docs/appliance.md` "Building the image" checklist safely:
#   Run this right before shutting down a golden Pi 4 / Pi 5 build SSD to wipe
#   all personal keys, Wi-Fi passwords, bash history, SSH host keys, and
#   `/etc/machine-id`, arming `baffle-firstboot.service` for the next boot!
# =============================================================================
set -euo pipefail

if [ "${1:-}" != "--confirm-seal-golden-image" ]; then
  cat <<'EOF'
Usage: sudo bash ./scripts/build-pi-image.sh --confirm-seal-golden-image

WARNING: Only run this on a staging Pi SSD that you are about to clone into a
distributable `.img.xz` for Raspberry Pi Imager! It wipes:
  - /var/lib/baffle/{vault.enc, appliance_auth.json, .env, sessions, sip/threads}
  - /etc/ssh/ssh_host_* (regenerated automatically on next boot by baffle-firstboot)
  - /etc/machine-id
  - Shell history & /var/log/baffle/*
EOF
  exit 1
fi

[ "$(id -u)" = "0" ] || { echo "Must run as root" >&2; exit 1; }

systemctl stop baffle-appliance.service || true

rm -rf /var/lib/baffle/vault.enc \
       /var/lib/baffle/appliance_auth.json \
       /var/lib/baffle/.env \
       /var/lib/baffle/.firstboot-done \
       /var/lib/baffle/sessions \
       /var/lib/baffle/sip \
       /var/lib/baffle/email \
       /var/lib/baffle/maneuver_runs \
       /var/log/baffle/*

touch /var/lib/baffle/.golden-image-unclaimed
chown -R baffle:baffle /var/lib/baffle

rm -f /etc/ssh/ssh_host_*
: >/etc/machine-id
rm -f /root/.bash_history /home/*/.bash_history 2>/dev/null || true

systemctl enable baffle-firstboot.service baffle-appliance.service
sync

echo "✓ Golden image sealed! Run 'sudo poweroff', image the drive, and compress with 'xz -T0 -9 baffle-pi.img'."