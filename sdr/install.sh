#!/bin/sh
# Install the SDR app for the BandWagon launcher: sudo sdr/install.sh   (safe to run again)
set -e
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
SRC=$(cd "$(dirname "$0")" && pwd)
DST=/opt/apps/sdr

# Also installs the nightly auto-update from GitHub releases (bandwagon-update; settings in /etc/bandwagon/update.conf).

# the receiver needs numpy and the rtl-sdr library; the display needs pygame (the launcher installer adds it);
# the sensor band (SENS) needs rtl_433
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-numpy python3-pygame rtl-sdr librtlsdr0 rtl-433

install -d "$DST"
install -m 644 "$SRC"/*.py "$DST"/
install -m 755 "$SRC"/sdr-start "$DST"/
install -m 644 "$SRC"/app.json "$DST"/

# auto-update: once a night, the newest GitHub release (bandwagon-update --check to see, --rollback to go back)
install -d -m 755 /etc/bandwagon
install -m 755 "$SRC/bandwagon-update" /usr/local/sbin/bandwagon-update
[ -f /etc/bandwagon/update.conf ] || cat > /etc/bandwagon/update.conf <<UPDEOF
# BandWagon auto-update (sudo bandwagon-update --check). enabled = no turns it off.
repo = donaldvail-maker/BandWagon
enabled = yes
UPDEOF
cat > /etc/systemd/system/bandwagon-update.service <<UPDEOF
[Unit]
Description=Install the newest BandWagon release from GitHub
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/usr/local/sbin/bandwagon-update
Nice=10
UPDEOF
cat > /etc/systemd/system/bandwagon-update.timer <<UPDEOF
[Unit]
Description=Check for a BandWagon update once a night

[Timer]
OnCalendar=*-*-* 03:20
RandomizedDelaySec=30min
Persistent=true

[Install]
WantedBy=timers.target
UPDEOF
systemctl daemon-reload
systemctl enable --now bandwagon-update.timer

# the kernel's TV-tuner drivers grab the dongle first; the app talks to it directly through librtlsdr instead
cat > /etc/modprobe.d/blacklist-rtl-sdr.conf <<'EOF'
# BandWagon: let the SDR app own the RTL-SDR dongle (applies from the next boot)
blacklist dvb_usb_rtl28xxu
blacklist rtl2832
blacklist rtl2832_sdr
blacklist r820t
EOF

for L in /opt/bandwagon-launcher /opt/sdrterm-launcher; do [ -f "$L/launcher.py" ] && { python3 "$L/launcher.py" --validate "$DST" || true; break; }; done
echo "Installed to $DST. Reboot once so the kernel drivers stay out of the way."
