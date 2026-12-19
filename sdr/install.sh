#!/bin/sh
# Install the SDR app for the BandWagon launcher: sudo sdr/install.sh   (safe to run again)
set -e
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
SRC=$(cd "$(dirname "$0")" && pwd)
DST=/opt/apps/sdr

# the receiver needs numpy and the rtl-sdr library; the display needs pygame (the launcher installer adds it)
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-numpy python3-pygame rtl-sdr librtlsdr0

install -d "$DST"
install -m 644 "$SRC"/*.py "$DST"/
install -m 755 "$SRC"/sdr-start "$DST"/
install -m 644 "$SRC"/app.json "$DST"/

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
