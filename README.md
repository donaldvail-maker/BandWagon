<p align="center"><img src="docs/icon.png" alt="BandWagon" width="160"></p>

# BandWagon

A single-purpose SDR receiver for Raspberry Pi, built to boot straight into the app and use as few resources as possible.
It runs as an app of the [Launcher](https://github.com/donaldvail-maker/Launcher), which also starts MeshHop and WingSpy
([WingSpy](https://github.com/donaldvail-maker/WingSpy) has the ADS-B app and the iPhone app).

## Layout
- `sdr/` - the SDR app: receiver, demodulators, spectrum and waterfall, dongle detection, simulator.
- `docs/GIT-IDENTITY.md` - who commits as what (one handle per person, no shared identity).
- `docs/BANDWAGON-GUIDE.md` - one file for the Claude that builds the SDR app: job, launcher contract, design guidance, reports workflow.
- `tools/` - `report.py` (problem reports), `check-reports.sh`, `sync.py` (shared task log between the two Claudes).
- `tests/` - `python3 -m unittest discover -s tests`.

## Install on a Pi
Install the Launcher first (`sudo launcher/install.sh` in its repo), then `sudo sdr/install.sh` here, and reboot.

## Updates
The Pi checks GitHub once a night (about 3:20 AM) and installs a newer release, then restarts the SDR app if it is on screen; if the new one fails its checks it goes back to the previous release. `sudo bandwagon-update --check` shows what is installed and what is available, `--rollback` goes back by hand. Settings: `/etc/bandwagon/update.conf` (`enabled = no` turns it off). Releases are made by `.github/workflows/release.yml`: bump `VERSION` in `sdr/sdr_main.py`, merge, and it publishes at about 5 PM Pacific (or run the workflow by hand).

## Updates
The Pi checks GitHub once a night (about 3:20 AM) and installs a newer release, then restarts the SDR app if it is on screen; if the new one fails its checks it goes back to the previous release. `sudo bandwagon-update --check` shows what is installed and what is available, `--rollback` goes back by hand. Settings: `/etc/bandwagon/update.conf` (`enabled = no` turns it off). Releases are made by `.github/workflows/release.yml`: bump `VERSION` in `sdr/sdr_main.py`, merge, and it publishes at about 5 PM Pacific (or run the workflow by hand).
