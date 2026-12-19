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
