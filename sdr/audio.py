"""Audio output for the SDR app. PCM (16-bit mono, 48 kHz) goes to `aplay` over a pipe, from its own thread, so a slow
sound card can never stall the radio. aplay lives in the app's process group, so the launcher stops it with the app.
SDR_AUDIO_FILE=path.wav writes a WAV file instead (used for tests and recordings)."""
import os
import queue
import subprocess
import threading
import time
import wave

RATE = 48000
# The sound card's own buffer: a little more than the 0.12 s it had, so a moment's delay in the app (drawing the
# screen) never lets it run dry. 0.2 s measured gap-free over 90 s on a Pi 400 with the whole app; 0.3 s for margin.
BUFFER_US = "300000"


def log(*a):
    print("[audio %s]" % time.strftime("%H:%M:%S"), *a, flush=True)


def candidate_devices():
    """Sound cards in the order to try them: USB / other cards first, HDMI after."""
    cards = []
    try:
        with open("/proc/asound/cards") as f:
            for line in f:
                parts = line.split()
                if len(parts) > 1 and parts[0].isdigit() and parts[1].startswith("["):
                    cards.append(parts[1].strip("[]").strip())
    except OSError:
        pass
    return ["plughw:CARD=%s,DEV=0" % c for c in order_cards(cards)] + ["default"]


def order_cards(cards):
    """USB and other cards first, the Pi's HDMI outputs after them (keeps the cards' own order otherwise)."""
    return sorted(cards, key=lambda c: c.lower().startswith("vc4hdmi"))


class FileSink:
    def __init__(self, path):
        self.w = wave.open(path, "wb")
        self.w.setnchannels(1)
        self.w.setsampwidth(2)
        self.w.setframerate(RATE)
        self.name = path

    def write(self, pcm):
        self.w.writeframes(pcm)

    def close(self):
        self.w.close()


class AplaySink:
    def __init__(self, device):
        self.name = device
        self.p = subprocess.Popen(["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(RATE), "-c", "1",
                                   "-B", BUFFER_US, "-D", device],
                                  stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        time.sleep(0.35)                                            # a device that cannot open exits at once
        if self.p.poll() is not None:
            err = (self.p.stderr.read() or b"").decode("utf-8", "replace").strip()
            for f in (self.p.stdin, self.p.stderr):                 # reap it: no zombie left behind per retry
                try:
                    f.close()
                except OSError:
                    pass
            self.p.wait()
            raise OSError(err or "aplay exited with %s" % self.p.returncode)

    def write(self, pcm):
        self.p.stdin.write(pcm)
        self.p.stdin.flush()

    def close(self):
        try:
            self.p.stdin.close()
        except OSError:
            pass
        try:
            self.p.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            self.p.terminate()
            try:
                self.p.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.p.kill()
        try:
            self.p.stderr.close()
        except OSError:
            pass


class AudioOut:
    """write(pcm_bytes) never blocks: bytes go through a short queue; when the card is slow the oldest are dropped."""

    def __init__(self, device=None, max_blocks=16, sink_factory=None):
        self.device = device or os.environ.get("SDR_AUDIO_DEVICE") or None
        self._factory = sink_factory
        self.q = queue.Queue(maxsize=max_blocks)
        self.status = "starting"
        self.dropped = 0
        self.sink_name = ""
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._t.start()

    def write(self, pcm):
        try:
            self.q.put_nowait(pcm)
        except queue.Full:
            try:
                self.q.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            try:
                self.q.put_nowait(pcm)
            except queue.Full:
                pass

    def _open(self):
        if self._factory:
            return self._factory()
        f = os.environ.get("SDR_AUDIO_FILE")
        if f:
            return FileSink(f)
        errors = []
        for dev in ([self.device] if self.device else candidate_devices()):
            try:
                s = AplaySink(dev)
                log("playing on", dev)
                return s
            except OSError as e:
                errors.append("%s: %s" % (dev, e))
        raise OSError("; ".join(errors)[:200] or "no sound card")

    def _run(self):
        sink = None
        while not self._stop.is_set():
            if sink is None:
                try:
                    sink = self._open()
                    self.sink_name = sink.name
                    self.status = "ok"
                except Exception as e:                      # noqa: BLE001 - report, retry later
                    self.status = "no audio device"
                    log("cannot open audio:", e)
                    while not self._stop.is_set() and self.q.qsize():
                        self.q.get_nowait()                 # nothing is playing, do not let old audio pile up
                    self._stop.wait(3.0)
                    continue
            try:
                pcm = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                sink.write(pcm)
            except Exception as e:                          # noqa: BLE001 - card unplugged, aplay died
                log("write failed:", e)
                self.status = "audio error"
                try:
                    sink.close()
                except Exception:                           # noqa: BLE001
                    pass
                sink = None
        if sink is not None:
            try:
                sink.close()
            except Exception:                               # noqa: BLE001
                pass

    def stop(self):
        self._stop.set()
        self._t.join(timeout=3)
