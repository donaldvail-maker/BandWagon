"""The dongle is read as a stream (read_async): blocks come back whole and in order, a reset drops what was read
before it, an unplugged dongle raises, close stops the stream. A fake librtlsdr stands in for the real one."""
import ctypes
import os
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sdr"))
import rtlsdr  # noqa: E402


class FakeLib:
    def __init__(self, unplug_after=None):
        self.cancel = False
        self.sessions = 0
        self.counter = 0
        self.unplug_after = unplug_after
        self.closed = False
        self.lock = threading.Lock()

    def rtlsdr_read_async(self, h, cb, ctx, n, buf_len):
        self.sessions += 1
        self.cancel = False
        sent = 0
        while not self.cancel:
            if self.unplug_after is not None and sent >= self.unplug_after:
                return -4
            with self.lock:                                  # made and handed over in one step
                v = self.counter % 256
                self.counter += 1
                raw = ctypes.create_string_buffer(bytes([v]) * buf_len, buf_len)
                cb(ctypes.cast(raw, ctypes.POINTER(ctypes.c_ubyte)), buf_len, None)
            sent += 1
            time.sleep(0.002)
        return 0

    def rtlsdr_cancel_async(self, h):
        self.cancel = True
        return 0

    def rtlsdr_reset_buffer(self, h):
        return 0

    def rtlsdr_set_sample_rate(self, h, hz):
        return 0

    def rtlsdr_close(self, h):
        self.closed = True
        return 0


def device(fake):
    d = rtlsdr.Device.__new__(rtlsdr.Device)
    d._lib, d.h = fake, ctypes.c_void_p(1)
    return d


class StreamTests(unittest.TestCase):
    def test_blocks_whole_and_in_order(self):
        fake = FakeLib()
        d = device(fake)
        got = d.read(16384)                                  # the first read sets the transfer size (16384 bytes)
        got += d.read(16384 * 2)
        self.assertEqual(len(got), 16384 * 3)
        self.assertEqual([got[i * 16384] for i in range(3)], [0, 1, 2])
        self.assertTrue(all(got[i * 16384:(i + 1) * 16384] == bytes([i]) * 16384 for i in range(3)))
        nxt = d.read(16384)
        self.assertEqual(nxt[0], 3)                          # nothing lost between reads
        d.close()

    def test_part_blocks_are_kept_for_the_next_read(self):
        fake = FakeLib()
        d = device(fake)
        a = d.read(10000)
        b = d.read(16384 - 10000)
        self.assertEqual(a + b, bytes([0]) * 16384)
        d.close()

    def test_retune_reset_keeps_streaming_and_drops_old_data(self):
        fake = FakeLib()
        d = device(fake)
        d.set_sample_rate(1_920_000)
        d.read(16384)
        time.sleep(0.05)                                     # more blocks arrive, unread
        with fake.lock:
            d.reset_buffer()
            before = fake.counter                            # blocks sent so far: all from before the retune
        got = d.read(16384)
        self.assertEqual(fake.sessions, 1)                   # same rate: the stream kept running, no gap
        self.assertEqual(got[0], (before + 1) % 256)         # the queued blocks and the next one were dropped
        d.close()

    def test_new_rate_restarts_the_stream(self):
        fake = FakeLib()
        d = device(fake)
        d.set_sample_rate(1_920_000)
        d.read(16384)
        d.set_sample_rate(240_000)
        d.reset_buffer()
        d.read(16384)
        self.assertEqual(fake.sessions, 2)
        d.close()

    def test_unplugged_raises(self):
        d = device(FakeLib(unplug_after=2))
        d.read(16384)
        with self.assertRaises(rtlsdr.RtlError):
            for _ in range(5):
                d.read(16384)
        d.close()

    def test_close_stops_the_stream(self):
        fake = FakeLib()
        d = device(fake)
        d.read(16384)
        t = d._stream["t"]
        d.close()
        self.assertFalse(t.is_alive())
        self.assertTrue(fake.closed)


if __name__ == "__main__":
    unittest.main()
