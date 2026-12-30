"""Activity and turn boundaries from synthetic PCM, independent of transport and ASR."""
import struct
import unittest

from serve.engine.endpointing import Endpoint, Started, Turn


def signal(ms, level=8192, dc=0):
    return struct.pack("<hh", dc + level, dc - level) * (8 * ms)


def quiet(ms):
    return bytes(32 * ms)


class Endpointing(unittest.TestCase):
    def test_packet_independent_turns_and_padding(self):
        data = quiet(500) + signal(160) + quiet(80) + signal(100) + quiet(500) + signal(200) + quiet(500)
        expected = [Started(3200), Turn(3200, 15040, data[6400:30080], "silence", 4160),
                    Started(16640), Turn(16640, 26240, data[33280:52480], "silence", 3200)]
        for size in (len(data), 640, 286, 2):
            with self.subTest(size=size):
                ep = Endpoint()
                events = [event for i in range(0, len(data), size) for event in ep.feed(data[i:i + size])]
                self.assertEqual(events, expected)
                self.assertEqual(ep.position, len(data) // 2)
                self.assertFalse(ep.active)
                self.assertIsNone(ep.commit())

    def test_adaptive_noise_dc_and_spike_suppression(self):
        ep = Endpoint(prefix_ms=0)
        noise = signal(600, 360, dc=1200)
        self.assertEqual(list(ep.feed(signal(100, 0, dc=-16000) + noise + signal(40) + noise)), [])
        self.assertIsNone(ep.commit())
        self.assertEqual(list(ep.feed(signal(200, 720))), [])  # Above the minimum, below the learned floor margin.
        self.assertEqual(list(ep.feed(signal(60))), [Started(ep.position - 960)])
        self.assertTrue(ep.active)
        self.assertEqual(ep.commit().speech_samples, 960)

    def test_gradual_onset_is_not_learnt_as_room_noise(self):
        ramp = b"".join(signal(20, level) for level in range(200, 1300, 30))
        start, turn = Endpoint().feed(ramp + signal(120, 1300) + quiet(500))
        self.assertLess(start.start, len(ramp) // 2)
        self.assertGreater(turn.speech_samples, 120 * 16)
        self.assertEqual(turn.reason, "silence")

    def test_fixed_gate_and_release_hysteresis(self):
        ep = Endpoint(threshold=.125, prefix_ms=0, silence_ms=120)
        self.assertEqual(list(ep.feed(signal(100, 4095) + signal(40, 4096))), [])
        self.assertEqual(list(ep.feed(signal(20, 4096))), [Started(1600)])
        self.assertEqual(list(ep.feed(signal(120, 3000) + quiet(100))), [])
        pcm = signal(60, 4096) + signal(120, 3000) + quiet(100)
        self.assertEqual(list(ep.feed(quiet(20))), [Turn(1600, 6080, pcm, "silence", 2880)])

    def test_short_gap_is_not_counted_twice(self):
        ep = Endpoint(silence_ms=80)
        pcm = signal(120) + quiet(80)
        self.assertEqual(list(ep.feed(pcm + signal(120) + quiet(44))), [
            Started(0), Turn(0, 3200, pcm, "silence", 1920), Started(3200)])
        self.assertEqual(ep.commit(), Turn(3200, 5824, signal(120) + quiet(44), "commit", 1920))

    def test_clear_discards_partial_audio_but_keeps_clock(self):
        ep = Endpoint()
        self.assertEqual(list(ep.feed(signal(65))), [Started(0)])
        ep.clear()
        self.assertFalse(ep.active)
        self.assertIsNone(ep.commit())
        data = quiet(20) + signal(87) + b"\x00\x10"
        self.assertEqual(list(ep.feed(data)), [Started(1040)])
        turn = ep.commit()
        self.assertEqual((turn.start, turn.end, turn.pcm, turn.reason), (1040, ep.position, data, "commit"))
        self.assertEqual(turn.end - turn.start, len(data) // 2)
        self.assertIsNone(ep.commit())

    def test_manual_keeps_all_bytes_and_splits_at_limit(self):
        ep = Endpoint(silence_ms=None)
        data = quiet(1000) + signal(23000)
        rest = quiet(29)
        self.assertEqual(list(ep.feed(data + rest)), [
            Started(0), Turn(0, 384000, data, "limit", 368000), Started(384000)])
        self.assertEqual(ep.commit(), Turn(384000, 384464, rest, "commit", 0))
        self.assertIsNone(ep.commit())

    def test_automatic_limit_includes_unaligned_prefix(self):
        ep = Endpoint(prefix_ms=73)
        data = quiet(100) + signal(24700)
        started, first, again = ep.feed(data)
        last = ep.commit()
        self.assertEqual(started, Started(27 * 16))
        self.assertEqual(first.end - first.start, 24 * 16000)
        self.assertEqual(first.reason, "limit")
        self.assertEqual(again.start, first.end)
        self.assertEqual(last.end, len(data) // 2)
        self.assertEqual(first.pcm + last.pcm, data[2 * first.start:])

    def test_near_limit_prefers_a_pause_and_keeps_a_short_continuation(self):
        ep = Endpoint()
        _, first, _, second, _, last = ep.feed(signal(22000) + quiet(240) + signal(24020) + quiet(500))
        self.assertEqual(first.reason, "limit")
        self.assertEqual(first.speech_samples, 22000 * 16)
        self.assertEqual(second.speech_samples, 24000 * 16)
        self.assertEqual(last.start, second.end)
        self.assertEqual(last.speech_samples, 20 * 16)
        self.assertEqual(last.reason, "silence")

    def test_invalid_settings_and_packets(self):
        for options in ({"threshold": float("nan")}, {"threshold": 1.01}, {"threshold": True},
                        {"prefix_ms": -1}, {"prefix_ms": 5001}, {"silence_ms": 0}, {"silence_ms": 2.5}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                Endpoint(**options)
        ep = Endpoint()
        with self.assertRaises(ValueError):
            list(ep.feed(b"\x00"))
        self.assertEqual(ep.position, 0)
        self.assertEqual(list(ep.feed(b"")), [])
