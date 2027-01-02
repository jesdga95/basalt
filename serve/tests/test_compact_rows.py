"""Packed Qwen4 BPE rows, direct pair index and duplicate rank semantics."""
import importlib.util
import random
import unittest

from serve.tests.test_compact_bpe import ref


@unittest.skipUnless(importlib.util.find_spec("_basalt_compact_bpe"), "build the optional compact BPE module")
class CompactRows(unittest.TestCase):
    @staticmethod
    def table(ids, lines):
        from _basalt_compact_bpe import Table
        alphabet = "".join(ref.BYTE_TO_UNICODE[i] for i in range(256))
        return Table(ids, "\n".join(lines).encode(), alphabet, 3)

    def test_explicit_ranks_after_duplicate(self):
        tokens = ["a", "b", "aa", "ab", "ba", "bb", "aaa", "aab", "aba", "abb", "baa", "bab", "bba", "bbb"]
        rng = random.Random(147)
        for _ in range(12):
            rules = [s[:i] + " " + s[i:] for s in tokens for i in range(1, len(s))]
            rules.extend(rng.choices(rules, k=15))
            rng.shuffle(rules)
            expected = ref.Tokenizer(tokens, rules)
            table = self.table(expected.ids, rules)
            self.assertEqual(len(table), len(expected.ranks))
            for i, ((a, b), rank) in enumerate(expected.ranks.items()):
                l, r = expected.ids[a], expected.ids[b]
                self.assertEqual(table.item(i), (l, r, rank))
                self.assertEqual(table.rank(l, r), rank)
            for n in (63, 64, 65, 4097):
                word = "".join(rng.choices("ab", k=n))
                self.assertEqual(table.encode(word, 64), [expected.ids[t] for t in expected._bpe(word)])

    def test_direct_and_hashed_pairs(self):
        # The first 256 IDs use the pair index, the others share the hash table.
        letters = [chr(0x400 + i) for i in range(257)]
        ids = {c: i for i, c in enumerate(letters)}
        lines = []
        for l in letters:
            for r in letters:
                ids[l + r] = len(ids)
                lines.append(l + " " + r)
        for duplicate in (False, True):
            table = self.table(ids, lines + ([lines[0], lines[-1]] if duplicate else []))
            self.assertEqual(len(table), len(lines))
            if not duplicate:
                self.assertLess(table.nbytes, 20 * len(lines))
            for i in range(len(lines)):
                left, right = divmod(i, len(letters))
                rank = len(lines) if duplicate and not i else i
                if duplicate and i == len(lines) - 1:
                    rank = len(lines) + 1
                self.assertEqual(table.item(i), (left, right, rank))
                self.assertEqual(table.rank(left, right), rank)
            self.assertIsNone(table.rank(1 << 22, 0))
            self.assertIsNone(table.rank(0, 1 << 22))
            self.assertIsNone(table.rank(0, 257))
            with self.assertRaises(IndexError):
                table.item(len(table))
