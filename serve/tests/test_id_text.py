"""The text of a prompt's ids, written from the last prompts' text where they start alike."""
import random
import unittest

from serve.engine.id_text import IdText


class IdTextWriter(unittest.TestCase):
    def test_same_text_as_writing_every_id(self):
        r = random.Random(3)
        write, n = IdText(), IdText.BLOCK
        chat: list[int] = []
        for turn in range(60):
            if turn % 7 == 6:
                chat = chat[:r.randrange(len(chat))]                # an earlier turn, sent again and gone on from
            chat = chat + [r.randrange(200000) for _ in range(r.choice((1, 40, n - 1, n, 2 * n + 5)))]
            sent = list(chat)
            self.assertEqual(write(sent), ",".join(map(str, chat)))
            sent[0] = -1                                            # the caller's list is its own again
        self.assertEqual(write([]), "")
        before = write._kept[0][1]
        write(chat + [1] * n)
        self.assertIs(write._kept[0][1][0], before[0])              # taken over, not written again
        self.assertLessEqual(len(write._kept), IdText.KEPT)


if __name__ == "__main__":
    unittest.main()
