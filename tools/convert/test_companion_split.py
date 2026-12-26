"""Split validation for a separate architecture-owned table companion."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_sections import check_split, ConvertError


def fixture():
    def shard(i, count, names, total, arch=None):
        md = {'split.no': i, 'split.count': count, 'split.tensors.count': total}
        if arch:
            md['general.architecture'] = arch
        return NS(path=Path(f'shard-{i}.gguf'), metadata=md, tensors=[NS(name=n) for n in names])
    return [shard(0, 2, ['token_embd.weight'], 2, 'deepseek41'),
            shard(1, 2, ['blk.0.attn_norm.weight'], 2),
            shard(2, 3, ['per_layer_token_embd.weight'], 3)]


class CompanionSplitTest(unittest.TestCase):
    def test_valid_companion(self):
        check_split(fixture())

    def test_rejects_unrelated_tensor(self):
        f = fixture()
        f[-1].tensors[0].name = 'unrelated.weight'
        with self.assertRaises(ConvertError):
            check_split(f)

    def test_rejects_foreign_architecture(self):
        f = fixture()
        f[-1].metadata['general.architecture'] = 'qwen4exp'
        with self.assertRaises(ConvertError):
            check_split(f)

    def test_rejects_invalid_counts_and_order(self):
        for index, key, value in [(0, 'split.tensors.count', 99), (1, 'split.tensors.count', 99),
                                   (2, 'split.tensors.count', 99), (1, 'split.no', 0),
                                   (2, 'split.no', 1), (2, 'split.count', 4)]:
            with self.subTest(index=index, key=key):
                f = fixture()
                f[index].metadata[key] = value
                with self.assertRaises(ConvertError):
                    check_split(f)

    def test_rejects_extra_companion_tensors(self):
        f = fixture()
        f[-1].tensors.append(NS(name='extra.weight'))
        with self.assertRaises(ConvertError):
            check_split(f)

    def test_ordinary_split_unchanged(self):
        f = fixture()[:2]
        check_split(f)
        f[1].metadata['split.tensors.count'] = 3
        with self.assertRaises(ConvertError):
            check_split(f)


if __name__ == '__main__':
    unittest.main()