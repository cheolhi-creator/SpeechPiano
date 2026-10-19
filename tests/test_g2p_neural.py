"""The numpy G2P transformer must match the PyTorch model it was exported from."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data" / "g2p" / "g2p_transformer.npz"
CKPT = ROOT / "data" / "g2p" / "g2p_transformer.pt"

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


class G2PChainTest(unittest.TestCase):
    def test_rules_fallback_without_weights(self):
        from speechpiano.g2p import G2P
        g = G2P(neural=False)
        self.assertIsNone(g.neural)
        self.assertTrue(any(s >= 0 for _, s in g("blorptastic")))  # rules still give a vowel

    def test_lexicon_beats_model(self):
        from speechpiano.g2p import G2P
        from speechpiano.lexicon import format_pron
        self.assertEqual(format_pron(G2P()("hello")), "HH AH0 L OW1")


@unittest.skipIf(not WEIGHTS.exists(), "G2P weights not trained")
class NeuralG2PTest(unittest.TestCase):
    def test_output_is_valid(self):
        from speechpiano.g2p_neural import NeuralG2P
        from speechpiano.phonemes import PHONES
        pron = NeuralG2P(WEIGHTS)("quibbleton")
        self.assertTrue(pron)
        self.assertTrue(all(p in PHONES for p, _ in pron))
        self.assertTrue(any(s == 1 for _, s in pron))  # one primary stress

    @unittest.skipIf(torch is None or not CKPT.exists(), "needs PyTorch and the training checkpoint")
    def test_numpy_matches_torch(self):
        sys.path.insert(0, str(ROOT / "tools" / "g2p"))
        from train_g2p import G2PTransformer
        from speechpiano.g2p_neural import NeuralG2P, encode_word
        ck = torch.load(CKPT, map_location="cpu", weights_only=False)
        model = G2PTransformer(**ck["config"])
        model.load_state_dict(ck["model"])
        model.eval()
        words = json.loads((ROOT / "data" / "g2p" / "split.json").read_text())["test"][:40]
        np_model = NeuralG2P(WEIGHTS)
        for w in words:
            src = torch.tensor([encode_word(w)])
            self.assertEqual(np_model.symbols(w), model.greedy(src)[0], w)


if __name__ == "__main__":
    unittest.main()
