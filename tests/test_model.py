import torch

from transformer_test.model import TinyTransformerLM


def test_output_shape() -> None:
    model = TinyTransformerLM(vocab_size=30, max_len=32)
    x = torch.randint(0, 30, (4, 32))
    y = model(x)
    assert y.shape == (4, 32, 30)
