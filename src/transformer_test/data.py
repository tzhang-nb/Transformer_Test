from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset


CORPUS = (
    "transformers are attention based models. "
    "this tiny project trains a minimal language model with pytorch. "
    "we repeat this sentence to create enough tokens for a quick demo. "
) * 200


@dataclass
class Vocab:
    stoi: dict[str, int]
    itos: list[str]


class CharDataset(Dataset):
    def __init__(self, token_ids: list[int], seq_len: int) -> None:
        self.token_ids = token_ids
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(0, len(self.token_ids) - self.seq_len)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor(self.token_ids[idx : idx + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.token_ids[idx + 1 : idx + self.seq_len + 1], dtype=torch.long)
        return x, y


def build_vocab(text: str) -> Vocab:
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    return Vocab(stoi=stoi, itos=chars)


def encode(text: str, vocab: Vocab) -> list[int]:
    return [vocab.stoi[ch] for ch in text]


def decode(token_ids: list[int], vocab: Vocab) -> str:
    return "".join(vocab.itos[i] for i in token_ids)


def build_dataloader(seq_len: int, batch_size: int) -> tuple[DataLoader, Vocab]:
    vocab = build_vocab(CORPUS)
    token_ids = encode(CORPUS, vocab)
    ds = CharDataset(token_ids=token_ids, seq_len=seq_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    return loader, vocab
