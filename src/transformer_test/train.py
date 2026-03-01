import argparse

import torch
from torch import nn

from transformer_test.data import build_dataloader, decode
from transformer_test.model import TinyTransformerLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tiny Transformer language model demo")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def sample_text(model: TinyTransformerLM, prompt: torch.Tensor, max_new: int) -> torch.Tensor:
    model.eval()
    out = prompt.clone()
    with torch.no_grad():
        for _ in range(max_new):
            logits = model(out[:, -prompt.size(1) :])
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            out = torch.cat([out, next_token], dim=1)
    return out


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    loader, vocab = build_dataloader(seq_len=args.seq_len, batch_size=args.batch_size)
    model = TinyTransformerLM(vocab_size=len(vocab.itos), max_len=args.seq_len).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_batches = 0

        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_batches += 1

        avg_loss = total_loss / max(1, total_batches)
        print(f"Epoch {epoch:02d}/{args.epochs} | Loss: {avg_loss:.4f}")

    prompt = torch.randint(0, len(vocab.itos), (1, args.seq_len), device=device)
    generated = sample_text(model, prompt, max_new=40).squeeze(0).tolist()
    print("\nGenerated text sample:")
    print(decode(generated, vocab))


if __name__ == "__main__":
    main()
