"""A character RNN with explicit BPTT, masked batches and global norm clipping."""

import argparse
import string
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np


ALPHABET = string.ascii_lowercase
SLOPES = {"relu": 0.0, "leaky": 0.01}
KEYS = ("Wx", "Wh", "b", "Wo", "c")


def normalize(text):
    text = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in text if ch in ALPHABET)


def split_data(folder=None, seed=42):
    """Remove ambiguous spellings before making a stratified 75/25 split."""
    if folder is None:
        rows = Path(__file__).with_name("examples.txt").read_text(encoding="utf-8")
        groups = {label: names for label, *names in map(str.split, rows.splitlines())}
    else:
        groups = {p.stem: p.read_text(encoding="utf-8-sig").splitlines()
                  for p in Path(folder).glob("*.txt")}
    if len(groups) != 18:
        raise ValueError("Expected exactly 18 language groups.")
    groups = {k: set(map(normalize, v)) - {""} for k, v in groups.items()}
    counts = Counter(name for group in groups.values() for name in group)
    labels = sorted(groups)
    rng = np.random.default_rng(seed)
    train, test = [], []
    for y, label in enumerate(labels):
        names = sorted(n for n in groups[label] if counts[n] == 1)
        if len(names) < 4:
            raise ValueError(f"{label} has fewer than four unambiguous examples.")
        rng.shuffle(names)
        k = len(names) // 4
        test.extend((name, y) for name in names[:k])
        train.extend((name, y) for name in names[k:])
    return labels, train, test


def encode(names):
    """Time-major one-hot vectors. All-zero rows mark right padding."""
    words = [normalize(name) for name in names]
    if not words or not all(words):
        raise ValueError("Each input must contain a Latin letter after normalization.")
    x = np.zeros((max(map(len, words)), len(words), len(ALPHABET)))
    for i, word in enumerate(words):
        ids = [ord(ch) - ord("a") for ch in word]
        x[np.arange(len(word)), i, ids] = 1.0
    return x


def init(seed=42, hidden=48, gain=0.9):
    rng = np.random.default_rng(seed)
    return dict(Wx=rng.normal(size=(26, hidden)) / np.sqrt(26),
                Wh=rng.normal(size=(hidden, hidden)) * (gain / np.sqrt(hidden)),
                b=np.zeros(hidden), Wo=rng.normal(size=(hidden, 18)) / np.sqrt(hidden),
                c=np.zeros(18))


def forward(p, x, slope):
    """Run the RNN, retaining the previous state at padded positions."""
    h = np.zeros((x.shape[1], p["Wh"].shape[0]))
    cache = []
    for xt in x:
        mask = xt.any(axis=1, keepdims=True)
        z = xt @ p["Wx"] + h @ p["Wh"] + p["b"]
        cache.append((xt, h, z, mask))
        h = np.where(mask, np.where(z > 0, z, slope * z), h)
    scores = h @ p["Wo"] + p["c"]
    scores -= scores.max(axis=1, keepdims=True)
    log_probs = scores - np.log(np.exp(scores).sum(axis=1, keepdims=True))
    return log_probs, h, cache


def loss_grad(p, x, y, slope):
    """Mean cross entropy and full backpropagation through time."""
    log_probs, h, cache = forward(p, x, slope)
    rows = np.arange(len(y))
    loss = -log_probs[rows, y].mean()
    d = np.exp(log_probs)
    d[rows, y] -= 1
    d /= len(y)
    grad = {key: np.zeros_like(value) for key, value in p.items()}
    grad["Wo"] = h.T @ d
    grad["c"] = d.sum(axis=0)
    dh = d @ p["Wo"].T
    for xt, prev, z, mask in reversed(cache):
        dz = dh * mask * np.where(z > 0, 1.0, slope)
        grad["Wx"] += xt.T @ dz
        grad["Wh"] += prev.T @ dz
        grad["b"] += dz.sum(axis=0)
        dh = dz @ p["Wh"].T + np.where(mask, 0, dh)
    return loss, grad


def norm(grad):
    # Scale before squaring so finite values above 1e154 remain measurable.
    scale = max(np.abs(g).max() for g in grad.values())
    if scale == 0:
        return 0.0
    if not np.isfinite(scale):
        raise FloatingPointError("Non-finite gradient component.")
    return scale * np.sqrt(sum(np.sum((g / scale) ** 2) for g in grad.values()))


def clip_grad(grad, limit):
    """Scale all parameter gradients in place by the same factor."""
    if limit is not None and not (0 < limit < np.inf):
        raise ValueError("Clipping threshold must be positive and finite.")
    before = norm(grad)
    if not np.isfinite(before):
        raise FloatingPointError("Non-finite gradient norm.")
    if limit is not None and before > limit:
        for g in grad.values():
            g *= limit / before
    return before


def batches(data, order, size=32):
    for start in range(0, len(order), size):
        names, y = zip(*(data[i] for i in order[start:start + size]))
        yield encode(names), np.array(y)


def metrics(p, data, slope):
    loss = correct = 0
    for x, y in batches(data, range(len(data))):
        log_probs, _, _ = forward(p, x, slope)
        loss -= log_probs[np.arange(len(y)), y].sum()
        correct += np.sum(log_probs.argmax(axis=1) == y)
    return loss / len(data), correct / len(data)


def train(args):
    labels, train_set, test_set = split_data(args.data, args.seed)
    slope = SLOPES[args.activation]
    p = init(args.seed)
    rng = np.random.default_rng(args.seed + 1)
    print(f"train={len(train_set)} test={len(test_set)} classes={len(labels)}")
    print("epoch  train_CE  train_acc")
    for epoch in range(args.epochs + 1):
        if epoch:
            for x, y in batches(train_set, rng.permutation(len(train_set))):
                _, grad = loss_grad(p, x, y, slope)
                clip_grad(grad, 1.0)
                for key in p:
                    p[key] -= 0.1 * grad[key]
        if epoch % 10 == 0 or epoch == args.epochs:
            loss, acc = metrics(p, train_set, slope)
            print(f"{epoch:5d}  {loss:8.4f}  {acc:9.2%}")
    loss, acc = metrics(p, test_set, slope)
    print(f"test_CE={loss:.4f} test_acc={acc:.2%}")
    if args.save:
        np.savez(args.save, **p, labels=labels, slope=slope)


def predict(model, names):
    with np.load(model, allow_pickle=False) as saved:
        p = {key: saved[key] for key in KEYS}
        log_probs, _, _ = forward(p, encode(names), float(saved["slope"]))
        labels = saved["labels"]
    for name, scores in zip(names, log_probs):
        top = np.argsort(-scores)[:3]
        print(name, " ".join(f"{labels[i]}={np.exp(scores[i]):.2%}" for i in top))


def probe():
    """One backward pass per condition, with no training or parameter updates."""
    labels, _, _ = split_data()
    target = [labels.index("Portuguese")]
    for gain in (0.9, 1.55):
        p = init(gain=gain)
        for length in (8, 16, 32, 64, 128, 256, 512, 1024):
            x = encode([("silva" * (1 + length // 5))[:length]])
            for name, slope in SLOPES.items():
                _, grad = loss_grad(p, x, target, slope)
                raw = clip_grad(grad, 1.0)
                yield gain, length, name, raw, norm(grad)


def trajectory(lr, slope, limit):
    """Repeat SGD on the same four length-128 inputs, resetting weights per run."""
    _, train_set, _ = split_data()
    names = ["silva", "chen", "smith", "ito"]
    x = encode([(word * 128)[:128] for word in names])
    y = [dict(train_set)[word] for word in names]
    p = init()
    for step in range(21):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                loss, grad = loss_grad(p, x, y, slope)
                raw = clip_grad(grad, limit)
                used = norm(grad)
                if step < 20:
                    for key in p:
                        p[key] -= lr * grad[key]
        except FloatingPointError:
            yield step, None, None, None, None
            return
        yield step, loss, raw, used, (lr * used if step < 20 else None)


def compare_sgd():
    for lr in (0.1, 0.01):
        for activation, slope in SLOPES.items():
            for limit in (None, 1.0):
                print(f"lr={lr} activation={activation} clip={limit}")
                print("step       CE       raw_norm     used_norm   update_norm")
                for step, loss, raw, used, update in trajectory(lr, slope, limit):
                    if loss is None:
                        print(f"{step:4d}    numerical overflow, stopped")
                    else:
                        delta = "-" if update is None else f"{update:.4e}"
                        print(f"{step:4d}  {loss:10.4e}  {raw:10.4e}  {used:10.4e}  {delta}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--data", type=Path, help="Directory with 18 labeled .txt files")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--epochs", type=int, default=80)
    training.add_argument("--activation", choices=SLOPES, default="leaky")
    training.add_argument("--save", type=Path, help="Optional output .npz file")
    prediction = commands.add_parser("predict")
    prediction.add_argument("model", type=Path)
    prediction.add_argument("names", nargs="+")
    commands.add_parser("probe")
    commands.add_parser("dynamics")
    args = cli.parse_args()
    if args.command == "train":
        if args.epochs < 1 or args.seed < 0:
            cli.error("--epochs must be positive and --seed nonnegative")
        train(args)
    elif args.command == "predict":
        predict(args.model, args.names)
    elif args.command == "dynamics":
        compare_sgd()
    else:
        print("gain  length  activation   raw_norm   clipped_norm")
        for gain, length, name, raw, clipped in probe():
            print(f"{gain:4.2f}  {length:6d}  {name:10s}  {raw:9.3e}  {clipped:12.3e}")


if __name__ == "__main__":
    main()
