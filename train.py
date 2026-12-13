import numpy as np

rng = np.random.default_rng(42)
vocab = 64


def softmax(logits):
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    return scores / scores.sum(axis=1, keepdims=True)


def sample(logits, count):
    return np.array([rng.multinomial(count, p) for p in softmax(logits)])


def loss(weights, counts):
    return -np.sum(counts * np.log(softmax(weights))) / counts.sum()


source = rng.normal(size=(vocab, vocab))
base = np.log(sample(source, 1024) + 1)
target = source + rng.normal(size=(vocab, 2)) @ rng.normal(size=(2, vocab))
train = sample(target, 128)
test = sample(target, 512)
print(f"Frozen test NLL {loss(base, test):.4f}")
for rank in (1, 2, 4, None):
    if rank:
        left = rng.normal(scale=0.1, size=(vocab, rank))
        right = np.zeros((rank, vocab))
        params = left.size + right.size
    else:
        full = base.copy()
        params = full.size
    for step in range(800):
        weights = base + left @ right if rank else full
        gradient = (softmax(weights) * train.sum(axis=1, keepdims=True) - train) / train.sum()
        if rank:
            grad_left = gradient @ right.T
            grad_right = left.T @ gradient
            left -= 4 * grad_left
            right -= 4 * grad_right
        else:
            full -= 128 * gradient
    fitted = base + left @ right if rank else full
    print(f"{rank or 'full'} params {params} train {loss(fitted, train):.4f} test {loss(fitted, test):.4f}")
