"""Search for replaceable planted subtrees using exact matching counts."""
from functools import lru_cache
from examples.census import trees, encode
from linkage_lab.spectra import _add, _mul


@lru_cache(None)
def pair(t):
    a = f = [1]
    for c in t:
        x, y = pair(c)
        a, f = _add(_mul(a, x), [0]+_mul(f, y)), _mul(f, x)
    return _add(a, [0]+f), a


def search(limit):
    for size in range(1, limit+1):
        seen = {}
        for t in trees(size):
            key = tuple(map(tuple, pair(t)))
            if key in seen:
                return size, encode(seen[key]), encode(t), key
            seen[key] = t


if __name__ == "__main__":
    print(search(16))
