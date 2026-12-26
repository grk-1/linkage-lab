"""All planted trees up to n rods via multisets of rooted child subtrees."""
from functools import lru_cache
from collections import defaultdict
from linkage_lab import tree_spectrum
import sys


@lru_cache(None)
def trees(n):
    def multisets(size, lower):
        if size == 0:
            yield ()
        for k in range(max(1, lower[0]), size+1):
            for j, child in enumerate(trees(k)):
                if (k, j) >= lower:
                    for tail in multisets(size-k, (k, j)):
                        yield (child,)+tail
    return list(multisets(n-1, (1, 0)))


def encode(root):
    parents = []
    def visit(tree, p):
        parents.append(p)
        v = len(parents)
        for child in tree:
            visit(child, v)
    visit(root, 0)
    return parents


def census(n):
    total = 0
    first = True
    for size in range(1, n+1):
        freq = defaultdict(list)
        bounded = 0
        for t in trees(size):
            p = encode(t)
            r = tree_spectrum(p)
            freq[tuple(r["matching_counts"])].append(p)
            bounded += int(r["period"] is not None)
        print(size, "rods:", len(trees(size)), "trees,", len(freq), "polynomials,", bounded, "bounded")
        total += len(trees(size))
        for poly, examples in freq.items():
            if first and len(examples) > 1:
                print("First collision", *examples[:2], "matching counts", poly)
                first = False
    print("Total trees", total)


if __name__ == "__main__":
    census(int(sys.argv[1]) if len(sys.argv)>1 else 10)
