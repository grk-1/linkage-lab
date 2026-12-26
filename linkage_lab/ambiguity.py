"""Construct an isospectral mate preserving the entire marked response.

A non-result means only that this pair of limbs gives no witness.
"""
from .spectra import _children


LIMBS = ((0,1,2,3,3,1,6,7,8,6,10,11,12,13,12,15),
         (0,1,2,3,2,5,1,7,8,9,10,8,12,13,14,14))


def mate(parents, sensors=()):
    """Use 1-based masses. Each input tree must be planted."""
    children, order = _children(parents)
    if len(children[0]) != 1:
        raise ValueError("Expected exactly one mass adjacent to pivot 0")
    sensors = set(sensors) | {children[0][0]}
    if any(type(i) is not int or not 1 <= i <= len(parents) for i in sensors):
        raise ValueError("Mark masses 1 through n")
    classes = {}

    def identify(row):
        key = tuple(sorted(row))
        return classes.setdefault(key, len(classes))

    def limb_id(limb):
        ch, visit = _children(limb)
        ids = {}
        for i in reversed(visit[1:]):
            ids[i] = identify(ids[k] for k in ch[i])
        return ids[1]

    patterns = [limb_id(p) for p in LIMBS]
    ids = {}
    marked = set(sensors)
    for i in reversed(order[1:]):
        if any(k in marked for k in children[i]):
            marked.add(i)
        ids[i] = identify(ids[k] for k in children[i])
        if ids[i] in patterns and i not in marked:
            slot = [i]
            for j in slot:
                slot.extend(children[j])
            p = [parents[i-1]] + slot
            which = patterns.index(ids[i])
            result = list(parents)
            for j, q in zip(slot, LIMBS[1-which]):
                result[j-1] = p[q]
            return dict(parents=result, replaced=slot, sensors=sorted(sensors),
                        removed=which, inserted=1-which)
    return None
