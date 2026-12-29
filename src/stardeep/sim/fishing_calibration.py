"""F05 conditional physics diagnostics. Never pass future fish positions to a policy."""
import numpy as np


def contact(next_fish, bar, height):
    """Empirical approximation fitted on F04, evaluated at the pre-move bar."""
    bottom = bar + height
    return (next_fish + 16 > bar) & ((next_fish + 44 < bottom) | (bottom >= 564))


def errors(trace, level):
    # Trace columns: tick, fish, bar, bar velocity, in bar, progress, hold, next progress.
    t = np.asarray(trace, dtype=float)
    if not (np.all(np.diff(t[:, 0]) == 1) and np.array_equal(t[1:, 5], t[:-1, 7])):
        raise ValueError("Discontinuous live trace")
    h = 96 + 8 * level
    a, b = t[20:-1], t[21:]
    if not len(a):
        raise ValueError("Missing post-fade samples")
    bar, speed, hold = a[:, 2], a[:, 3], a[:, 6].astype(bool)
    direction = a[:, 7] > a[:, 5]
    if not np.array_equal(direction, b[:, 4]):
        raise ValueError("Unexpected relation between progress and observed contact")
    speed = np.where(hold & ((bar == 0) | (bar == 568-h)), 0., speed)
    pull = np.where(hold, -.25, .25)

    def advance(inside):
        return (bar + (speed + pull * np.where(inside, .6, 1.))).clip(0, 568-h)

    def center(fish, pos):
        return (fish+18 >= pos) & (fish+18 <= pos+h)

    legacy = advance(center(a[:, 1], bar))
    ordered = center(b[:, 1], bar)
    fitted = contact(b[:, 1], bar, h)
    return {
        key: (direction != inside, abs(pred - b[:, 2]))
        for key, inside, pred in (
            ("legacy", center(b[:, 1], legacy), legacy),
            ("order", ordered, advance(ordered)),
            ("boundary", fitted, advance(fitted)),
        )
    }
