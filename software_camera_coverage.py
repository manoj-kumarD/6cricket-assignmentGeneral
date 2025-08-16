#!/usr/bin/env python3
"""
Software Camera Coverage Checker
--------------------------------

Problem:
Given a desired 2D coverage rectangle defined by:
  - subject distance range [D_min, D_max]
  - light level range    [L_min, L_max]
and a set of hardware cameras, each covering an axis-aligned rectangle
  [d_min, d_max] × [l_min, l_max],
determine whether the union of the hardware cameras' rectangles fully covers
the desired rectangle.

Approach (sweep line over distance axis):
1) Clip all hardware rectangles to the desired rectangle (anything outside is irrelevant).
2) Collect all unique distance breakpoints from the desired range and the (clipped) cameras.
3) For each consecutive distance segment [x_i, x_{i+1}],
   find cameras whose distance interval covers this entire segment and union their
   light intervals, then check if it covers the entire desired light range.
4) If every distance segment is fully covered in light, return True; else False.

Time complexity: O(N log N) due to sorting + interval merging.
This solution works with integers or floats and treats ranges as closed intervals.
"""

from dataclasses import dataclass
from typing import Iterable, List, Tuple


Number = float  # You can switch to Decimal for higher precision if needed.


@dataclass(frozen=True)
class Range:
    lo: Number
    hi: Number

    def normalized(self) -> "Range":
        return Range(min(self.lo, self.hi), max(self.lo, self.hi))

    def is_empty(self) -> bool:
        r = self.normalized()
        return r.lo > r.hi  # should never happen after normalize, included for clarity

    def contains_segment(self, seg: "Range") -> bool:
        """Whether this range fully contains the closed segment seg."""
        a, b = self.normalized(), seg.normalized()
        return a.lo <= b.lo and a.hi >= b.hi

    def intersect(self, other: "Range") -> "Range | None":
        a, b = self.normalized(), other.normalized()
        lo = max(a.lo, b.lo)
        hi = min(a.hi, b.hi)
        if lo <= hi:
            return Range(lo, hi)
        return None


@dataclass(frozen=True)
class Rect:
    """Axis-aligned rectangle: distance × light as closed intervals."""
    dist: Range
    light: Range

    def clip_to(self, target: "Rect") -> "Rect | None":
        d = self.dist.intersect(target.dist)
        l = self.light.intersect(target.light)
        if d is None or l is None:
            return None
        return Rect(d, l)


def _merge_intervals(intervals: Iterable[Range]) -> List[Range]:
    """Merge closed intervals; returns sorted, non-overlapping coverage."""
    sorted_ints = sorted((r.normalized() for r in intervals), key=lambda r: (r.lo, r.hi))
    out: List[Range] = []
    for r in sorted_ints:
        if not out:
            out.append(r)
        else:
            last = out[-1]
            # Closed intervals: if r.lo <= last.hi, they touch/overlap
            if r.lo <= last.hi:
                out[-1] = Range(last.lo, max(last.hi, r.hi))
            else:
                out.append(r)
    return out


def _covers_full(target: Range, merged: List[Range]) -> bool:
    """Whether merged intervals fully cover target range."""
    t = target.normalized()
    if not merged:
        return False
    # Because merged is sorted and disjoint, check the first covers t.lo and last covers t.hi,
    # and ensure there is no gap spanning t.
    # Simpler: accumulate coverage intersected with t and see if contiguous.
    cov = []
    for r in merged:
        inter = r.intersect(t)
        if inter:
            cov.append(inter)
    if not cov:
        return False
    cov = _merge_intervals(cov)
    return len(cov) == 1 and cov[0].lo <= t.lo and cov[0].hi >= t.hi


def cameras_suffice(
    desired_distance: Tuple[Number, Number],
    desired_light: Tuple[Number, Number],
    hardware_cameras: Iterable[Tuple[Number, Number, Number, Number]],
) -> bool:
    """
    Returns True if the union of hardware camera rectangles covers the desired rectangle.

    Parameters
    ----------
    desired_distance : (lo, hi)
    desired_light    : (lo, hi)
    hardware_cameras : iterable of (d_lo, d_hi, l_lo, l_hi)

    Notes
    -----
    - Treats ranges as closed intervals.
    - Works with ints or floats.
    - Ignores cameras that do not intersect the desired rectangle at all.
    """
    target = Rect(Range(*desired_distance).normalized(), Range(*desired_light).normalized())
    # Clip cameras to target and collect
    clipped: List[Rect] = []
    for d_lo, d_hi, l_lo, l_hi in hardware_cameras:
        rect = Rect(Range(d_lo, d_hi), Range(l_lo, l_hi)).clip_to(target)
        if rect is not None:
            clipped.append(rect)

    if not clipped:
        return False

    # Build distance breakpoints
    xs = {target.dist.lo, target.dist.hi}
    for r in clipped:
        xs.add(r.dist.lo)
        xs.add(r.dist.hi)
    xpoints = sorted(xs)

    # For every consecutive distance segment, ensure light coverage is full
    for i in range(len(xpoints) - 1):
        seg = Range(xpoints[i], xpoints[i + 1])
        # Skip zero-length segments (shouldn't happen often, but safe)
        if seg.lo == seg.hi:
            continue
        # Collect light intervals from rectangles that cover this entire segment in distance
        light_ints = []
        for r in clipped:
            if r.dist.contains_segment(seg):
                light_ints.append(r.light)
        merged = _merge_intervals(light_ints)
        if not _covers_full(target.light, merged):
            return False

    return True


# ------------------------------
# Example usage & simple tests
# ------------------------------
def _examples() -> None:
    # Example 1: Exact cover by two rectangles
    desired_distance = (1, 10)
    desired_light = (100, 400)
    cams = [
        (1, 10, 100, 250),  # covers lower light range across full distance
        (1, 10, 250, 400),  # covers upper light range across full distance
    ]
    print("Example 1 (expect True):", cameras_suffice(desired_distance, desired_light, cams))

    # Example 2: Gap in light coverage in a sub-distance region -> False
    cams2 = [
        (1, 5, 100, 400),   # only covers distance up to 5
        (5, 10, 100, 200),  # leaves 200-400 uncovered for distance (5,10)
    ]
    print("Example 2 (expect False):", cameras_suffice(desired_distance, desired_light, cams2))

    # Example 3: Multiple distance segments with different cameras; full coverage -> True
    cams3 = [
        (1, 4, 100, 400),
        (4, 7, 100, 400),
        (7, 10, 100, 400),
    ]
    print("Example 3 (expect True):", cameras_suffice(desired_distance, desired_light, cams3))

    # Example 4: Floating point ranges
    desired_distance_f = (0.0, 10.0)
    desired_light_f = (0.0, 1.0)
    cams4 = [
        (-5.0, 3.5, -1.0, 2.0),   # clipped to [0.0, 3.5] × [0.0, 1.0]
        (3.5, 10.0, 0.0, 1.0),
    ]
    print("Example 4 (expect True):", cameras_suffice(desired_distance_f, desired_light_f, cams4))

    # Example 5: Zero coverage
    print("Example 5 (expect False):", cameras_suffice((0,1), (0,1), []))


if __name__ == "__main__":
    _examples()
