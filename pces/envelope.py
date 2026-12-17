"""Exact integer envelopes, slope events, and reusable support queries."""
from dataclasses import dataclass
from bisect import bisect_right


@dataclass(frozen=True, slots=True)
class Envelope:
    q: tuple
    p: tuple
    prefix: tuple
    prefix_arg: tuple
    suffix: tuple
    suffix_arg: tuple

    @classmethod
    def build(cls, q, p):
        if not q or len(q) != len(p) or any(a >= b for a, b in zip(q, q[1:])):
            raise ValueError('nonempty sorted unique loads required')
        prefix, pa, suffix, sa = [], [], [0] * len(q), [0] * len(q)
        best = None
        for i, (load, score) in enumerate(zip(q, p)):
            if best is None or load + score > best:
                best, arg = load + score, i
            prefix.append(best); pa.append(arg)
        best = None
        for i in range(len(q) - 1, -1, -1):
            if best is None or p[i] > best:
                best, arg = p[i], i
            suffix[i], sa[i] = best, arg
        return cls(tuple(q), tuple(p), tuple(prefix), tuple(pa), tuple(suffix), tuple(sa))

    def query(self, t):
        k = bisect_right(self.q, t)
        lower = self.prefix[k - 1] if k else None
        upper = t + self.suffix[k] if k < len(self.q) else None
        if upper is not None and (lower is None or upper > lower):
            return upper, self.suffix_arg[k]
        return lower, self.prefix_arg[k - 1]

    def events(self, check=lambda: None):
        initial = self.query(0)[0]
        bounds = [0] + [q for q in self.q if q > 0]
        split = bisect_right(self.q, 0)
        events, previous, first = [], None, None
        for k, left in enumerate(bounds):
            if k % 256 == 0:
                check()
            if k:
                split += 1
            right = bounds[k + 1] if k + 1 < len(bounds) else None
            a = self.prefix[split - 1] if split else None
            b = self.suffix[split] if split < len(self.q) else None
            cross = None
            if b is None:
                slope = 0
            elif a is None or a <= left + b:
                slope = 1
            else:
                slope = 0
                if right is None or a - b < right:
                    cross = a - b
            if k == 0:
                first = slope
            elif slope != previous:
                events.append((left, slope - previous))
            previous = slope
            if cross is not None:
                events.append((cross, 1)); previous = 1
        if previous != 0:
            raise ArithmeticError('nonconstant envelope tail')
        return initial, first, events


@dataclass(frozen=True, slots=True)
class Curve:
    points: tuple
    hull: tuple
    event_occurrences: int

    @classmethod
    def build(cls, envelopes, guard):
        value, slope, merged, occurrences = 0, 0, {}, 0
        for envelope in envelopes:
            guard.check()
            initial, derivative, events = envelope.events(guard.check)
            value += initial; slope += derivative; occurrences += len(events)
            guard.events(occurrences)
            for position, delta in events:
                merged[position] = merged.get(position, 0) + delta
        return cls.from_events(value,slope,merged,occurrences,guard)

    @classmethod
    def from_events(cls,value,slope,merged,occurrences,guard):
        points, previous = [(0, value)], 0
        for position, delta in sorted(merged.items()):
            if not delta:
                continue
            guard.check()
            value += slope * (position - previous)
            points.append((position, value))
            slope += delta; previous = position
        if slope != 0:
            raise ArithmeticError('nonconstant aggregate envelope tail')
        hull = []
        for point in points:
            while len(hull) >= 2:
                a, b = hull[-2:]
                cross = (b[0] - a[0]) * (point[1] - b[1]) - (b[1] - a[1]) * (point[0] - b[0])
                if cross < 0:
                    break
                hull.pop()
            hull.append(point)
        return cls(tuple(points), tuple(hull), occurrences)

    def query(self, budget):
        """Earliest optimum, O(log hull size); budget validity checked by caller."""
        lo, hi = 0, len(self.hull) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            a, b = self.hull[mid:mid + 2]
            if b[1] - budget * b[0] > a[1] - budget * a[0]:
                lo = mid + 1
            else:
                hi = mid
        t, value = self.hull[lo]
        return value - budget * t, t


class EventAccumulator:
    """Replace group events incrementally; rebuild only the global sweep/hull.

    snapshot costs O(E log E); this is NOT a fully dynamic logarithmic hull.
    """
    def __init__(self,envelopes,guard):
        self.guard=guard; self.value=self.slope=self.occurrences=0
        self.merged={};self.parts=[];self.event_builds=0;self.snapshots=0
        for envelope in envelopes:
            self.replace(len(self.parts),envelope)

    def replace(self,gid,envelope):
        self.guard.check()
        part=envelope.events(self.guard.check)
        old=self.parts[gid] if gid<len(self.parts) else (0,0,())
        count=self.occurrences+len(part[2])-len(old[2])
        # Old/new lists coexist during replacement; gates are logical, not bytes.
        self.guard.events(self.occurrences+len(part[2]))
        for position,delta in old[2]:
            value=self.merged.get(position,0)-delta
            if value:self.merged[position]=value
            else:self.merged.pop(position,None)
        for position,delta in part[2]:
            value=self.merged.get(position,0)+delta
            if value:self.merged[position]=value
            else:self.merged.pop(position,None)
        self.value+=part[0]-old[0];self.slope+=part[1]-old[1]
        self.occurrences=count;self.event_builds+=1
        if gid==len(self.parts):self.parts.append(part)
        else:self.parts[gid]=part

    def snapshot(self):
        self.snapshots+=1
        return Curve.from_events(self.value,self.slope,self.merged,self.occurrences,self.guard)
