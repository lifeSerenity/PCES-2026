"""Successive Sweep Search (Funke et al., Algorithm 2), with recovery indices.

The two maximization coordinates are (p, p+q). Both Pareto inputs are
ordered by decreasing p and increasing p+q. The next Pareto sum is the
lexicographically greatest pair whose second coordinate exceeds the last
output. The range-minimum sweep uses maximization coordinates.
"""

from pces.compiler import ResourceLimit


def merge_sss(left, right_q, right_p, guard, extra_storage=0):
    left_p = tuple(row[1] for row in left)
    left_v = tuple(row[0] + row[1] for row in left)
    right_v = tuple(q + p for q, p in zip(right_q, right_p, strict=True))
    row_p, row_v, column_p, column_v = left_p, left_v, right_p, right_v
    swapped = len(column_p) > len(row_p)
    if swapped:
        row_p, row_v, column_p, column_v = column_p, column_v, row_p, row_v

    def output_pair(i, j, p, v):
        if swapped:
            i, j = j, i
        return v - p, (p, left[i][2], j)

    start_p, start_v = row_p[0] + column_p[0], row_v[0] + column_v[0]
    final_v = row_v[-1] + column_v[-1]
    output = [output_pair(0, 0, start_p, start_v)]
    inspections = sweeps = 0
    storage = extra_storage + len(left) + 2 * (len(left) + len(right_q))
    guard.states(storage + len(output))
    if len(column_p) == 1:
        # A singleton summand only translates the other input.
        for i in range(1, len(row_p)):
            if i % 256 == 0:
                guard.check()
            guard.states(storage + len(output) + 1)
            output.append(output_pair(i, 0, row_p[i] + column_p[0], row_v[i] + column_v[0]))
        return output, dict(algorithm="sss_translation", possible=len(left) * len(right_q),
                            evaluated=len(output), skipped=0, inspections=len(output), sweeps=0)

    previous_v = start_v
    while previous_v < final_v:
        guard.check()
        sweeps += 1
        best = None
        i = len(row_p) - 1
        for j, (p, v) in enumerate(zip(column_p, column_v, strict=True)):
            if j % 128 == 0:
                guard.check()
            inspections += 1
            if row_v[i] + v <= previous_v:
                continue
            while i and row_v[i - 1] + v > previous_v:
                i -= 1
                inspections += 1
                if inspections % 256 == 0:
                    guard.check()
            candidate = (row_p[i] + p, row_v[i] + v, i, j)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
            if i == 0:
                break  # Remaining columns can only decrease the first coordinate.
        if best is None:
            raise ArithmeticError("SSS did not find the next Pareto point")
        if inspections > guard.limits.max_merge_candidates:
            raise ResourceLimit("merge_candidate_gate")
        p, previous_v, i, j = best
        guard.states(storage + len(output) + 1)
        output.append(output_pair(i, j, p, previous_v))
    possible = len(left) * len(right_q)
    return output, dict(algorithm="sss", possible=possible, evaluated=inspections,
                        skipped=None, inspections=inspections, sweeps=sweeps)
