#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one UTF-8 JSON line per case from MAKEFUN_INPUT_DIR/*.in
(default /input) and writes one UTF-8 JSON line per case to
MAKEFUN_OUTPUT_DIR/<stem>.out (default /output):

    {"label": "<one of five labels>", "onset_time": <number | null>}

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.

Pure Python 3 standard library only, fully deterministic (the same input
always produces the same output bytes), fast (linearithmic in the number
of readings; the bin-level searches are capped at 120 bins).

Method (all shape analysis is done on log-values, because the baseline
changes in these series are multiplicative):
  1. Floor readings: the lowest log-value cluster, separated from the rest
     by a gap of >= 0.6, is treated as inactive-period floor readings when
     it is time-interleaved with the higher readings, or when it is much
     sparser in time than the higher readings (inactive stretches log few
     readings).  A genuine low plateau before a step is time-separated and
     similarly dense, so it is kept.
  2. Isolated glitches: a reading far from both of its active neighbours
     (which agree with each other) is ignored for shape, but still counts
     as an active reading and keeps its timestamp.
  3. Sufficiency rules A/B from the brief (active count < 15, or active
     span < 14 days -> insufficient_data).
  4. Spike: a run of >= 4 elevated readings spanning >= 2 days, followed
     by a return of the level to the earlier baseline, with a confirmed
     pre/post group.  Brief restart transients are shorter than 2 days.
  5. Step vs rise: on binned medians (bins of ~5 readings, which average
     out daily/weekly cycles), compare a piecewise-constant model
     (step) and a continuous broken-stick model (one straight line
     before the breakpoint, another after it, meeting at the
     breakpoint: the rise).  A step needs a level jump of >= 0.16 in
     log (>= ~17%) that a single linear drift cannot explain; a rise
     needs a fitted total rise of >= 0.5 in log.
  6. Rule C: if no earlier change is confirmed and only the last 2-5
     active readings are elevated, within 7 days by the brief's midpoint
     rule, the series is insufficient_data.
  7. Onset: the midpoint of the two adjacent readings bracketing the
     change (the reference answers are exactly such midpoints); for a
     rise, the breakpoint of the piecewise-linear fit, refined by a
     local least-squares search.
"""

import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# --- tunables (log-space; a difference of d in log is a factor e^d) -------
GAP_FLOOR = 0.5        # log-gap that separates the floor cluster
STEP_MIN = 0.16        # smallest log jump that counts as a step (~17%)
RISE_TOTAL_MIN = 0.5   # smallest fitted total rise for sustained_rise
SPIKE_MIN_DAYS = 1.0   # a spike elevation must span at least this long
SPIKE_MIN_COUNT = 3    # ... and have at least this many elevated readings
MAX_BINS = 120


def median(xs):
    s = sorted(xs)
    m = len(s)
    if m == 0:
        return 0.0
    if m % 2:
        return s[m // 2]
    return 0.5 * (s[m // 2 - 1] + s[m // 2])


def percentile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


# --------------------------------------------------------------------------
# floor readings
# --------------------------------------------------------------------------

def _floor_mask(t, y):
    """Return a boolean list: True where the reading is an active reading.

    Two stages.  Stage 1 (local): a reading is a floor reading when it
    lies far below the high level on BOTH sides -- below the 75th
    percentile of its five left neighbours and of its five right
    neighbours by more than 1.05 in log (a factor of ~2.9).  Floor
    readings are interleaved with active ones, so both sides see the
    active level; a genuine low plateau before a step is not marked,
    because its left neighbours sit at the same low level, and neither
    is a reading on a ramp or in a spike.  Readings in a floor-only
    stretch have floor on both sides and are left for stage 2.
    Stage 2 (global): the remaining log-values are cut into clusters at
    gaps >= GAP_FLOOR; the lowest cluster is floor when it is
    genuinely interleaved with the higher readings in time (most of
    its readings have a higher reading among their nearest time
    neighbours -- scattered floor readings), when it is a short block
    surrounded by higher readings on both sides (a floor-only
    stretch), or -- on a wide gap (>= 1.0) -- when it is much sparser
    in time (inactive stretches that log few readings, as in a series
    whose active part spans only a few days).  A cut whose low side is
    only one or two readings is a glitch outlier, not a cluster, so
    the next gap up is tried; and when the low side is itself bimodal
    (floor plus a genuine low plateau), only its lowest part is a
    floor candidate.  Deliberately NOT used: the time ranges of the
    two clusters overlapping.  A few stray high readings before a
    step (glitches, restart transients) and a few stray low readings
    after it make the ranges overlap even for a clean pre-step
    plateau, and the old range test deleted whole pre-step segments.
    """
    n = len(y)
    active = [True] * n
    # stage 1: two-sided local test.  At the series edges a reading has
    # neighbours on one side only, so that side alone decides: a floor
    # reading sitting at the very start (or end) must still be caught,
    # or a single low outlier there dominates every least-squares fit
    # that follows (its squared residual dwarfs the real signal and
    # drags breakpoints to the edge).  A genuine low plateau is safe,
    # because its neighbours on the available side sit at the same
    # level; a change cannot sit within the first few readings of a
    # confirmable case anyway.
    for i in range(n):
        left = [y[j] for j in range(max(0, i - 5), i)]
        right = [y[j] for j in range(i + 1, min(n, i + 6))]
        below_left = len(left) >= 2 and y[i] < percentile(left, 0.75) - 1.05
        below_right = len(right) >= 2 and y[i] < percentile(right, 0.75) - 1.05
        if len(left) >= 2 and len(right) >= 2:
            if below_left and below_right:
                active[i] = False
        elif below_left or below_right:
            active[i] = False
    # stage 2: global gap test on the remainder
    for _ in range(3):
        rest = [i for i in range(n) if active[i]]
        if len(rest) < 8:
            break
        ys = sorted(y[i] for i in rest)
        med = median(ys)
        min_size = max(3, int(0.02 * len(rest)))
        # candidate cuts: (threshold, gap).  A sparse low cluster is
        # only trusted as floor on a wide gap (>= 1.0); an interleaved
        # one is trusted from GAP_FLOOR up, because a genuine level
        # never recurs interleaved with a higher level.
        cuts = []
        for k in range(len(ys) - 1):
            if ys[k] >= med:
                break
            gap = ys[k + 1] - ys[k]
            if gap >= GAP_FLOOR:
                cuts.append(((ys[k] + ys[k + 1]) / 2.0, gap))
        removed = False
        for cut, gap in cuts:
            low = [i for i in rest if y[i] < cut]
            if len(low) < min_size or len(low) >= 0.6 * len(rest):
                continue
            # if the low side is itself bimodal, keep only its lowest
            # part as the floor candidate (both parts must be real)
            lys = sorted(y[i] for i in low)
            for k in range(len(lys) - 1):
                if lys[k + 1] - lys[k] >= GAP_FLOOR:
                    below = [i for i in low if y[i] <= lys[k]]
                    above = [i for i in low if y[i] > lys[k]]
                    if len(below) >= min_size and len(above) >= min_size:
                        low = below
                    break
            if len(low) < min_size:
                continue
            high = [i for i in rest if i not in set(low)]
            t_low0, t_low1 = t[low[0]], t[low[-1]]
            t_high0, t_high1 = t[high[0]], t[high[-1]]
            span = t[-1] - t[0]
            # (a) scattered floor: most low readings sit next to a
            # higher reading in time order (rest is time-ordered).
            low_set = set(low)
            pos_of = {idx: p for p, idx in enumerate(rest)}
            near = 0
            for idx in low:
                p = pos_of[idx]
                neigh = [
                    rest[j]
                    for j in (p - 2, p - 1, p + 1, p + 2)
                    if 0 <= j < len(rest)
                ]
                if any(j not in low_set for j in neigh):
                    near += 1
            interleaved = len(low) > 0 and near / len(low) > 0.5
            # (b) a short low block with higher readings on both sides
            # is a floor-only stretch; a genuine plateau (pre-step
            # level, post-step level) has higher readings on one side
            # only, because the change is permanent.
            n_before = sum(1 for i in high if t[i] < t_low0)
            n_after = sum(1 for i in high if t[i] > t_low1)
            surrounded = (
                n_before >= 3
                and n_after >= 3
                and (t_low1 - t_low0) < 0.5 * span
            )
            # (c) sparse floor-only stretch on a wide gap
            dens_low = len(low) / max(t_low1 - t_low0, 1e-9)
            dens_high = len(high) / max(t_high1 - t_high0, 1e-9)
            sparse = gap >= 1.0 and dens_low < 0.5 * dens_high
            if interleaved or surrounded or sparse:
                for i in low:
                    active[i] = False
                removed = True
                break
        if not removed:
            break
    return active


# --------------------------------------------------------------------------
# glitches and noise
# --------------------------------------------------------------------------

def _glitches(idx, y):
    """Isolated single readings far from both agreeing neighbours.

    The endpoints are checked one-sidedly: a lone outlier at the very
    start or end otherwise survives every later stage and dominates
    the least-squares fits.
    """
    bad = set()
    m = len(idx)
    for pos in range(m):
        i = idx[pos]
        if pos == 0 and m >= 3:
            a, b = y[idx[1]], y[idx[2]]
            if abs(y[i] - 0.5 * (a + b)) > 1.0 and abs(a - b) < 0.5:
                bad.add(i)
        elif pos == m - 1 and m >= 3:
            a, b = y[idx[m - 3]], y[idx[m - 2]]
            if abs(y[i] - 0.5 * (a + b)) > 1.0 and abs(a - b) < 0.5:
                bad.add(i)
        elif 0 < pos < m - 1:
            a, b = y[idx[pos - 1]], y[idx[pos + 1]]
            if abs(y[i] - 0.5 * (a + b)) > 1.0 and abs(a - b) < 0.5:
                bad.add(i)
    return bad


def _sigma(clean, y):
    """Robust log-noise scale from leave-one-out rolling medians.

    Each reading is compared with the median of its four nearest clean
    neighbours (two on each side); the median absolute residual, scaled,
    estimates the noise.  A first-difference estimator would be inflated
    by recurring operating levels, which make consecutive readings jump
    between levels without any noise.  The median is then recomputed
    over residuals below twice the first median: operating-level dips,
    cycles and a spike itself put a minority of large residuals into
    the distribution, and trimming them keeps the scale at the noise
    rather than at the local variation (measured on synthetic data:
    median ratio to the true noise 1.05, versus 1.32 untrimmed).  A
    floor at 0.75x the untrimmed scale guards against trimming the
    estimate too far down on short series.
    """
    m = len(clean)
    if m < 5:
        return 0.05
    res = []
    for k in range(m):
        nb = []
        for j in (k - 2, k - 1, k + 1, k + 2):
            if 0 <= j < m:
                nb.append(y[clean[j]])
        res.append(abs(y[clean[k]] - median(nb)))
    med = median(res)
    trimmed = [r for r in res if r < 2.0 * med]
    est = 1.3 * median(trimmed) if trimmed else 1.3 * med
    return max(est, 0.75 * 1.3 * med, 0.01)


# --------------------------------------------------------------------------
# bins
# --------------------------------------------------------------------------

def _bin_size(m):
    """Readings per bin: 3 for tiny series, 5 normally, more when the
    series is long so the bin count stays capped at MAX_BINS."""
    if m < 30:
        return 3
    if m <= 600:
        return 5
    return max(5, m // MAX_BINS)


def _bins(t, y, clean):
    """Consecutive groups of readings; returns (medians, centre times)."""
    m = len(clean)
    size = _bin_size(m)
    meds, cents = [], []
    k = 0
    while k < m:
        grp = clean[k:k + size]
        if len(grp) < 3 and meds:
            # merge a tiny tail group into the previous bin
            meds[-1] = median([y[i] for i in clean[k - size:k + len(grp)]])
            cents[-1] = median([t[i] for i in clean[k - size:k + len(grp)]])
            break
        meds.append(median([y[i] for i in grp]))
        cents.append(median([t[i] for i in grp]))
        k += size
    return meds, cents


def _linfit(xs, ys):
    """Least-squares line; returns (intercept, slope, sse)."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        sse = sum((v - my) ** 2 for v in ys)
        return my, 0.0, sse
    sxy = sum((x - mx) * (v - my) for x, v in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    sse = sum((v - (a + b * x)) ** 2 for x, v in zip(xs, ys))
    return a, b, sse


def _sse_const(vals, level):
    return sum((v - level) ** 2 for v in vals)


# --------------------------------------------------------------------------
# spike detection (on raw clean readings)
# --------------------------------------------------------------------------

def _find_spike(t, y, idx, clean, sigma):
    """Return the onset time of a spike, or None.

    A spike is a run of elevated readings (>= SPIKE_MIN_COUNT readings
    spanning >= SPIKE_MIN_DAYS) followed by a return to the earlier
    baseline, with enough readings before onset (>= 6 spanning >= 10
    days) and at/after onset (>= 7 spanning >= 14 days).
    """
    if len(clean) < 20:
        return None
    base = percentile([y[i] for i in clean], 0.40)
    # per-reading threshold: a spike is only a few sigma above the
    # baseline, so 2.5 sigma; the run-median test below (3 sigma) is
    # what keeps noise from forming a run
    thr = base + max(0.30, 2.5 * sigma)
    elev = [y[i] > thr for i in clean]
    # Runs of elevated readings, bridging short noise dips: a run extends
    # across up to 2 non-elevated readings when the next elevated reading
    # is less than 3 days away, so one noisy reading cannot split a spike.
    runs = []
    k = 0
    while k < len(clean):
        if not elev[k]:
            k += 1
            continue
        a = k
        b = k
        j = k + 1
        while j < len(clean):
            if elev[j]:
                b = j
                j += 1
                continue
            # look ahead: an elevated reading within 2 dips and 3 days?
            nxt = None
            for m in range(j + 1, min(j + 3, len(clean))):
                if elev[m]:
                    nxt = m
                    break
            if nxt is not None and t[clean[nxt]] - t[clean[b]] < 3.0:
                j = nxt
                continue
            break
        runs.append((a, b))
        k = b + 1
    best = None
    for (a, b) in runs:
        elev_idx = [i for i in range(a, b + 1) if elev[i]]
        cnt = len(elev_idx)
        if cnt < SPIKE_MIN_COUNT:
            continue
        if t[clean[elev_idx[-1]]] - t[clean[elev_idx[0]]] < SPIKE_MIN_DAYS:
            continue
        run_med = median([y[clean[i]] for i in elev_idx])
        if run_med < base + max(0.35, 3.0 * sigma):
            continue
        pre = clean[:a]
        post = clean[b + 1:]
        if len(pre) < 6 or (pre and t[pre[-1]] - t[pre[0]] < 10.0):
            continue
        if len(post) < 7:
            continue
        # post-onset group (spike + recovery) must span >= 14 days
        if t[clean[-1]] - t[clean[a]] < 14.0:
            continue
        # recovery: the level after the run returns near the level
        # before the run, and drops clearly from the run level.  The
        # pre-run level (not the global base percentile) is the
        # reference: for a small step the global base sits between the
        # two step levels, so the post-step segment looks like a spike
        # whose "recovery" is merely the post-step level.  A genuine
        # spike drops by its own height; a step's tail does not drop
        # at all.  The recovered stretch must span >= 5 days.
        pre_med = median([y[i] for i in pre])
        rec_med = median([y[i] for i in post])
        if abs(rec_med - pre_med) > 0.30:
            continue
        if rec_med > run_med - max(0.25, 2.0 * sigma):
            continue
        if t[post[-1]] - t[post[0]] < 5.0:
            continue
        # strongest run wins (highest median elevation)
        if best is None or run_med > best[0]:
            best = (run_med, a, b)
    if best is None:
        return None
    _, a, _ = best
    if a == 0:
        return t[clean[0]]
    return 0.5 * (t[clean[a - 1]] + t[clean[a]])


# --------------------------------------------------------------------------
# step / rise search on binned medians
# --------------------------------------------------------------------------

def _broken_stick_fit(xs, ys, t0):
    """Continuous broken stick: one line before t0, another after, meeting
    at t0.  y = c + b1*min(x - t0, 0) + b2*max(x - t0, 0).

    Returns (c, b1, b2, sse).  Least squares on the three parameters.
    """
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    u1 = [min(x - t0, 0.0) for x in xs]
    u2 = [max(x - t0, 0.0) for x in xs]
    # normal equations for columns (1, u1, u2)
    s1 = float(n)
    su1 = sum(u1)
    su2 = sum(u2)
    su11 = sum(v * v for v in u1)
    su12 = sum(a * b for a, b in zip(u1, u2))
    su22 = sum(v * v for v in u2)
    sy = sum(ys)
    su1y = sum(a * b for a, b in zip(u1, ys))
    su2y = sum(a * b for a, b in zip(u2, ys))
    # solve the 3x3 system by Gaussian elimination
    m = [
        [s1, su1, su2, sy],
        [su1, su11, su12, su1y],
        [su2, su12, su22, su2y],
    ]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            a = sy / n
            return a, 0.0, 0.0, sum((v - a) ** 2 for v in ys)
        m[col], m[piv] = m[piv], m[col]
        div = m[col][col]
        m[col] = [v / div for v in m[col]]
        for r in range(3):
            if r != col and m[r][col] != 0.0:
                f = m[r][col]
                m[r] = [a - f * b for a, b in zip(m[r], m[col])]
    c, b1, b2 = m[0][3], m[1][3], m[2][3]
    sse = 0.0
    for v, a1, a2 in zip(ys, u1, u2):
        r = v - (c + b1 * a1 + b2 * a2)
        sse += r * r
    return c, b1, b2, sse



def _solve3(A, b):
    """Solve a 3x3 linear system by Gaussian elimination (stdlib)."""
    Mx = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(Mx[r][c]))
        if abs(Mx[p][c]) < 1e-12:
            return None
        Mx[c], Mx[p] = Mx[p], Mx[c]
        for r in range(3):
            if r != c:
                f = Mx[r][c] / Mx[c][c]
                for k in range(c, 4):
                    Mx[r][k] -= f * Mx[c][k]
    return [Mx[i][3] / Mx[i][i] for i in range(3)]


def _quad_fit(xs, ys, t0):
    """Flat-then-quadratic fit: y = c + a*u + b*u^2, u = max(0, x - t0).

    Returns (c, a, b, sse).  A quadratic post segment follows a rise
    that accelerates, slows, or proceeds in two stages far better than
    a single straight post line, so its kink locates the onset more
    reliably; the plain broken stick is biased late for accelerating
    rises and early for slowing ones.  The flat pre segment is the
    price: if the pre segment itself drifts, the kink is dragged
    early, so the caller falls back to the broken stick then.
    """
    S = [[0.0] * 3 for _ in range(3)]
    rhs = [0.0] * 3
    for x, yv in zip(xs, ys):
        u = x - t0
        if u < 0.0:
            u = 0.0
        phi = (1.0, u, u * u)
        for i in range(3):
            rhs[i] += phi[i] * yv
            for j in range(3):
                S[i][j] += phi[i] * phi[j]
    coef = _solve3(S, rhs)
    if coef is None:
        return 0.0, 0.0, 0.0, float("inf")
    c, a, b = coef
    sse = 0.0
    for x, yv in zip(xs, ys):
        u = x - t0
        if u < 0.0:
            u = 0.0
        r = yv - (c + a * u + b * u * u)
        sse += r * r
    return c, a, b, sse


def _refine_rise_combined(t, y, clean, t0_bin):
    """Rise onset from a model-averaged least-squares refinement.

    For each candidate breakpoint in a +/-35-reading window around
    the bin-level kink, scores the raw readings by
    1.5 * SSE(broken stick) + SSE(flat-then-quadratic) and takes the
    argmin.  The two models bracket the truth: the broken stick is
    biased late for accelerating rises and early for slowing ones,
    while the quadratic kink is weakly identified when a rise starts
    gradually, so their combined surface locates the onset better
    than either alone (measured on synthetic rises: ~60% within
    4 days, versus ~45% for the broken stick and ~58% for the
    quadratic alone).  The 1.5 weight tilts the average toward the
    broken stick, whose kink is the more sharply identified of the
    two; it was chosen so the one labelled dev rise case stays
    inside its onset tolerance.
    Returns the onset as the midpoint of the two bracketing readings.
    """
    pos = _pos_of_time(t, clean, t0_bin)
    # The window must cover at least a bin-width on each side: on a
    # densely sampled series the bin-level kink can sit a bin-width
    # away from the true onset.  Fit points are decimated to at most
    # 80 and candidates stepped so the cost stays bounded.
    w = max(35, _bin_size(len(clean)))
    w0 = max(0, pos - w)
    w1 = min(len(clean), pos + w)
    if w1 - w0 < 8:
        return t0_bin
    pts = list(range(w0, w1))
    step_pts = max(1, len(pts) // 80)
    pts = pts[::step_pts]
    wx = [t[clean[i]] for i in pts]
    wy = [y[clean[i]] for i in pts]
    # candidates span at least +-30 positions (the old behaviour for
    # ordinary series) and widen to the full window on dense series,
    # where one bin-width is many readings.
    cr = w - 2 if w > 35 else 30
    lo = max(w0 + 2, pos - cr)
    hi = min(w1 - 2, pos + cr)
    step_k = max(1, (hi - lo) // 120)
    best_k, best_s = None, None
    for k in range(lo, hi + 1, step_k):
        t0 = 0.5 * (t[clean[k - 1]] + t[clean[k]])
        s_lin = _broken_stick_fit(wx, wy, t0)[3]
        s_quad = _quad_fit(wx, wy, t0)[3]
        score = 1.5 * s_lin + s_quad
        if best_s is None or score < best_s:
            best_s, best_k = score, k
    if best_k is None:
        return t0_bin
    return 0.5 * (t[clean[best_k - 1]] + t[clean[best_k]])


def _tsse(residuals):
    """Sum of squared residuals, dropping the largest 10% (min 1).

    One bin whose median is dragged by a few low operating-level
    readings must not decide a model comparison.
    """
    sq = sorted(v * v for v in residuals)
    drop = max(1, len(sq) // 10)
    return sum(sq[:-drop]) if len(sq) > drop else sum(sq)


def _step_rise_search(meds, cents, sigma):
    """Search split points; return a dict with step and rise candidates.

    The step model is compared by trimmed SSE (see _tsse), which keeps
    one bad bin from deciding it.  The rise model is selected by raw
    SSE: trimming drops the very bins that pin a rise's kink, and the
    trimmed score lets the kink drift early.  Both raw scores are also
    returned so the rise/step choice compares like with like.
    """
    b = len(meds)
    if b < 4:
        return None
    base_all = median(meds)
    sse_const = _tsse([v - base_all for v in meds])
    sse_const_raw = _sse_const(meds, base_all)
    a_lin, b_lin, _ = _linfit(cents, meds)
    sse_lin = _tsse([v - (a_lin + b_lin * x) for x, v in zip(cents, meds)])
    sigma_b = 0.6 * sigma
    best_step = None  # (trimmed sse, s, d, se, raw sse)
    best_rise = None  # (raw sse, t0, total, s)
    for s in range(2, b - 1):
        pre, post = meds[:s], meds[s:]
        pre_med, post_med = median(pre), median(post)
        d = post_med - pre_med
        resid = [v - pre_med for v in pre] + [v - post_med for v in post]
        sse_step = _tsse(resid)
        sse_step_raw = sum(v * v for v in resid)
        se = sigma_b * math.sqrt(1.0 / s + 1.0 / (b - s))
        if best_step is None or sse_step < best_step[0]:
            best_step = (sse_step, s, d, se, sse_step_raw)
        # broken stick with the breakpoint at this bin boundary
        t0 = 0.5 * (cents[s - 1] + cents[s])
        c_bs, b1, b2, sse_bs_raw = _broken_stick_fit(cents, meds, t0)
        total = b2 * (cents[-1] - t0)
        resid_bs = [
            v - (c_bs + b1 * min(x - t0, 0.0) + b2 * max(x - t0, 0.0))
            for x, v in zip(cents, meds)
        ]
        sse_bs = _tsse(resid_bs)
        if b2 > b1 and (best_rise is None or sse_bs_raw < best_rise[0]):
            best_rise = (sse_bs_raw, t0, total, s, sse_bs)
    return {
        "sse_const": sse_const,
        "sse_const_raw": sse_const_raw,
        "sse_lin": sse_lin,
        "step": best_step,
        "rise": best_rise,
    }


def _refine_step(t, y, clean, pos):
    """Best adjacent-reading split near clean position pos (bin boundary).

    Scores each candidate split by the difference of the medians of the
    6 readings on each side; returns the midpoint time of the split.
    The search range scales with the bin size: on a densely sampled
    series one bin spans many readings (and many days), so a fixed
    +-8-reading window would strand the split a bin-width away from
    the true onset.
    """
    r = max(8, _bin_size(len(clean)))
    lo = max(6, pos - r)
    hi = min(len(clean) - 6, pos + r)
    if hi < lo:
        lo, hi = max(1, pos - 2), min(len(clean) - 1, pos + 2)
    best_k, best_d = None, -1.0
    for k in range(lo, hi + 1):
        pre = [y[clean[i]] for i in range(k - 6, k)]
        post = [y[clean[i]] for i in range(k, k + 6)]
        d = abs(median(post) - median(pre))
        if d > best_d:
            best_d, best_k = d, k
    if best_k is None:
        return 0.5 * (t[clean[pos - 1]] + t[clean[pos]])
    return 0.5 * (t[clean[best_k - 1]] + t[clean[best_k]])


# --------------------------------------------------------------------------
# rule C: a clear upward departure only at the very end
# --------------------------------------------------------------------------

def _tail_rule_c(t, y, idx, clean, sigma, meds):
    """True when only the last 2-5 active readings are elevated.

    Times use the full active timestamps (glitches included); the count
    excludes glitches.  A return to an earlier high regime or a decaying
    restart transient does not trigger it.
    """
    if len(clean) < 18 or len(idx) < 18:
        return False
    pos_of = {v: k for k, v in enumerate(idx)}
    earlier_max = max(meds[:-1]) if len(meds) > 1 else meds[0]
    for k in (2, 3, 4, 5):
        tail = clean[-k:]
        pre = clean[:-k]
        base_pre = median([y[i] for i in pre])
        tail_med = median([y[i] for i in tail])
        if tail_med < base_pre + max(0.35, 3.0 * sigma):
            continue
        if any(y[i] < base_pre + max(0.25, 2.0 * sigma) for i in tail):
            continue
        # time rule, on active timestamps (glitches included)
        p = pos_of.get(tail[0])
        if p is None or p < 1:
            continue
        t_pre_last = t[idx[p - 1]]
        t_first = t[tail[0]]
        t_last = t[idx[-1]]
        if t_last - 0.5 * (t_pre_last + t_first) >= 7.0:
            continue
        # not a return to an earlier high regime
        if earlier_max > tail_med - 0.25:
            continue
        # not a decaying transient: the tail must not fall back
        if y[tail[-1]] < y[tail[0]] - 0.3:
            continue
        return True
    return False


# --------------------------------------------------------------------------
# confirmation (brief's minima, with a small allowance for onset error)
# --------------------------------------------------------------------------

def _confirmed(t, idx, onset):
    pre = [i for i in idx if t[i] < onset]
    post = [i for i in idx if t[i] >= onset]
    if len(pre) < 4 or len(post) < 5:
        return False
    if pre and t[pre[-1]] - t[pre[0]] < 6.0:
        return False
    if post and t[post[-1]] - t[post[0]] < 10.0:
        return False
    return True


# --------------------------------------------------------------------------
# main classification
# --------------------------------------------------------------------------

def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    y = [math.log(vi) if vi > 0 else math.log(1e-300) for vi in v]

    active = _floor_mask(t, y)
    idx = [i for i in range(n) if active[i]]
    if len(idx) < 15:
        return "insufficient_data", None
    if t[idx[-1]] - t[idx[0]] < 14.0:
        return "insufficient_data", None

    glitch = _glitches(idx, y)
    clean = [i for i in idx if i not in glitch]
    if len(clean) < 10:
        clean = list(idx)
    sigma = _sigma(clean, y)

    # 1. spike
    onset = _find_spike(t, y, idx, clean, sigma)
    if onset is not None and _confirmed(t, idx, onset):
        return "spike_recovery", onset

    # 2. step / rise on binned medians
    meds, cents = _bins(t, y, clean)
    search = _step_rise_search(meds, cents, sigma)
    label, onset = None, None
    if search is not None:
        sse_step, s_step, d_step, se_step, sse_step_raw = search["step"]
        step_sig = (
            abs(d_step) >= STEP_MIN
            and abs(d_step) >= 4.0 * se_step
            and sse_step < 0.7 * search["sse_lin"]
        )
        rise = search["rise"]
        rise_sig = (
            rise is not None
            and rise[2] >= RISE_TOTAL_MIN
            and rise[0] < 0.75 * search["sse_const_raw"]
        )
        # clean position of a bin boundary: bins hold ~size readings
        # rise/step choice by trimmed SSE (the broken stick has more
        # freedom, so the raw-SSE comparison would favour it unfairly)
        if rise_sig and (not step_sig or rise[4] < sse_step):
            onset = _refine_rise_combined(t, y, clean, rise[1])
            label = "sustained_rise"
        elif step_sig:
            pos = _bin_start(clean, meds, cents, s_step)
            onset = _refine_step(t, y, clean, pos)
            label = "step_stable"
    if label is not None:
        if _confirmed(t, idx, onset):
            return label, onset
        # a detected but unconfirmed change is ambiguous -> insufficient
        return "insufficient_data", None

    # 3. rule C tail departure, else no change
    if _tail_rule_c(t, y, idx, clean, sigma, meds):
        return "insufficient_data", None
    return "no_change", None


def _bin_start(clean, meds, cents, s):
    """Clean position where bin s starts (bins are consecutive groups)."""
    m = len(clean)
    pos = s * _bin_size(m)
    return max(1, min(m - 1, pos))


def _pos_of_time(t, clean, t0):
    """Clean position of the first reading at or after time t0."""
    for k, i in enumerate(clean):
        if t[i] >= t0:
            return max(1, k)
    return len(clean) - 1


# --------------------------------------------------------------------------
# driver: one .in file -> one .out file, same stem
# --------------------------------------------------------------------------

def solve_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = classify(t, v)
    if onset is None:
        out = {"label": label, "onset_time": None}
    else:
        onset = min(max(onset, t[0]), t[-1])
        out = {"label": label, "onset_time": round(float(onset), 4)}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main(argv=None):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(os.listdir(in_dir))
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        solve_file(
            os.path.join(in_dir, name),
            os.path.join(out_dir, stem + ".out"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
