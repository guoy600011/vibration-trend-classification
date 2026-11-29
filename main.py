"""Vibration trend classification and onset estimation.

Reads each `<id>.in` file in MAKEFUN_INPUT_DIR (default /input): one JSON
object {"timestamps": [...], "values": [...]}.  Writes `<id>.out` in
MAKEFUN_OUTPUT_DIR (default /output): one JSON line
{"label": <label>, "onset_time": <number or null>}.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Pure Python standard library, deterministic.
"""

import json
import math
import os
import sys
from bisect import bisect_left, insort

LN = math.log

# ---------------------------------------------------------------------------
# small numeric helpers


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _rolling_median(y, w):
    """Median of y over a centred window of width w (odd), shrinking at edges."""
    n = len(y)
    if n == 0:
        return []
    if w <= 1 or n <= 2:
        return list(y)
    h = w // 2
    win = sorted(y[0:h + 1])
    out = []
    for i in range(n):
        out.append(win[len(win) // 2] if len(win) % 2 else 0.5 * (win[len(win) // 2 - 1] + win[len(win) // 2]))
        # slide: drop y[i-h], add y[i+h+1]
        drop = i - h
        if drop >= 0:
            j = bisect_left(win, y[drop])
            if j < len(win) and win[j] == y[drop]:
                win.pop(j)
            else:  # pragma: no cover - numeric safety
                win.pop(j - 1 if j > 0 else 0)
        add = i + h + 1
        if add < n:
            insort(win, y[add])
    return out


def _envelope(y, half=7, q=0.8):
    """Rolling quantile of y over a centred window of 2*half+1 readings.

    With q = 0.8 this tracks the upper operating level of a duty-cycle
    series whose rolling median flips between two interleaved levels."""
    n = len(y)
    if n == 0:
        return []
    win = []
    for x in y[:half + 1]:
        insort(win, x)

    def quant():
        pos = q * (len(win) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(win) - 1)
        return win[lo] + (win[hi] - win[lo]) * (pos - lo)

    out = []
    for i in range(n):
        out.append(quant())
        drop = i - half
        if drop >= 0:
            j = bisect_left(win, y[drop])
            if j < len(win) and win[j] == y[drop]:
                win.pop(j)
            elif j > 0:
                win.pop(j - 1)
        add = i + half + 1
        if add < n:
            insort(win, y[add])
    return out


def _robust_sigma(y):
    """Robust per-reading noise scale (in log units) from first differences.

    Uses the 35th percentile of |diffs| rather than the median: in a
    duty-cycle series most first differences are jumps between the two
    operating levels, and the lower quantile still reflects the
    within-level noise."""
    if len(y) < 4:
        return 0.05
    diffs = [abs(y[i + 1] - y[i]) for i in range(len(y) - 1)]
    p35 = _quantile(diffs, 0.35)
    sigma = p35 / (0.454 * math.sqrt(2.0))
    return max(0.01, min(0.6, sigma))


# ---------------------------------------------------------------------------
# series preparation: floor/active split, glitch flags


def _active_indices(times, values):
    """Split off a low 'floor' cluster (inactive readings), if one is clear.

    Among the multiplicative gaps in the sorted values whose lower side
    looks like a sensor floor (small next to the level above the gap), the
    LARGEST gap ratio wins: duty-cycle readings can bridge the smaller gap
    between the floor and the operating level.  Returns the indices (into
    the raw arrays) of the active readings.
    """
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    sv = [values[i] for i in order]
    best = None  # (ratio, split position in sorted order)
    for k in range(n - 1):
        lo, hi = sv[k], sv[k + 1]
        if lo <= 0 or hi / lo < 2.0:
            continue
        lower_count = k + 1
        if lower_count < 2 or lower_count > 0.85 * n:
            continue
        upper_med = _median(sv[k + 1:])
        if lo > 0.25 * upper_med:
            continue
        if best is None or hi / lo > best[0]:
            best = (hi / lo, k)
    if best is None:
        return list(range(n))
    upper_idx = set(order[best[1] + 1:])
    lower_idx = [i for i in range(n) if i not in upper_idx]
    if upper_idx and lower_idx:
        # Undo rule 1: if the 'upper' cluster is temporally interior and the
        # lower cluster surrounds it in time, the lower cluster is a
        # baseline with a bump on top, not a floor.
        if min(upper_idx) > min(lower_idx) and max(upper_idx) < max(lower_idx):
            return list(range(n))
        # Undo rule 2: if both clusters span the whole time range AND the
        # lower cluster sits in the ambiguous band just under the split
        # threshold, it is a duty-cycle operating level, not an inactive
        # floor.  A really low cluster (<= 13% of the upper median) is a
        # floor even when its readings are interleaved in time.
        upper_med_all = _median(sv[best[1] + 1:])
        span = times[-1] - times[0]
        if span > 0 and sv[best[1]] > 0.13 * upper_med_all:
            def covers(idxs):
                ts = [times[i] for i in idxs]
                return min(ts) <= times[0] + 0.25 * span and max(ts) >= times[-1] - 0.25 * span
            if covers(lower_idx) and covers(upper_idx):
                return list(range(n))
    return sorted(upper_idx)


def _glitch_flags(y):
    """Flag isolated single-reading glitches in the log-value series.

    A candidate must also be level-isolated: if several other readings sit
    at the same level, the reading belongs to a recurring operating regime
    (duty cycle), not to a one-off sensor glitch."""
    n = len(y)
    flags = [False] * n
    if n < 3:
        return flags
    big = LN(3.0)
    agree = LN(1.5)
    cand = []
    for i in range(1, n - 1):
        a, b, c = y[i - 1], y[i], y[i + 1]
        if abs(a - c) <= agree and abs(b - 0.5 * (a + c)) > big:
            cand.append(i)
    # edges
    if abs(y[0] - _median(y[1:3])) > LN(3.2):
        cand.append(0)
    if abs(y[-1] - _median(y[-3:-1])) > LN(3.2):
        cand.append(n - 1)
    if cand:
        from bisect import bisect_left as _bl, bisect_right as _br
        sy = sorted(y)
        for i in cand:
            near = _br(sy, y[i] + 0.18) - _bl(sy, y[i] - 0.18)
            local = sum(1 for j in (i - 1, i, i + 1)
                        if 0 <= j < n and abs(y[j] - y[i]) <= 0.18)
            if near - local < 3:
                flags[i] = True
    return flags


# ---------------------------------------------------------------------------
# change-point scan on a decimated, median-smoothed log series


def _quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


class _Scan(object):
    def __init__(self, z, u, cidx):
        self.z = z
        self.u = u
        self.cidx = cidx  # clean-series index of each decimated point
        m = len(z)
        self.m = m
        # prefix sums for O(1) segment fits (powers of u up to 4, u^k * z)
        self.pz = [0.0] * (m + 1)
        self.pzz = [0.0] * (m + 1)
        self.pu = [0.0] * (m + 1)
        self.puu = [0.0] * (m + 1)
        self.puuu = [0.0] * (m + 1)
        self.puuuu = [0.0] * (m + 1)
        self.puz = [0.0] * (m + 1)
        self.puuz = [0.0] * (m + 1)
        for i in range(m):
            ui, zi = u[i], z[i]
            u2 = ui * ui
            self.pz[i + 1] = self.pz[i] + zi
            self.pzz[i + 1] = self.pzz[i] + zi * zi
            self.pu[i + 1] = self.pu[i] + ui
            self.puu[i + 1] = self.puu[i] + u2
            self.puuu[i + 1] = self.puuu[i] + u2 * ui
            self.puuuu[i + 1] = self.puuuu[i] + u2 * u2
            self.puz[i + 1] = self.puz[i] + ui * zi
            self.puuz[i + 1] = self.puuz[i] + u2 * zi

    def sse_const(self, a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        s = self.pz[b] - self.pz[a]
        return (self.pzz[b] - self.pzz[a]) - s * s / cnt

    def mean(self, a, b):
        return (self.pz[b] - self.pz[a]) / (b - a)

    def lin_fit(self, a, b):
        """Least squares line over [a, b): returns (sse, slope, level_at_start)."""
        cnt = b - a
        if cnt < 2:
            return self.sse_const(a, b), 0.0, self.mean(a, b) if cnt else 0.0
        su = self.pu[b] - self.pu[a]
        sz = self.pz[b] - self.pz[a]
        suu = self.puu[b] - self.puu[a]
        suz = self.puz[b] - self.puz[a]
        szz = self.pzz[b] - self.pzz[a]
        den = cnt * suu - su * su
        if den <= 1e-12:
            return self.sse_const(a, b), 0.0, sz / cnt
        slope = (cnt * suz - su * sz) / den
        icept = (sz - slope * su) / cnt
        sse = szz - 2.0 * icept * sz - 2.0 * slope * suz + cnt * icept * icept \
            + 2.0 * icept * slope * su + slope * slope * suu
        return max(0.0, sse), slope, icept

    def _post_moments(self, j, level):
        """Moments over the post segment [j, m) for a continuous departure
        from `level` at time u[j]: sums of x^k and x^k (z - level), x = u - u[j]."""
        m = self.m
        tau = self.u[j]
        cnt = m - j
        su = self.pu[m] - self.pu[j]
        suu = self.puu[m] - self.puu[j]
        suuu = self.puuu[m] - self.puuu[j]
        suuuu = self.puuuu[m] - self.puuuu[j]
        sz = self.pz[m] - self.pz[j]
        suz = self.puz[m] - self.puz[j]
        suuz = self.puuz[m] - self.puuz[j]
        szz = self.pzz[m] - self.pzz[j]
        s1 = su - cnt * tau
        s2 = suu - 2.0 * tau * su + cnt * tau * tau
        s3 = suuu - 3.0 * tau * suu + 3.0 * tau * tau * su - cnt * tau ** 3
        s4 = suuuu - 4.0 * tau * suuu + 6.0 * tau * tau * suu \
            - 4.0 * tau ** 3 * su + cnt * tau ** 4
        t0 = szz - 2.0 * level * sz + cnt * level * level
        t1 = (suz - tau * sz) - level * s1
        t2 = (suuz - 2.0 * tau * suz + tau * tau * sz) - level * s2
        return cnt, s1, s2, s3, s4, t0, t1, t2

    def hinge_fit(self, j, level):
        """Post segment = level + a * (u - u[j]), a >= 0.  Returns (sse, endlift)."""
        cnt, s1, s2, s3, s4, t0, t1, t2 = self._post_moments(j, level)
        if cnt < 2 or s2 <= 1e-12:
            return t0, 0.0
        a = t1 / s2
        if a < 0.0:
            a = 0.0
        sse = t0 - 2.0 * a * t1 + a * a * s2
        xmax = self.u[-1] - self.u[j]
        return max(0.0, sse), a * xmax

    def quad_fit(self, j, level):
        """Post segment = level + a x + b x^2 (x = u - u[j]), kept monotone
        non-decreasing over the segment.  Returns (sse, endlift)."""
        cnt, s1, s2, s3, s4, t0, t1, t2 = self._post_moments(j, level)
        if cnt < 3 or s2 <= 1e-12:
            return self.hinge_fit(j, level)
        det = s2 * s4 - s3 * s3
        if abs(det) <= 1e-12:
            return self.hinge_fit(j, level)
        a = (t1 * s4 - t2 * s3) / det
        b = (s2 * t2 - s3 * t1) / det
        xmax = self.u[-1] - self.u[j]
        if a + 2.0 * b * xmax < 0.0 or a < -0.5 * max(0.0, 2.0 * b * xmax):
            return self.hinge_fit(j, level)
        sse = t0 - 2.0 * a * t1 - 2.0 * b * t2 + a * a * s2 + 2.0 * a * b * s3 + b * b * s4
        return max(0.0, sse), a * xmax + b * xmax * xmax


def _decimate(ct, z):
    """Decimate the smoothed series to at most ~500 points for the scan."""
    n = len(z)
    if n <= 500:
        idx = list(range(n))
    else:
        step = int(math.ceil(n / 500.0))
        idx = list(range(0, n, step))
        if idx[-1] != n - 1:
            idx.append(n - 1)
    return [z[i] for i in idx], [ct[i] for i in idx], idx


# ---------------------------------------------------------------------------
# main classification


def classify(times, values):
    """Return (label, onset_time_or_None) for one series."""
    n = len(times)
    if n == 0:
        return "insufficient_data", None

    act = _active_indices(times, values)
    at = [times[i] for i in act]           # active times (floor removed)
    av = [values[i] for i in act]

    # Rule A: fewer than 15 active readings.
    if len(at) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    ay = [LN(v) for v in av]
    glitch = _glitch_flags(ay)
    ct = [at[i] for i in range(len(at)) if not glitch[i]]   # clean times
    cy = [ay[i] for i in range(len(at)) if not glitch[i]]   # clean log values
    if len(ct) < 10:
        return "no_change", None

    sigma = _robust_sigma(cy)
    w = 7 if len(cy) <= 400 else (11 if len(cy) <= 4000 else 21)
    zfull = _rolling_median(cy, w)
    efull = _envelope(cy)
    dz, du, dcidx = _decimate(ct, zfull)
    scan = _Scan(dz, du, dcidx)
    m = scan.m

    def confirm(onset_time):
        pre = [t for t in at if t < onset_time]
        post = [t for t in at if t >= onset_time]
        if len(pre) < 6 or len(post) < 7:
            return False
        if pre[-1] - pre[0] < 10.0:
            return False
        if post[-1] - post[0] < 14.0:
            return False
        return True

    # ---------------- step / rise scans on two substrates ----------------
    # The plain substrate is the rolling median of the clean log series.
    # The envelope substrate (rolling q80) tracks the upper operating
    # level of a duty-cycle series whose median flips between levels.
    # On duty-like series (consecutive readings jump between levels
    # constantly) the envelope path leads; otherwise the median path
    # leads and the envelope path is a fallback.  Spike detection sits
    # between the two paths on non-duty series, and ahead of both on
    # duty-like series (an envelope step detector would call a spike a
    # step, while the spike detector never fires on a true step).
    cand = None
    band = max(0.09, 0.6 * sigma)
    edz, _, _ = _decimate(ct, efull)
    escan = _Scan(edz, du, dcidx)

    def env_shift(kc, back=30, fwd=30, skip=2):
        """Shift of the upper envelope (q80 of the raw clean readings)
        across the boundary.  A duty-cycle mix change leaves both
        operating levels in place, so the envelope does not move; a
        genuine level change moves it by ~the full shift."""
        pre = cy[max(0, kc - back):kc]
        post = cy[kc + skip:kc + skip + fwd]
        if len(pre) < 5 or len(post) < 5:
            return None
        return _quantile(post, 0.8) - _quantile(pre, 0.8)

    def run_scan(sscan, sdz, sfull, refine_series, full_guards):
        """Step/rise scan on one substrate.  Returns (label, onset) for a
        confirmed change, a ("tail", kc, onset) candidate, or None."""
        if m < 8:
            return None
        sse0 = sscan.sse_const(0, m)
        var0 = sse0 if sse0 > 1e-9 else 1e-9
        steps = []
        rises = []
        for j in range(1, m):
            kc = dcidx[j]
            if kc < 5 or len(ct) - kc < 5:
                continue
            if ct[kc - 1] - ct[0] < 8.0 or ct[-1] - ct[kc] < 10.0:
                continue
            pre_mean = sscan.mean(0, j)
            shift = sscan.mean(j, m) - pre_mean
            sse_pre = sscan.sse_const(0, j)
            if shift >= 0.10:
                steps.append((sse_pre + sscan.sse_const(j, m), j, shift))
            sse_h, lift_h = sscan.hinge_fit(j, pre_mean)
            sse_q, lift_q = sscan.quad_fit(j, pre_mean)
            if lift_q >= lift_h:
                sse_r, lift_r = sse_q, lift_q
            else:
                sse_r, lift_r = sse_h, lift_h
            if lift_r >= 0.24:
                rises.append((sse_pre + sse_r, j, lift_r))
        steps.sort(key=lambda s: s[0])
        rises.sort(key=lambda s: s[0])
        chosen = None
        for (sse_s, j, shift) in steps[:3]:
            if shift < 0.115 or (1.0 - sse_s / var0) < 0.30:
                continue
            if full_guards:
                es = env_shift(dcidx[j])
                if es is not None and es < max(0.09, 0.5 * shift):
                    continue  # upper level unmoved: a mix change
            _, pre_slope, _ = sscan.lin_fit(0, j)
            pre_lift = pre_slope * (du[j - 1] - du[0]) if pre_slope > 0 else 0.0
            if pre_lift >= 0.25:
                continue  # the 'pre' segment was already rising: a rise
            tail_len = max(2, int(0.2 * (m - j)))
            if sscan.mean(m - tail_len, m) < sscan.mean(0, j) + 0.5 * shift:
                continue  # level fell back: a bump, not a step
            if _quantile(sdz[j:], 0.25) < sscan.mean(0, j) + 0.4 * shift:
                continue  # most post readings are not at the new level:
                # the 'shift' is a few tail readings pulling the mean up
            if shift <= 0.35:
                # a small 'step' narrower than the wander range of both
                # segments is drift / correlated noise, not a level change
                pre_range = _quantile(sdz[:j], 0.9) - _quantile(sdz[:j], 0.1)
                post_range = _quantile(sdz[j:], 0.9) - _quantile(sdz[j:], 0.1)
                if shift < 0.8 * pre_range and shift < 0.8 * post_range:
                    continue
            chosen = ("step", sse_s, j, shift)
            break
        rise_choice = None
        for (sse_r, j, lift) in rises[:3]:
            if lift < 0.30 or (1.0 - sse_r / var0) < 0.30:
                continue
            pre_mean = sscan.mean(0, j)
            end_level = sscan.mean(m - max(2, m // 10), m)
            total_lift = end_level - pre_mean
            if total_lift < 0.28:
                continue
            if full_guards:
                kc0 = dcidx[j]
                pre_env = cy[max(0, kc0 - 30):kc0]
                end_env = cy[len(cy) - 30:]
                if len(pre_env) >= 5 and len(end_env) >= 5 and \
                        _quantile(end_env, 0.8) - _quantile(pre_env, 0.8) < 0.40 * total_lift:
                    continue  # upper envelope barely moved: not a real rise
            # the rise must continue after the kink region, not jump once
            post_len = m - j
            mid_level = sscan.mean(j, j + max(2, post_len // 4))
            late_level = sscan.mean(m - max(2, post_len // 4), m)
            if late_level - mid_level < max(0.10, 0.30 * total_lift):
                continue
            if full_guards:
                # the old level must not persist at the end of the series
                kc = dcidx[j]
                pre_loc = _median(cy[max(0, kc - 18):kc]) if kc > 0 else cy[0]
                tail_slice = cy[len(cy) - max(5, len(cy) // 3):]
                frac_old = sum(1 for x in tail_slice if abs(x - pre_loc) <= band) / len(tail_slice)
                if frac_old >= 0.18:
                    continue
            rise_choice = ("rise", sse_r, j, lift)
            break
        if chosen is not None and rise_choice is not None:
            # a step whose post segment keeps climbing is a rise
            j = chosen[2]
            post_len = m - j
            mid_level = sscan.mean(j, j + max(2, post_len // 4))
            late_level = sscan.mean(m - max(2, post_len // 4), m)
            if late_level - mid_level >= max(0.10, 0.25 * chosen[3]):
                chosen = rise_choice
            else:
                _, slope_s, _ = sscan.lin_fit(j, m)
                lift_s = slope_s * (du[-1] - du[j]) if slope_s > 0 else 0.0
                if lift_s >= 0.5 * chosen[3] and rise_choice[1] <= chosen[1] * 1.05:
                    chosen = rise_choice
                elif rise_choice[1] <= chosen[1] * 0.85 and abs(du[rise_choice[2]] - du[j]) <= 12.0:
                    chosen = rise_choice
        elif chosen is None:
            chosen = rise_choice
        if chosen is not None:
            kind = chosen[0]
            j = chosen[2]
            kc = dcidx[j]
            if kind == "step":
                onset = _refine_step(ct, refine_series, kc, sscan,
                                     window=25 if full_guards else 10)
                if confirm(onset):
                    return ("step_stable", onset)
                return ("tail", kc, onset)
            onset = _refine_rise(ct, cy, sfull, kc)
            if confirm(onset):
                return ("sustained_rise", onset)
            return ("tail", kc, onset)
        return None

    if len(cy) >= 4:
        jumps = sum(1 for i in range(len(cy) - 1) if abs(cy[i + 1] - cy[i]) > 0.45)
        duty_like = jumps / (len(cy) - 1) > 0.18
    else:
        duty_like = False

    def try_spike():
        # On duty-like series the lightly smoothed median is regime noise;
        # the envelope (and the plain median) are the reliable substrates.
        if duty_like:
            subs = ((efull, _robust_sigma(efull)), (zfull, sigma))
        else:
            z3 = _rolling_median(cy, 3)
            subs = ((zfull, sigma), (z3, _robust_sigma(z3)),
                    (efull, _robust_sigma(efull)))
        for sfull, ssig in subs:
            sp = _spike(ct, cy, sfull, ssig)
            if sp is not None and confirm(sp):
                return ("spike_recovery", sp)
        return None
    zpath = (scan, dz, zfull, cy, True)
    epath = (escan, edz, efull, efull, False)
    if duty_like:
        plan = ("spike", "epath", "zpath")
    else:
        plan = ("zpath", "spike", "epath")
    for step_name in plan:
        if step_name == "spike":
            res = try_spike()
        elif step_name == "zpath":
            res = run_scan(*zpath)
        else:
            res = run_scan(*epath)
        if res is None:
            continue
        if res[0] == "tail":
            if cand is None:
                cand = res
            continue
        return res


    # ---------------- rule C / unconfirmed tail departure ----------------
    if _rule_c(ct, cy, at):
        return "insufficient_data", None
    if cand is not None and cand[0] == "tail":
        # a clear persistent departure at the very end that cannot be
        # confirmed (too few post-onset readings) is not judgeable
        kc = cand[1]
        if len(ct) - kc <= 6:
            return "insufficient_data", None

    return "no_change", None


def _refine_step(ct, cy, kc, scan, window=25):
    """Sharp boundary for a step: the split of maximum local contrast near
    the scan split, walked back over any ramp readings between the levels."""
    n = len(ct)
    pre_level = _median(cy[max(0, kc - 18):kc]) if kc > 0 else cy[0]
    post_level = _median(cy[kc:kc + 18]) if kc < n else cy[-1]
    wside = 6
    cands = []
    for b in range(max(wside, kc - window), min(n - wside, kc + window) + 1):
        contrast = _median(cy[b:b + wside]) - _median(cy[b - wside:b])
        cands.append((contrast, b))
    if not cands:
        return ct[min(kc, n - 1)]
    cands.sort(key=lambda c: -c[0])
    shift_full = post_level - pre_level
    b = cands[0][1]
    for contrast, bb in cands[:8]:
        # the winning boundary must persist: a restart transient has a
        # bigger local contrast than the step but decays within readings
        if contrast < 0.5 * shift_full:
            break
        after = cy[bb + wside:bb + wside + 12]
        if after and _median(after) < pre_level + 0.55 * shift_full:
            continue
        b = bb
        break
    shift = post_level - pre_level
    r = b
    if shift > 0:
        lo = pre_level + 0.12 * shift
        hi = post_level - 0.12 * shift
        while r > 0 and lo < cy[r - 1] < hi:
            r -= 1
    if r <= 0:
        return ct[0]
    return 0.5 * (ct[r - 1] + ct[r])


def _refine_rise(ct, cy, z, kc):
    """Onset of a rise: the last reading still touching the baseline's
    upper envelope after which the series stays departed.  The envelope
    comes from the last uncontaminated ~30-reading window at or before the
    scan kink (stepping back while the window itself trends upward)."""
    n = len(ct)
    win = None
    anchor = kc
    for _ in range(4):
        cand = z[max(0, anchor - 30):anchor]
        if len(cand) < 6:
            break
        third = max(1, len(cand) // 3)
        if anchor - 30 > 0 and _median(cand[-third:]) - _median(cand[:third]) >= 0.15:
            anchor = max(6, anchor - 30)
            continue
        win = cand
        break
    if win is not None:
        lp = _median(win)
        thresh = _quantile(win, 0.97) + 0.03
        for i in range(n - 2, max(0, kc - 80), -1):
            if z[i] <= thresh and _median(z[i + 1:i + 7]) >= thresh + 0.04:
                # z crosses the top of the baseline envelope at i; the
                # departure itself began while the curve was still
                # climbing through the envelope, so extrapolate the local
                # climb back down to near the baseline median.
                onset = 0.5 * (ct[i] + ct[i + 1])
                seg = z[max(0, i - 3):i + 10]
                if len(seg) >= 6:
                    head = _median(seg[:4])
                    tail = _median(seg[-4:])
                    t_head = ct[max(0, i - 2)]
                    t_tail = ct[min(n - 1, i + 7)]
                    if t_tail > t_head and tail > head:
                        slope = (tail - head) / (t_tail - t_head)
                        if slope > 0.002:
                            back = 0.45 * (thresh - lp) / slope
                            onset = max(ct[i] - min(back, 12.0), ct[max(0, i - 40)])
                return onset
        # fallback: first sustained crossing of a lower threshold
        lp = _median(win)
        p90 = _quantile(win, 0.9)
        thresh2 = p90 + max(0.05, 0.5 * (p90 - lp))
        for i in range(max(1, kc - 50), n):
            if z[i] >= thresh2 and min(z[i:i + 5]) >= thresh2 - 0.06:
                return 0.5 * (ct[i - 1] + ct[i])
    if kc <= 0:
        return ct[0]
    if kc >= n:
        return ct[-1]
    return 0.5 * (ct[kc - 1] + ct[kc])


def _spike(ct, cy, z, sigma):
    """Find a sustained elevation that recovers.  Returns onset or None."""
    n = len(ct)
    if n < 12:
        return None
    base = _median(z)
    delta = max(0.36, 3.4 * sigma)
    thresh = base + delta
    # candidate runs of z >= thresh (short shallow dips bridged)
    runs = []
    i = 0
    while i < n:
        if z[i] < thresh:
            i += 1
            continue
        last = i
        k = i
        while k + 1 < n:
            if z[k + 1] >= thresh:
                k += 1
                last = k
            elif z[k + 1] >= base + 0.4 * delta and k + 1 - last <= 2:
                k += 1  # bridge a short shallow dip
            else:
                break
        runs.append((i, last))
        i = last + 1
    best = None
    for (a, b) in runs:
        seg = z[a:b + 1]
        lift = _quantile(seg, 0.75) - base
        if lift < 0.42 or _median(seg) - base < 0.22:
            continue
        if b - a + 1 < 2:
            continue
        # recovery: the level after the run returns toward baseline
        after = z[b + 1:]
        if len(after) < 3:
            continue
        rec = _median(after[:max(3, len(after) // 2)])
        if rec > base + 0.45 * lift:
            continue
        # and the recovery persists to the end of the series (a rise or a
        # later step keeps the level up; a spike comes back and stays back)
        if len(after) >= 6:
            rec_tail = _median(after[2 * len(after) // 3:])
            if rec_tail > base + 0.5 * lift:
                continue
        # restart-transient shape: peak at the very start, decaying away
        peak_at = seg.index(max(seg))
        if peak_at == 0 and b - a + 1 <= 8 and seg[-1] < seg[0] - LN(1.25):
            continue
        score = lift * math.sqrt(b - a + 1)
        if best is None or score > best[0]:
            best = (score, a, b, base, lift)
    if best is None:
        return None
    _, a, b, base, lift = best
    # walk back over raw values to the first elevated reading
    r = a
    edge = base + 0.5 * lift
    while r > 0 and cy[r - 1] >= edge:
        r -= 1
    if r <= 0:
        return ct[0]
    return 0.5 * (ct[r - 1] + ct[r])


def _rule_c(ct, cy, at):
    """Rule C: a clear upward departure only at the very end, with 2..5
    elevated active readings (glitches already removed from ct/cy)."""
    n = len(ct)
    if n < 17:
        return False
    for mcount in (5, 4, 3, 2):
        tail = cy[n - mcount:]
        pre = cy[:n - mcount]
        if len(pre) < 10:
            continue
        base = _median(pre[-40:])
        tmed = _median(tail)
        if tmed - base < LN(1.30):
            continue
        if min(tail) - base < LN(1.08):
            continue
        # restart transient: strongly decaying tail
        if tail[-1] < tail[0] - LN(1.25) and mcount <= 3:
            continue
        # return to an earlier high regime does not count
        earlier = _rolling_median(pre, 3)
        if earlier and max(earlier) >= tmed - LN(1.06):
            continue
        t_first_tail = ct[n - mcount]
        pre_times = [t for t in at if t < t_first_tail]
        if not pre_times:
            continue
        mid = 0.5 * (pre_times[-1] + t_first_tail)
        if at[-1] - mid < 7.0:
            return True
    return False


# ---------------------------------------------------------------------------
# entry point


def _answer(times, values):
    try:
        label, onset = classify(times, values)
    except Exception:
        label, onset = "no_change", None
    if onset is not None and times:
        onset = max(times[0], min(times[-1], onset))
        onset = round(float(onset), 4)
    return {"label": label, "onset_time": onset}


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.loads(fh.read())
            times = [float(x) for x in data["timestamps"]]
            values = [float(x) for x in data["values"]]
            ans = _answer(times, values)
        except Exception:
            ans = {"label": "no_change", "onset_time": None}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(ans) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
