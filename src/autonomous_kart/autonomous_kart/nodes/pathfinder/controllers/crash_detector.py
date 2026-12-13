"""Crash detector: reports a crash once the kart has been off the track, facing the wrong way, or reversing for hold_s.

https://github.com/EVC-Purdue/A27/issues/36
"""

import math

CAUSES = ("off_track", "wrong_way", "reversed")


class CrashDetector:
    def __init__(self, params: dict):
        self.enabled = params["crash_detect_enabled"]
        self.off_track_cte_m = params["crash_off_track_cte_m"]
        self.wrong_way_rad = params["crash_wrong_way_rad"]
        self.reverse_speed_mps = params["crash_reverse_speed_mps"]
        self.hold_s = params["crash_hold_s"]
        self.max_gap_s = params["crash_max_gap_s"]
        self.stamp_eps_s = params["stamp_eps_s"]
        self.reset()

    def reset(self) -> None:
        self.cause = None  # set at the first crash and kept until reset()
        self.since = dict.fromkeys(CAUSES)  # time each condition became true, None while it is false
        self.prev_time_s = None

    def update(self, time_s: float, cte_m: float, heading_error_rad: float, vx_mps: float) -> str | None:
        if not self.enabled:
            return None
        if self.cause is not None:
            return self.cause
        if not all(math.isfinite(v) for v in (time_s, cte_m, heading_error_rad, vx_mps)):
            self.since = dict.fromkeys(CAUSES)
            return None

        if self.prev_time_s is not None:
            dt = time_s - self.prev_time_s
            if abs(dt) <= self.stamp_eps_s:
                return None
            if dt < 0.0 or dt > self.max_gap_s:
                # The time across a clock reset or a gap was not observed, so the conditions start over
                self.since = dict.fromkeys(CAUSES)
        self.prev_time_s = time_s

        active = {
            "off_track": abs(cte_m) > self.off_track_cte_m,
            "wrong_way": abs(heading_error_rad) > self.wrong_way_rad,
            "reversed": vx_mps < -self.reverse_speed_mps,
        }
        for cause in CAUSES:
            if not active[cause]:
                self.since[cause] = None
                continue
            if self.since[cause] is None:
                self.since[cause] = time_s
            if time_s - self.since[cause] >= self.hold_s:
                self.cause = cause
                return cause
        return None
