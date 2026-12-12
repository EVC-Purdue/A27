"""Crash detector: latches when the kart stays off the track, facing the wrong way, or reversing.

https://github.com/EVC-Purdue/A27/issues/36
"""

import math

FAILURE_CAUSES = ("off_track", "wrong_way", "reversed")


class CrashDetector:
    def __init__(
        self,
        enabled: bool,
        off_track_cte_m: float,
        wrong_way_rad: float,
        reverse_speed_mps: float,
        hold_s: float,
        stamp_eps_s: float,
        max_gap_s: float,
        hold_eps_s: float,
    ):
        self.enabled = bool(enabled)
        self.off_track_cte_m = float(off_track_cte_m)
        self.wrong_way_rad = float(wrong_way_rad)
        self.reverse_speed_mps = float(reverse_speed_mps)
        self.hold_s = max(float(hold_s), 0.0)
        self.stamp_eps_s = stamp_eps_s  # stamps closer than this are the same stamp
        self.max_gap_s = max_gap_s  # a longer gap between stamps restarts the hold timers
        self.hold_eps_s = hold_eps_s
        self.cause: str | None = None
        self._start_t: dict[str, float | None] = dict.fromkeys(FAILURE_CAUSES)
        self._prev_t: float | None = None

    def reset(self) -> None:
        self.cause = None
        self._clear_timers()
        self._prev_t = None

    def _clear_timers(self) -> None:
        for key in FAILURE_CAUSES:
            self._start_t[key] = None

    def update(self, time_s: float, cte_m: float, heading_error_rad: float, vx_mps: float) -> str | None:
        if not self.enabled:
            return None
        if self.cause is not None:
            return self.cause
        if not (
            math.isfinite(time_s)
            and math.isfinite(cte_m)
            and math.isfinite(heading_error_rad)
            and math.isfinite(vx_mps)
        ):
            self._clear_timers()
            return None

        if self._prev_t is not None:
            if time_s < self._prev_t - self.stamp_eps_s or time_s - self._prev_t > self.max_gap_s:
                # A clock reset or a gap restarts the hold timers, so time that was not observed does not count
                self._clear_timers()
            elif abs(time_s - self._prev_t) <= self.stamp_eps_s:
                return None
        self._prev_t = time_s

        conditions = (
            ("off_track", self.off_track_cte_m > 0.0 and abs(cte_m) > self.off_track_cte_m),
            ("wrong_way", self.wrong_way_rad > 0.0 and abs(heading_error_rad) > self.wrong_way_rad),
            ("reversed", self.reverse_speed_mps > 0.0 and vx_mps < -self.reverse_speed_mps),
        )
        for name, active in conditions:
            if active:
                if self._start_t[name] is None:
                    self._start_t[name] = time_s
                if time_s - self._start_t[name] >= self.hold_s - self.hold_eps_s:
                    self.cause = name
                    return name
            else:
                self._start_t[name] = None
        return None
