r"""AI-Native Session Observability & Diagnostics Recorder for VeriDR Live MR Demo.

Every live session writes a self-contained directory under:
  <repo_root>/outputs/sessions/<session_id>/
    ├── events.jsonl        (state transitions, user actions, E01..E06 errors, bug flags)
    ├── metrics.jsonl       (per-frame or 1Hz PC + headset FPS/latency/ROI-KB/SVG telemetry)
    └── snapshots/          (auto-captured 2x2 JPEGs on E04/E05/SVG_REJECT/USER_BUG_FLAG)

Designed so both human operators (in headset HUD / PC monitor) and AI agents
(via GET /v1/veridr/debug/summary or Pull-VeriDRDiagnostics.ps1) can pinpoint
the exact root cause and visual frame of any failure in seconds.
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import threading
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
SESSIONS_ROOT = Path(os.environ.get("VERIDR_SESSIONS_DIR", str(ROOT / "outputs" / "sessions")))

# Canonical human + machine error catalog shared identically with Unity client
ERROR_CATALOG: Dict[str, Dict[str, str]] = {
    "E01_NO_CAMERA_PERM": {
        "severity": "error",
        "human_zh": "未授予相机权限：请在头显系统弹窗点击允许",
        "human_en": "Camera permission missing: accept Android prompt in headset.",
    },
    "E02_ENTERPRISE_CAMERA_FAIL": {
        "severity": "error",
        "human_zh": "企业双目相机启动失败：请重开应用或检查 PICO OS 版本",
        "human_en": "Enterprise stereo camera failed: relaunch app or check PICO OS >= 5.15.",
    },
    "E03_PC_UNREACHABLE": {
        "severity": "error",
        "human_zh": "无法连接电脑服务：请检查 USB-C 线与 adb reverse",
        "human_en": "PC server unreachable: check USB-C cable and adb reverse tcp:18766.",
    },
    "E04_NO_TARGET_FOUND": {
        "severity": "warn",
        "human_zh": "未识别到目标：请把射线对准物体中心重试，或在电脑网页点选",
        "human_en": "Target not found: re-aim ray at object center or click in PC /monitor.",
    },
    "E05_HIGH_LATENCY": {
        "severity": "warn",
        "human_zh": "电脑响应超时：已平滑退回原生 90Hz 透视防眩晕",
        "human_en": "High latency: faded smoothly to native passthrough to prevent judder.",
    },
    "E06_TRACKING_LOST": {
        "severity": "warn",
        "human_zh": "头显定位短暂丢失：请面向光线充足区域",
        "human_en": "Head tracking lost: face a well-lit area.",
    },
}


class SessionRecorder:
    """Thread-safe JSONL + auto-snapshot recorder for live MR debugging."""

    def __init__(self, session_id: Optional[str] = None, root_dir: Path = SESSIONS_ROOT) -> None:
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = root_dir / self.session_id
        self.snapshots_dir = self.session_dir / "snapshots"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self.events_path = self.session_dir / "events.jsonl"
        self.metrics_path = self.session_dir / "metrics.jsonl"

        self._lock = threading.Lock()
        self._last_snap_time: Dict[str, float] = {}
        self._snap_seq: int = 0
        self.error_counts: Counter = Counter()
        self.recent_events: deque = deque(maxlen=60)
        self.recent_snapshots: deque = deque(maxlen=40)
        self.gpu_lat_samples: deque = deque(maxlen=600)
        self.dr_lat_samples: deque = deque(maxlen=600)
        self.roi_kb_samples: deque = deque(maxlen=600)
        self.headset_fps_latest: Dict[str, float] = {"p50": 0.0, "p05": 0.0}
        self._active_errors: Dict[Tuple[str, str], Dict[str, str]] = {}
        self.active_error: Optional[Dict[str, str]] = None
        self.started_at = time.time()

        # Persistent buffered append handles (eliminates open/write/close syscalls on every frame)
        self._metrics_io_lock = threading.Lock()
        self._events_fp = self.events_path.open("a", encoding="utf-8", buffering=8192)
        self._metrics_fp = self.metrics_path.open("a", encoding="utf-8", buffering=32768)
        self._last_flush_mono = time.monotonic()
        self._last_metrics_flush_mono = time.monotonic()
        self._closed = False
        self._writer_stop_flag = False
        self.writer_shutdown_timed_out = False
        self.metrics_dropped: int = 0
        self._metrics_q: queue.Queue = queue.Queue(maxsize=4096)
        self._writer_thread = threading.Thread(
            target=self._metrics_writer_loop, daemon=True, name="veridr-metrics-writer"
        )
        self._writer_thread.start()

        # Idle passthrough aggregation state (prevents 76 MB log bloat when headset sits idle in SelectingTarget)
        self._idle_agg_count = 0
        self._idle_agg_lat_sum = 0.0
        self._idle_agg_lat_max = 0.0
        self._idle_agg_last_emit = time.monotonic()
        self._idle_agg_last_row: Optional[Dict[str, object]] = None

        atexit.register(self.close)
        self.record_event("session_start", source="pc_server", detail={"session_id": self.session_id})

    def _refresh_active_error_locked(self) -> None:
        if not self._active_errors:
            self.active_error = None
            return
        # Prioritize severity=="error" over "warn", then newest timestamp
        def _prio(item: Tuple[Tuple[str, str], Dict[str, str]]) -> Tuple[int, float]:
            code = item[1].get("code", "")
            sev = ERROR_CATALOG.get(code, {}).get("severity", "warn")
            sev_rank = 1 if sev == "error" else 0
            try:
                ts_val = float(item[1].get("ts", "0"))
            except ValueError:
                ts_val = 0.0
            return (sev_rank, ts_val)

        _, best = max(self._active_errors.items(), key=_prio)
        self.active_error = dict(best)

    def _metrics_writer_loop(self) -> None:
        try:
            while True:
                try:
                    item = self._metrics_q.get(timeout=0.25)
                except queue.Empty:
                    if self._writer_stop_flag:
                        break
                    continue
                kind = item[0]
                if kind == "row":
                    _, row_obj, force_fl = item
                    line = json.dumps(row_obj, ensure_ascii=False) + "\n"
                    with self._metrics_io_lock:
                        if self._metrics_fp.closed:
                            self.metrics_dropped += 1
                        else:
                            try:
                                self._metrics_fp.write(line)
                                now_m = time.monotonic()
                                if force_fl or (now_m - self._last_metrics_flush_mono) >= 1.0:
                                    self._metrics_fp.flush()
                                    self._last_metrics_flush_mono = now_m
                            except Exception:
                                self.metrics_dropped += 1
                elif kind == "sync":
                    with self._metrics_io_lock:
                        try:
                            if not self._metrics_fp.closed:
                                self._metrics_fp.flush()
                                self._last_metrics_flush_mono = time.monotonic()
                        except Exception:
                            pass
                    item[1].set()
                elif kind == "stop":
                    with self._metrics_io_lock:
                        try:
                            if not self._metrics_fp.closed:
                                self._metrics_fp.flush()
                        except Exception:
                            pass
                    item[1].set()
                    break
        finally:
            # Writer thread has UNCONDITIONAL sole ownership of _metrics_fp finalization (drain + separate flush/close)!
            with self._metrics_io_lock:
                while True:
                    try:
                        rem = self._metrics_q.get_nowait()
                    except queue.Empty:
                        break
                    if rem[0] == "row":
                        if self._metrics_fp.closed:
                            self.metrics_dropped += 1
                        else:
                            try:
                                self._metrics_fp.write(json.dumps(rem[1], ensure_ascii=False) + "\n")
                            except Exception:
                                self.metrics_dropped += 1
                    elif rem[0] in ("sync", "stop"):
                        rem[1].set()
                if not self._metrics_fp.closed:
                    try:
                        self._metrics_fp.flush()
                    except Exception:
                        pass
                    try:
                        self._metrics_fp.close()
                    except Exception:
                        pass

    def _enqueue_metrics_item(self, item: Tuple, block: bool = False) -> bool:
        try:
            if block:
                self._metrics_q.put(item, timeout=2.0)
            else:
                self._metrics_q.put_nowait(item)
            return True
        except queue.Full:
            self.metrics_dropped += 1
            return False

    def _drain_metrics_writer(self) -> None:
        if not self._writer_thread.is_alive():
            return
        evt = threading.Event()
        if self._enqueue_metrics_item(("sync", evt), block=True):
            evt.wait(timeout=2.0)

    def _flush_idle_agg_locked(self, now_ts: float, now_mono: float) -> None:
        if self._idle_agg_count <= 0 or self._idle_agg_last_row is None or self._closed:
            return
        row = dict(self._idle_agg_last_row)
        row["ts"] = round(now_ts, 3)
        row["elapsed_s"] = round(now_ts - self.started_at, 3)
        row["idle_frames_aggregated"] = self._idle_agg_count
        row["latency_ms"] = round(self._idle_agg_lat_sum / max(1, self._idle_agg_count), 2)
        row["latency_max_ms"] = round(self._idle_agg_lat_max, 2)
        self._enqueue_metrics_item(("row", row, False), block=False)
        self._idle_agg_count = 0
        self._idle_agg_lat_sum = 0.0
        self._idle_agg_lat_max = 0.0
        self._idle_agg_last_emit = now_mono
        self._idle_agg_last_row = None

    def close(self, join_timeout: float = 2.0) -> None:
        stop_evt: Optional[threading.Event] = None
        writer_was_alive = False
        with self._lock:
            if self._closed:
                return
            try:
                self._flush_idle_agg_locked(time.time(), time.monotonic())
            except Exception:
                pass
            self._closed = True
            self._writer_stop_flag = True
            writer_was_alive = self._writer_thread.is_alive()
            if writer_was_alive:
                stop_evt = threading.Event()
                try:
                    self._metrics_q.put_nowait(("stop", stop_evt))
                except queue.Full:
                    try:
                        evicted = self._metrics_q.get_nowait()
                        if evicted[0] == "row":
                            self.metrics_dropped += 1
                    except queue.Empty:
                        pass
                    if not self._enqueue_metrics_item(("stop", stop_evt), block=True):
                        stop_evt = None
        if stop_evt is not None:
            stop_evt.wait(timeout=join_timeout)
        if writer_was_alive:
            self._writer_thread.join(timeout=join_timeout)
            self.writer_shutdown_timed_out = self._writer_thread.is_alive()
        else:
            # Fallback only if writer thread was never running before close()
            with self._metrics_io_lock:
                if not self._metrics_fp.closed:
                    try:
                        self._metrics_fp.flush()
                    except Exception:
                        pass
                    try:
                        self._metrics_fp.close()
                    except Exception:
                        pass
        with self._lock:
            if not self._events_fp.closed:
                try:
                    self._events_fp.flush()
                except Exception:
                    pass
                try:
                    self._events_fp.close()
                except Exception:
                    pass

    def clear_error(self, error_code: Optional[str] = None, source: Optional[str] = None) -> None:
        with self._lock:
            if error_code is None and source is None:
                self._active_errors.clear()
            else:
                to_del = [
                    k for k in self._active_errors.keys()
                    if (source is None or k[0] == source) and (error_code is None or k[1] == error_code)
                ]
                for k in to_del:
                    del self._active_errors[k]
            self._refresh_active_error_locked()

    def record_event(
        self,
        event_type: str,
        source: str = "pc_server",
        error_code: Optional[str] = None,
        detail: Optional[Dict] = None,
    ) -> Dict:
        now = time.time()
        entry: Dict[str, object] = {
            "ts": round(now, 3),
            "elapsed_s": round(now - self.started_at, 3),
            "session_id": self.session_id,
            "source": source,
            "event": event_type,
        }
        if error_code:
            meta = ERROR_CATALOG.get(error_code, {"severity": "warn", "human_zh": error_code, "human_en": error_code})
            entry["error_code"] = error_code
            entry["severity"] = meta["severity"]
            entry["hint_zh"] = meta["human_zh"]
            entry["hint_en"] = meta["human_en"]
        if detail:
            entry["detail"] = detail

        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            is_telemetry = event_type == "headset_telemetry"
            if error_code and not is_telemetry:
                self.error_counts[error_code] += 1
                self._active_errors[(source, error_code)] = {
                    "code": error_code,
                    "source": source,
                    "hint_zh": str(entry.get("hint_zh", "")),
                    "hint_en": str(entry.get("hint_en", "")),
                    "ts": str(entry["ts"]),
                }
                self._refresh_active_error_locked()
            elif event_type == "error_cleared":
                clr_code = str(detail.get("error_code", "")) if isinstance(detail, dict) and detail.get("error_code") else None
                to_del = [
                    k for k in self._active_errors.keys()
                    if (clr_code is None and (source == "control" or k[0] == source))
                    or (clr_code is not None and k[1] == clr_code)
                ]
                for k in to_del:
                    del self._active_errors[k]
                self._refresh_active_error_locked()
            elif event_type in ("memory_reset", "target_locked", "diminishing_active"):
                if event_type == "memory_reset":
                    self._active_errors.clear()
                else:
                    for k in list(self._active_errors.keys()):
                        if k[1] == "E04_NO_TARGET_FOUND":
                            del self._active_errors[k]
                self._refresh_active_error_locked()
            elif is_telemetry and not error_code:
                # Healthy headset telemetry with empty error_code clears stale client-sourced errors
                for k in list(self._active_errors.keys()):
                    if k[0] == "pico_client":
                        del self._active_errors[k]
                self._refresh_active_error_locked()

            if detail and "headset_fps_p50" in detail:
                self.headset_fps_latest["p50"] = float(detail["headset_fps_p50"])
                self.headset_fps_latest["p05"] = float(detail.get("headset_fps_p05", 0.0))

            self.recent_events.append(entry)
            if not self._closed:
                self._events_fp.write(line + "\n")
                now_mono = time.monotonic()
                if (not is_telemetry) or (now_mono - self._last_flush_mono) >= 1.0:
                    self._events_fp.flush()
                    self._last_flush_mono = now_mono
        return entry

    def record_metrics(self, metrics: Dict[str, object], roi_bytes_total: int) -> None:
        now = time.time()
        now_mono = time.monotonic()
        lat = float(metrics.get("latency_ms", 0.0))
        mode = str(metrics.get("mode", ""))
        has_target = bool(metrics.get("has_target", False))
        err_code = str(metrics.get("error_code", ""))
        is_idle_pt = (mode == "passthrough") and (not has_target) and (not err_code) and (lat < 80.0)

        row: Dict[str, object] = {
            "ts": round(now, 3),
            "elapsed_s": round(now - self.started_at, 3),
            "roi_kb": round(roi_bytes_total / 1024.0, 2),
            **metrics,
        }
        with self._lock:
            if "latency_ms" in metrics:
                self.gpu_lat_samples.append(lat)
                if has_target or mode in ("verified_obs", "harmonic_fallback", "cache_fallback", "neural_fallback"):
                    self.dr_lat_samples.append(lat)
            self.roi_kb_samples.append(roi_bytes_total / 1024.0)

            if self._closed:
                return
            if is_idle_pt:
                self._idle_agg_count += 1
                self._idle_agg_lat_sum += lat
                if lat > self._idle_agg_lat_max:
                    self._idle_agg_lat_max = lat
                self._idle_agg_last_row = row
                if (now_mono - self._idle_agg_last_emit) >= 1.0:
                    self._flush_idle_agg_locked(now, now_mono)
                return

            # Active DR, preview, error, or slow frame: enqueue independent row off critical path (0 JSON/disk I/O on frame thread!)
            self._flush_idle_agg_locked(now, now_mono)
            self._enqueue_metrics_item(("row", row, bool(err_code) or lat >= 150.0), block=False)

    def should_capture_snapshot(
        self,
        reason: str,
        force: bool = False,
        min_interval_s: float = 2.5,
    ) -> bool:
        """Fast rate-limit check BEFORE copying frame buffers or rendering 2x2 JPEGs."""
        if force:
            return True
        now = time.time()
        with self._lock:
            prev = self._last_snap_time.get(reason, -999.0)
            return (now - prev) >= min_interval_s

    def maybe_save_snapshot(
        self,
        reason: str,
        frame_id: int,
        monitor_jpg: bytes,
        force: bool = False,
        min_interval_s: float = 2.5,
    ) -> Optional[Path]:
        """Save a 2x2 diagnostic JPEG on anomaly or user bug flag (rate-limited)."""
        now = time.time()
        with self._lock:
            prev = self._last_snap_time.get(reason, -999.0)
            if (not force) and (now - prev) < min_interval_s:
                return None
            self._last_snap_time[reason] = now
            self._snap_seq += 1
            snap_seq = self._snap_seq

        safe_reason = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in reason)[:32]
        out_p = self.snapshots_dir / f"f{frame_id:05d}_{safe_reason}.jpg"
        if out_p.exists():
            out_p = self.snapshots_dir / f"f{frame_id:05d}_s{snap_seq:03d}_{safe_reason}.jpg"
        out_p.write_bytes(monitor_jpg)
        rec = {
            "ts": round(now, 3),
            "frame_id": frame_id,
            "reason": reason,
            "path": str(out_p),
        }
        with self._lock:
            self.recent_snapshots.append(rec)
        self.record_event("snapshot_saved", source="pc_server", detail=rec)
        return out_p

    def build_ai_summary(self, extra: Optional[Dict] = None) -> Dict[str, object]:
        """Emit a compact, high-signal diagnostics JSON specifically formatted for AI agent root-cause analysis."""
        self._drain_metrics_writer()
        with self._lock:
            lats = list(self.gpu_lat_samples)
            dr_lats = list(self.dr_lat_samples)
            kbs = list(self.roi_kb_samples)
            errs = dict(self.error_counts)
            evts = list(self.recent_events)[-20:]
            snaps = list(self.recent_snapshots)[-15:]
            active_err = dict(self.active_error) if self.active_error else None
            active_errs_all = [dict(v) for v in self._active_errors.values()]
            h_fps = dict(self.headset_fps_latest)

        def pct(vals: List[float], q: float) -> float:
            if not vals:
                return 0.0
            s = sorted(vals)
            idx = min(len(s) - 1, max(0, int(round((q / 100.0) * (len(s) - 1)))))
            return round(float(s[idx]), 2)

        summary: Dict[str, object] = {
            "session_id": self.session_id,
            "session_dir": str(self.session_dir),
            "events_jsonl": str(self.events_path),
            "metrics_jsonl": str(self.metrics_path),
            "uptime_s": round(time.time() - self.started_at, 1),
            "frames_recorded": len(lats),
            "metrics_dropped": int(self.metrics_dropped),
            "pc_gpu_latency_ms": {
                "p50": pct(lats, 50),
                "p95": pct(lats, 95),
                "max": round(max(lats), 2) if lats else 0.0,
            },
            "dr_active_latency_ms": {
                "p50": pct(dr_lats, 50),
                "p95": pct(dr_lats, 95),
                "max": round(max(dr_lats), 2) if dr_lats else 0.0,
            },
            "roi_payload_kb": {
                "p50": pct(kbs, 50),
                "p95": pct(kbs, 95),
            },
            "headset_fps": h_fps,
            "active_error": active_err,
            "active_errors": active_errs_all,
            "error_counts": errs,
            "recent_snapshots": snaps,
            "recent_events": evts,
        }
        if extra:
            summary.update(extra)
        return summary
