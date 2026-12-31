#!/usr/bin/env python3
"""PiCar · camera bench 2.1. No chassis, rangefinder, global HAT reset or trigger driver.

Pi:   python3 camera_bench.py  (forward localhost:8080 with VS Code)
Mac:  python3 camera_bench.py  (uses the SSH alias picar and ~/picar-x on the Pi)
--view-only never imports robot_hat. --self-test uses fake devices only.
Public build: hardware preview only. Interactive controls use fake servos in --demo.
Before testing, power down, disconnect stuck P3 and the toy's trigger supply and clear the moving parts.
"""

from __future__ import annotations

import argparse
import json
import math
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL = str(Path(__file__).resolve().with_name("network.rpk"))
REMOTE = "picar-x/camera_bench.py"
W, H = 640, 480
PINS = ("P1", "P0", "P2")  # Never initialize the jammed P3, including at startup.
HOME = (-3.5, -6.0, -7.0)
# Conservative bench limits relative to the calibrated camera and toy mount.
LIMITS = ((-32.0, 32.0), (-22.0, 14.0))
ACQUIRE, HOLD, NEED = 0.48, 0.32, 5
STALE, LEASE, IDLE, SESSION = 0.38, 1.1, 12.0, 90.0
CLOCK = time.monotonic


def sensor_clock_ns():
    """Linux libcamera timestamps use boot time. Offline tests may run on macOS."""
    if hasattr(time, "CLOCK_BOOTTIME"):
        return time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    return time.monotonic_ns()


def clamp(x, lo, hi):
    return min(max(x, lo), hi)


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int
    score: float
    why: str = ""

    @property
    def center(self):
        return (self.x + self.w / 2, self.y + self.h / 2)

    def wire(self):
        return [self.x, self.y, self.w, self.h, round(self.score, 4), self.why]


def unpack_outputs(outputs):
    """Validate the RPK once. Values in the padding are unspecified."""
    import numpy as np

    if len(outputs) < 3:
        raise ValueError("RPK layout")
    coords = np.asarray(outputs[0][0], float)
    scores = np.asarray(outputs[1][0], float).ravel()
    classes = np.asarray(outputs[2][0], float).ravel()
    total = len(scores)
    if coords.ndim == 1:
        coords = coords.reshape(-1, 4)
    elif coords.shape == (4, total) and total != 4:
        coords = coords.T
    if coords.shape != (total, 4) or len(classes) != total:
        raise ValueError(f"RPK shapes: {coords.shape}, {scores.shape}, {classes.shape}")
    n = total
    if len(outputs) > 3:
        count = np.asarray(outputs[3], float).ravel()
        if len(count) != 1 or not 0 <= count[0] <= total or count[0] != int(count[0]):
            raise ValueError("RPK count")
        n = int(count[0])
    b, s, c = coords[:n], scores[:n], classes[:n]
    if (
        not np.isfinite(b).all()
        or not np.isfinite(c).all()
        or not np.isfinite(s).all()
        or np.any((s < 0) | (s > 1))
        or np.any(c != np.floor(c))
    ):
        raise ValueError("RPK values")
    return b, s, c, bool(not n and np.any(scores > 0))


def box_issue(x, y, w, h, roi, image=None, frame=(W, H)):
    """Conservative checks for full, upright figurines. No colour or skin classifier."""
    ox, oy, rw, rh = roi
    if (x <= max(0, ox) + 5 or x + w >= min(frame[0], ox + rw) - 5) and (
        y <= max(0, oy) + 5 or y + h >= min(frame[1], oy + rh) - 5
    ):
        return "CORNER"
    if h < 1.15 * w:
        return "WIDE"
    if image is None:
        return ""
    import numpy as np

    # Exclude the edges of the box and the bottom where a hand often enters.
    # The green channel is independent of RGB/BGR layout. Average 2x2 cells to
    # suppress sensor noise before measuring contrast at adjacent cells.
    patch = image[y + h // 10 : y + 4 * h // 5, x + w // 6 : x + w - w // 6, 1]
    rows, cols = patch.shape[0] // 2, patch.shape[1] // 2
    if min(rows, cols) < 3:
        return "DETAIL"
    plane = patch[: 2 * rows, : 2 * cols].astype(np.int16)
    sums = plane[::2, ::2] + plane[::2, 1::2] + plane[1::2, ::2] + plane[1::2, 1::2]
    # Rough contrast check, not a calibrated focus measurement.
    edges = sum(
        np.count_nonzero(np.abs(np.diff(sums, axis=axis)) >= 4 * 18) for axis in (0, 1)
    )
    return "DETAIL" if edges < max(3, sums.size // 100) else ""


def decode(outputs, size, roi=(0, 0, W, H), yx=False, image=None):
    """Map valid XYXY detections back into the current preview."""
    import numpy as np

    if outputs is None:
        return [], 0, "NO TENSOR"
    if min(size) <= 0:
        raise ValueError("RPK size")
    b, s, c, _ = unpack_outputs(outputs)
    n = len(s)
    if not n:
        return [], 0, "EMPTY"
    if yx:
        b = b[:, [1, 0, 3, 2]]
    ox, oy, rw, rh = roi
    out = []
    note = "OTHER CLASS" if np.any(s > 0) else "EMPTY"
    for i in np.flatnonzero((c == 0) & (s > 0)):
        a = b[i]
        if a.max() > 1.5:
            a = a / [size[0], size[1], size[0], size[1]]
        note = "GEOMETRY"
        if a.min() < -0.08 or a.max() > 1.08:
            continue
        rect = np.clip(a, 0, 1) * [rw, rh, rw, rh] + [ox, oy, ox, oy]
        x, y, x2, y2 = np.rint(np.clip(rect, 0, [W, H, W, H])).astype(int).tolist()
        w, h = x2 - x, y2 - y
        if min(w, h) <= 0:
            continue
        why = ""
        if w < 12 or h < 22:
            why = "SMALL"
        elif not 0.65 < h / w < 4.4 or w > W * 0.85 or w * h > W * H * 0.55:
            why = "SHAPE"
        else:
            why = box_issue(x, y, w, h, roi, image if s[i] >= 0.25 else None)
        out.append(Box(x, y, w, h, float(s[i]), why))
    out.sort(key=lambda z: z.score, reverse=True)
    if out:
        note = (
            "BOX"
            if any(not a.why and a.score >= ACQUIRE for a in out)
            else ("WEAK" if any(not a.why for a in out) else out[0].why)
        )
    return out, n, note


def deduplicate(boxes):
    """Drop overlapping copies of the same detection before association."""
    kept = []
    for a in sorted(boxes, key=lambda z: (bool(z.why), -z.score)):
        for b in kept:
            iw = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
            ih = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
            area = iw * ih
            if area > 0.54 * (a.w * a.h + b.w * b.h - area):
                break
        else:
            kept.append(a)
    return kept


class Tracker:
    """Five matched frames in a rolling window, bounded weak-score continuity."""

    def __init__(self):
        self.last = None
        self.smooth = None
        self.seen = self.strong = self.last_input = -math.inf
        self.window = deque(maxlen=7)
        self.hits = 0
        self.locked = False
        self.trusted = False
        self.strong_box = None
        self.previous = []
        self.visible = []

    def step(self, boxes, now):
        self.trusted = False
        if not math.isfinite(now) or now <= self.last_input:
            self.visible = []
            return None
        if (
            now - self.seen > (0.33 if self.locked else 0.18)
            or now - self.strong > (0.55 if self.locked else 0.30)
            or now - self.last_input > 0.22
        ):
            self.__init__()
        self.last_input = now
        # Keep single-frame clutter out of the HUD, including secondary boxes.
        self.visible = [
            i
            for i, b in enumerate(boxes)
            if not b.why
            and b.score >= ACQUIRE
            and any(
                math.dist(b.center, p.center) < clamp(p.h * 0.42, 18, 56)
                and 0.65 < b.w / p.w < 1.55
                and 0.65 < b.h / p.h < 1.55
                for p in self.previous
            )
        ]
        self.previous = [p for p in boxes if not p.why and p.score >= HOLD]
        best, rank = None, -math.inf
        for i, b in enumerate(boxes):
            if b.why:
                continue
            x, y = b.center
            if self.last is None:
                if b.score < ACQUIRE:
                    continue
                cost = math.hypot(x - W / 2, y - H / 2) / 400
            else:
                if b.score < (0.25 if self.locked else HOLD):
                    continue
                u, v = self.last.center
                gate = clamp(0.58 * self.last.h, 26, 72)
                cost = math.hypot(x - u, y - v) / gate
                if (
                    cost > 1
                    or not 0.57 < b.h / self.last.h < 1.75
                    or (b.score < ACQUIRE and cost > 0.52)
                ):
                    continue
                # Do this before ranking. A sudden change of shape must earn
                # a new confirmation, even if it persists for two frames.
                if (
                    not 0.68 < b.w / self.last.w < 1.47
                    or not 0.72 < b.h / self.last.h < 1.39
                ):
                    continue
                # Low scores may bridge small gaps but cannot walk away from
                # the last strong detection one small step at a time.
                ref = self.strong_box
                if b.score < ACQUIRE and (
                    math.dist(b.center, ref.center) > clamp(ref.h * 0.38, 14, 42)
                    or not 0.75 < b.w / ref.w < 1.34
                    or not 0.75 < b.h / ref.h < 1.34
                ):
                    continue
                cost += 0.25 * abs(math.log(b.w / self.last.w))
            value = b.score - 0.65 * cost
            if value > rank:
                best, rank = i, value
        if best is None:
            self.window.append(0.0)
            if not self.locked:
                self.hits = sum(s >= HOLD for s in self.window)
            return None
        b = boxes[best]
        self.window.append(b.score)
        if b.score >= ACQUIRE:
            self.strong = now
            self.strong_box = b
        if not self.locked:
            self.hits = min(NEED, sum(s >= HOLD for s in self.window))
            self.locked = (
                self.hits >= NEED
                and sum(s >= ACQUIRE for s in self.window) >= 2
                and now - self.strong <= 0.22
            )
        if self.locked and b.score < HOLD:
            # Visual continuity only. Never let very weak boxes drag the centre.
            return best
        # Down-weight small jitters. Follow deliberate motion more quickly.
        if self.smooth is None:
            self.smooth = b
        else:
            old = self.smooth
            alpha = clamp(0.24 + math.dist(old.center, b.center) / 50, 0.24, 0.82)
            if b.score < ACQUIRE:
                alpha = min(alpha, 0.38)
            x, y, w, h = [
                round(p + alpha * (q - p))
                for p, q in zip(
                    (old.x, old.y, old.w, old.h), (b.x, b.y, b.w, b.h), strict=True
                )
            ]
            self.smooth = Box(x, y, w, h, b.score)
        self.trusted = self.locked and b.score >= HOLD and now - self.strong <= 0.35
        self.last = b
        self.seen = now
        return best

    def overlay(self, now):
        if not self.locked or now - self.seen > 0.20:
            return None
        return self.smooth.wire()


def step_pose(pose, center, dt):
    # Camera pan/tilt. Optional P2 mirrors horizontal displacement only.
    dx, dy = center[0] - W / 2, center[1] - H / 2
    dt = clamp(dt, 0, 0.075)
    out = []
    for old, err, fov, pixels, sign, bounds in zip(
        pose, (dx, dy), (66.3, 52.3), (W, H), (-1, 1), LIMITS, strict=True
    ):
        offset = math.degrees(
            math.atan(2 * err / pixels * math.tan(math.radians(fov / 2)))
        )
        rate = 0 if abs(err) <= pixels * 0.022 else clamp(sign * 2.2 * offset, -24, 24)
        out.append(clamp(old + rate * dt, *bounds))
    return tuple(out)


class Rig:
    """Only the main control loop writes hardware. No global reset."""

    def __init__(self):
        self.axes = []
        self.pins = PINS[:2]
        self.writes = 0
        self.sent = [None] * 4
        self.pose = (0.0, 0.0)
        self.next_axis = 0.0
        self.settle_until = 0.0

    def initialize_one(self, now, factory=None):
        if now < self.next_axis or len(self.axes) == len(self.pins):
            return
        if factory is None:
            raise RuntimeError("Servo driver missing")
        i = len(self.axes)
        servo = factory(self.pins[i])
        self.axes.append(servo)
        servo.angle(HOME[i])
        self.writes += 1
        self.sent[i] = HOME[i]
        self.next_axis = now + 0.23
        self.settle_until = now + 0.42

    def move(self, center, dt):
        if len(self.axes) != len(self.pins):
            raise RuntimeError("Incomplete servo group")
        self.pose = step_pose(self.pose, center, dt)
        for i, servo in enumerate(self.axes):
            value = round(HOME[i] + self.pose[i % 2], 1)
            if abs(self.sent[i] - value) >= 0.24:
                servo.angle(value)
                self.writes += 1
                self.sent[i] = value

    def release(self):
        failures = []
        for i, servo in enumerate(self.axes):
            try:
                servo.pulse_width(0)
                self.sent[i] = None
            except Exception as ex:  # noqa: BLE001 - try every axis even after driver errors
                failures.append(f"{PINS[i]} {ex}")
        if failures:
            raise RuntimeError("Не снят PWM " + ", ".join(failures))
        self.__init__()


def rect_tuple(rect):
    return tuple(rect.to_tuple() if hasattr(rect, "to_tuple") else rect)


def crop_rect(full):
    x, y, w, h = full
    side = min(w, h) // 4 * 2
    if side <= 0:
        raise ValueError("Invalid sensor size")
    return x + (w - side) // 2, y + (h - side) // 2, side, side


def map_rect(roi, crop):
    # hflip+vflip. Both the survey region and normal scaler crop are concentric.
    x, y, w, h = roi
    cx, cy, cw, ch = crop
    if min(w, h, cw, ch) <= 0:
        raise ValueError("Invalid camera crop")
    return (
        (cx + cw - x - w) * W / cw,
        (cy + ch - y - h) * H / ch,
        w * W / cw,
        h * H / ch,
    )


@dataclass
class Frame:
    num: int
    at: float
    jpeg: bytes
    info: dict
    center: tuple | None
    valid: bool


class Bench:
    def __init__(self, view=False, demo=False):
        self.cv = threading.Condition()
        self.quit = threading.Event()
        self.token = secrets.token_hex(24)
        self.view = view
        self.demo = demo
        self.frame = None
        self.zoom = self.zoom_supported = False
        self.generation = 0
        self.owner = ""
        self.ack = 0
        self.since = self.beat = 0.0
        self.power = "Ожидание питания"
        self.power_time = -math.inf
        self.message = "Загрузка IMX500"
        self.fatal = ""
        self.angles = [None] * 4
        self.stage = "off"
        self.include_pan = False
        self.last_stop = ""
        self.writes = 0
        self.command_status = ""
        self.revision = 0

    def stop(self, reason):
        with self.cv:
            if self.owner:
                print(f"[STOP] {reason} | writes={self.writes}", flush=True)
                self.last_stop = reason
            self.owner = ""
            self.message = reason
            self.revision += 1
            self.cv.notify_all()

    def fail(self, reason):
        print("[FAULT]", reason, flush=True)
        with self.cv:
            self.fatal = reason
            self.stop(reason)

    def health(self, now):
        if self.view:
            return "Только просмотр"
        if self.fatal:
            return self.fatal
        if self.quit.is_set():
            return "Завершение"
        if not self.demo:
            if now - self.power_time > 1.8:
                return "Нет свежей проверки питания"
            if self.power:
                return self.power
        f = self.frame
        if f is None or now - f.at > STALE:
            return "Нет свежего кадра"
        if f.info["gen"] != self.generation or not f.valid:
            return "Нет корректных данных IMX"
        return ""

    def action(self, d, now):
        with self.cv:
            op = d.get("op")
            client = d.get("client")
            if not isinstance(client, str) or not 8 <= len(client) <= 64:
                return "Некорректная сессия"
            if op == "stop":
                reason = {
                    "hidden": "Страница скрыта",
                    "lost": "Потеря видеосвязи",
                    "lease": "Нет подтверждения от страницы",
                }.get(str(d.get("reason")), "Остановлено оператором")
                if self.owner:
                    self.stop(reason)
                else:
                    self.revision += 1
                return ""
            if op == "zoom":
                if (
                    self.owner
                    or self.stage != "off"
                    or not self.zoom_supported
                    or self.fatal
                ):
                    return "Сначала останови сопровождение"
                self.generation += 1
                self.zoom = not self.zoom
                self.message = "Смена области IMX"
                return ""
            if op not in ("start", "beat"):
                return "Неизвестная команда"
            if op == "beat" and client != self.owner:
                return "Сопровождение выключено"
            reason = self.health(now)
            if reason:
                return reason
            seq = d.get("seq")
            if (
                type(seq) is not int
                or not 0 <= self.frame.num - seq <= 5
                or (op == "beat" and seq <= self.ack)
            ):
                return "Устаревший кадр"
            if op == "start":
                if self.owner or self.stage != "off" or d.get("rev") != self.revision:
                    return "Обнови кадр перед стартом"
                self.include_pan = d.get("pan") is True
                self.writes = 0
                self.command_status = "Центрирование"
                self.last_stop = ""
                print(
                    f"[START] seq={seq} lag={self.frame.num - seq} axes={PINS if self.include_pan else PINS[:2]} P3 excluded",
                    flush=True,
                )
                self.owner = client
                self.since = now
                self.revision += 1
                self.message = "Центрирование"
            elif now - self.beat > LEASE:
                self.stop("Нет связи со страницей")
                return self.message
            self.ack = seq
            self.beat = now
            return ""

    def state(self, now):
        with self.cv:
            return {
                "on": bool(self.owner),
                "stage": self.stage,
                "rev": self.revision,
                "why": self.health(now),
                "msg": self.message,
                "error": self.fatal,
                "angles": self.angles,
                "writes": self.writes,
                "pan": self.include_pan,
                "previous": self.last_stop,
                "detail": self.command_status,
                "lag": self.frame.num - self.ack if self.owner and self.frame else 0,
                "zoom": self.zoom,
                "canZoom": self.zoom_supported,
                "view": self.view,
                "demo": self.demo,
                "stale": not self.frame or now - self.frame.at > STALE,
                "left": max(0, math.ceil(SESSION - now + self.since))
                if self.owner
                else 0,
            }

    def publish(self, frame):
        with self.cv:
            self.frame = frame
            if self.message in ("Загрузка IMX500", "Смена области IMX") and frame.valid:
                self.message = "Просмотр"
            self.cv.notify_all()


def watch_power(b):
    while not b.quit.is_set():
        try:
            out = subprocess.check_output(
                ["/usr/bin/vcgencmd", "get_throttled"], text=True, timeout=0.65
            )
            flags = int(out.strip().split("=")[-1], 16)
            temp = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
            reason = (
                f"Питание или температура {flags:#x}, {temp:.0f} °C"
                if flags & 15 or temp >= 75
                else ""
            )
        except (OSError, ValueError, subprocess.SubprocessError):
            reason = "Проверка питания недоступна"
        with b.cv:
            b.power = reason
            b.power_time = CLOCK()
        b.quit.wait(0.55)


class Control:
    def __init__(self, bench, factory=None):
        self.b = bench
        self.factory = factory
        self.rig = Rig()
        self.last_seq = 0
        self.last_time = self.last_seen = 0.0

    def release(self):
        b = self.b
        if self.rig.axes:
            pins = self.rig.pins[: len(self.rig.axes)]
            self.rig.release()
            if self.factory is not FakeServo:
                print("[STOP] PWM off", *pins, flush=True)
        with b.cv:
            b.stage = "off"
            b.angles = list(self.rig.sent)
        self.last_seq = 0

    def tick(self, now):
        b = self.b
        with b.cv:
            f = b.frame
            if b.owner:
                reason = b.health(now)
                if now - b.beat > LEASE:
                    reason = "Нет связи со страницей"
                if now - b.since >= SESSION:
                    reason = "Завершена сессия 90 с"
                if now - max(self.last_seen, b.since) > IDLE:
                    reason = "12 с без фигурки"
                if reason:
                    b.stop(reason)
            enabled = bool(b.owner)
            if enabled and b.stage == "off":
                b.stage = "home"
                self.rig.pins = PINS if b.include_pan else PINS[:2]
                self.last_seen = b.since
        if not enabled:
            if self.rig.axes or b.stage != "off":
                self.release()
            return
        if len(self.rig.axes) < len(self.rig.pins):
            if self.factory is None:
                from robot_hat import Servo

                self.factory = Servo
                return  # Re-check the lease and stop request after a possibly slow import.
            if b.owner and not b.quit.is_set():
                self.rig.initialize_one(now, self.factory)
        elif f.num != self.last_seq and f.at >= self.rig.settle_until:
            if b.stage == "home":
                with b.cv:
                    b.stage = "follow"
                    b.message = "Сопровождение включено"
                    b.revision += 1  # New confirmation window after servo settling.
                    print(
                        f"[FOLLOW] axes={self.rig.pins} sent={self.rig.sent}",
                        flush=True,
                    )
                self.last_time = f.at
            dt = f.at - self.last_time
            self.last_seq = f.num
            self.last_time = f.at
            if (
                f.center is not None
                and 0 < dt <= 0.16
                and b.owner
                and f.info.get("rev", b.revision) == b.revision
                and not b.quit.is_set()
            ):
                self.last_seen = now
                self.rig.move(f.center, dt)
        with b.cv:
            b.angles = list(self.rig.sent)
            b.writes = self.rig.writes
            if b.stage == "follow":
                if not f.center or f.info.get("rev", b.revision) != b.revision:
                    b.command_status = "Пауза · жду устойчивую рамку"
                elif any(
                    abs(x - y) < 0.01
                    for x, lim in zip(self.rig.pose, LIMITS, strict=True)
                    for y in lim
                ):
                    b.command_status = "Достигнут предел угла"
                elif (
                    abs(f.center[0] - W / 2) <= W * 0.022
                    and abs(f.center[1] - H / 2) <= H * 0.022
                ):
                    b.command_status = "В центре · удержание"
                else:
                    b.command_status = "Сопровождение"


class FakeServo:
    def __init__(self, pin):
        assert pin in PINS
        self.pin = pin
        self.value = None

    def angle(self, value):
        self.value = value

    def pulse_width(self, value):
        assert value == 0
        self.value = None


def check_coverage(phases, zoom_supported):
    # Exclude warm-up (5 frames) and two ROI changes (12 frames each).
    expected = (25, 18, 18) if zoom_supported else (85, 0, 0)
    return all(
        n >= math.ceil(0.8 * total) for n, total in zip(phases, expected, strict=True)
    )


def camera_worker(b, yx, check):
    import cv2
    from libcamera import Transform
    from picamera2 import Picamera2
    from picamera2.devices.imx500 import IMX500

    imx = IMX500(MODEL)
    camera = Picamera2(imx.camera_num)
    started = False
    full = None
    zoom = False
    try:
        config = camera.create_preview_configuration(
            main={"size": (W, H)},
            controls={"FrameRate": 20, "AeConstraintMode": 1},
            queue=False,
        )
        config["buffer_count"] = 4
        config.update(imx.config)
        config["transform"] = Transform(hflip=True, vflip=True)
        camera.configure(config)
        imx.show_network_fw_progress_bar()
        if b.quit.is_set():
            return
        camera.start()
        started = True
        size = tuple(map(int, imx.get_input_size()))
        if imx.config.get("roi") is not None:
            full = rect_tuple(imx.config["roi"])
        with b.cv:
            b.zoom_supported = bool(full and hasattr(imx, "set_inference_roi_abs"))
        print(
            f"[IMX500] model={MODEL} input={size} sensor={full} order={'YX' if yx else 'XY'}",
            flush=True,
        )
        tracker = Tracker()
        seq = stable = jpeg_count = valid_count = 0
        phases = [0, 0, 0]
        boxes_seen = [0, 0, 0]
        reasons = Counter()
        rejected = Counter()
        runs = longest = streak = 0
        last_stamp = 0
        last_at = log_at = 0.0
        fps = 0.0
        skip = 5
        revision = -1
        while not b.quit.is_set():
            with b.cv:
                want_zoom, gen, rev = b.zoom, b.generation, b.revision
            phase = min(2, seq // 30) if check and b.zoom_supported else 0
            if check:
                want_zoom = phase == 1
            if want_zoom != zoom:
                rect = crop_rect(full) if want_zoom else full
                imx.set_inference_roi_abs(rect)
                if rect_tuple(imx.config["roi"]) != rect:
                    raise RuntimeError("Драйвер не применил область IMX")
                zoom = want_zoom
                skip = 12
                tracker = Tracker()
            if revision != rev:
                revision = rev
                tracker = Tracker()
            req = camera.capture_request()
            try:
                at = CLOCK()
                meta = req.get_metadata()
                image = cv2.cvtColor(req.make_array("main"), cv2.COLOR_RGB2BGR)
                stamp = int(meta.get("SensorTimestamp", 0))
                outputs = (
                    imx.get_outputs(meta, add_batch=True)
                    if "CnnOutputTensor" in meta
                    else None
                )
            finally:
                req.release()
            if image.shape[:2] != (H, W):
                raise RuntimeError(f"Размер превью {image.shape}")
            gap = at - last_at
            if last_at and gap > 0:
                speed = 1 / gap
                fps = 0.86 * fps + 0.14 * speed if fps else speed
            last_at = at
            seq += 1
            fresh = stamp > last_stamp and stamp > 0
            last_stamp = max(last_stamp, stamp)
            # libcamera SensorTimestamp on Linux uses CLOCK_BOOTTIME (ns).
            age = (sensor_clock_ns() - stamp) / 1e9 if stamp else 999.0
            roi = (
                map_rect(crop_rect(full), rect_tuple(meta.get("ScalerCrop", full)))
                if zoom
                else (0, 0, W, H)
            )
            boxes, n, note = decode(outputs, size, roi, yx, image)
            boxes = deduplicate(boxes)
            if not fresh or age > STALE or age < -0.05:
                note = "STALE"
            elif skip:
                note = "WARMUP"
            skip = max(0, skip - 1)
            valid = note not in ("WARMUP", "STALE", "NO TENSOR")
            if not valid or gap > 0.22:
                tracker = Tracker()
            pick = tracker.step(boxes, at) if valid else None
            stable_now = valid and tracker.trusted
            stable += int(stable_now)
            reasons[note] += 1
            if valid:
                rejected.update(bx.why for bx in boxes if bx.why)
            if stable_now and not streak:
                runs += 1
            streak = streak + 1 if stable_now else 0
            longest = max(longest, streak)
            valid_count += int(valid)
            phases[phase] += int(valid)
            boxes_seen[phase] += int(valid and bool(boxes))
            center = tracker.smooth.center if valid and tracker.trusted else None
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if not ok:
                raise RuntimeError("JPEG encoder failed")
            jpeg_count += 1
            info = {
                "seq": seq,
                "rev": rev,
                "track": tracker.overlay(at),
                "visible": tracker.visible,
                "trusted": tracker.trusted,
                "gen": gen,
                "fps": round(fps, 1),
                "note": note,
                "n": n,
                "box": [x.wire() for x in boxes],
                "pick": pick,
                "hits": tracker.hits,
                "stats": [stable, valid_count, runs, longest],
                "lock": stable_now,
                "roi": roi,
                "ms": round(age * 1000),
                "size": size,
                "peak": round(boxes[0].score, 3) if boxes else 0,
            }
            # No reuse of stale detections or mixing data between frame requests.
            b.publish(Frame(seq, at - max(0, age), jpeg.tobytes(), info, center, valid))
            if at - log_at >= 2:
                print(
                    f"[FRAME] {seq} {fps:.1f}fps {note} raw={n} class0={len(boxes)} "
                    f"peak={info['peak']:.3f} locked={stable_now} age={info['ms']}ms mode={b.stage} writes={b.writes} angles={b.angles[:3]}",
                    flush=True,
                )
                log_at = at
            if check and seq >= 90:
                print(
                    f"[CHECK] frames={seq} valid={valid_count} jpeg={jpeg_count} "
                    f"confirmed={stable} servos=disabled full/zoom/back={phases} boxes={boxes_seen} "
                    f"runs={runs} longest={longest} frames_by_reason={dict(reasons)} rejected_boxes={dict(rejected)}",
                    flush=True,
                )
                if not check_coverage(phases, b.zoom_supported):
                    raise RuntimeError(
                        "Недостаточно свежих кадров IMX500 в одной из фаз"
                    )
                b.quit.set()
    finally:
        try:
            if started:
                if zoom and full:
                    imx.set_inference_roi_abs(full)
                camera.stop()
        finally:
            camera.close()


def demo_worker(b):
    tracker = Tracker()
    k = 0
    while not b.quit.wait(0.05):
        k += 1
        at = CLOCK()
        boxes = [
            Box(
                round(285 + 136 * math.sin(k / 38)),
                round(174 + 55 * math.cos(k / 29)),
                57,
                123,
                0.89,
            ),
            Box(525, 195, 42, 99, 0.71),
            Box(76, 236, 29, 59, 0.41),
        ]
        pick = tracker.step(boxes, at)
        ok = pick is not None and tracker.locked
        info = {
            "seq": k,
            "track": tracker.overlay(at),
            "visible": tracker.visible,
            "trusted": tracker.trusted,
            "gen": 0,
            "fps": 20.0,
            "note": "BOX",
            "n": 3,
            "box": [x.wire() for x in boxes],
            "pick": pick,
            "hits": tracker.hits,
            "lock": ok,
            "roi": (0, 0, W, H),
            "size": (320, 320),
            "ms": 0,
            "peak": 0.89,
        }
        b.publish(
            Frame(
                k,
                at,
                b"",
                info,
                tracker.smooth.center if tracker.trusted else None,
                True,
            )
        )


def worker(b, opts):
    try:
        if b.demo:
            demo_worker(b)
        else:
            camera_worker(b, opts.yxyx, opts.check)
    except Exception as error:  # noqa: BLE001 - fail closed at device boundary
        b.fail(str(error) or repr(error))
        if opts.check:
            b.quit.set()


def make_handler(b):
    class Handler(BaseHTTPRequestHandler):
        disable_nagle_algorithm = True
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def handle(self):
            try:
                super().handle()
            except (ConnectionError, TimeoutError):
                # A browser can drop a persistent HTTP connection on tab close.
                self.close_connection = True

        def setup(self):
            super().setup()
            self.connection.settimeout(3)

        def reply(self, body, mime="application/json", status=200):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode("utf8")
            self.send_response(status)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                "img-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            host = self.headers.get("Host", "").lower()
            return host.split(":")[0] in ("127.0.0.1", "localhost") or host.startswith(
                "[::1]:"
            )

        def stream(self):
            # One response per tab. The producer never waits for a slow client.
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
            self.connection.settimeout(1.25)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store, no-transform")
            self.end_headers()
            seq = -1
            while not b.quit.is_set():
                with b.cv:
                    b.cv.wait_for(
                        lambda previous=seq: (
                            b.quit.is_set() or (b.frame and b.frame.num != previous)
                        ),
                        timeout=0.50,
                    )
                    if b.quit.is_set():
                        break
                    state = b.state(CLOCK())
                    frame = b.frame
                    info = {}
                    jpeg = b""
                    if frame and frame.num != seq:
                        seq = frame.num
                        if not state["error"]:
                            info = frame.info
                            jpeg = frame.jpeg
                line = json.dumps(
                    dict(**info, state=state), separators=(",", ":")
                ).encode()
                payload = line + b"\n" + jpeg
                record = len(payload).to_bytes(4, "big") + payload
                self.wfile.write(f"{len(record):X}\r\n".encode() + record + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")

        def do_GET(self):
            try:
                if not self.local():
                    return self.reply({}, status=403)
                if self.path == "/":
                    html = PAGE.replace("__TOKEN__", b.token)
                    return self.reply(html.encode(), "text/html; charset=utf-8")
                if self.path == "/stream":
                    return self.stream()
                if self.path == "/status":
                    return self.reply(b.state(CLOCK()))
                if self.path.startswith("/frame?after="):
                    requested = int(self.path.split("=")[-1])
                    with b.cv:
                        b.cv.wait_for(
                            lambda: (
                                b.quit.is_set()
                                or b.fatal
                                or (b.frame and b.frame.num != requested)
                            ),
                            timeout=0.55,
                        )
                        f = b.frame
                        state = b.state(CLOCK())
                        if not f or f.num == requested or b.fatal:
                            # Force the client to request a new frame, even on error.
                            info = {}
                            jpeg = b""
                        else:
                            info = f.info
                            jpeg = f.jpeg
                    header = json.dumps(
                        dict(**info, state=state), separators=(",", ":")
                    ).encode()
                    return self.reply(header + b"\n" + jpeg, "application/octet-stream")
                self.reply({}, status=404)
            except (OSError, ValueError):
                self.close_connection = True

        def do_POST(self):
            try:
                self.close_connection = True
                if (
                    self.path != "/control"
                    or not self.local()
                    or self.headers.get("Origin")
                    != "http://" + self.headers.get("Host", "")
                    or not secrets.compare_digest(
                        self.headers.get("X-Bench", ""), b.token
                    )
                ):
                    return self.reply({}, status=403)
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 1024:
                    return self.reply({}, status=400)
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    return self.reply({}, status=400)
                error = b.action(data, CLOCK())
                if error:
                    print(f"[REJECT] {str(data.get('op'))[:12]!r} {error}", flush=True)
                return self.reply({"error": error}, status=409 if error else 200)
            except (ValueError, TypeError):
                self.reply({}, status=400)
            except OSError:
                self.close_connection = True

    return Handler


PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PiCar · Оптический стенд</title>
<style>
:root{color-scheme:dark;--bg:#090e16;--edge:#243041;--fg:#f0f5fa;--sub:#93a5bb;--ice:#7cddff;--hot:#67f5c6;--amber:#ffca7a;--red:#ff948a;--mono:ui-monospace,'SF Mono',Menlo,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}
main{width:min(1350px,96%,calc(133.33vh + 160px));min-width:min(96%,950px);margin:auto;padding:19px 0}
header,.row,.strip,.brand,.tag,.values,.actions{display:flex;align-items:center;justify-content:space-between;gap:10px}
header{padding:1px 0 18px}.brand{font-size:18px;font-weight:680;letter-spacing:-.45px}.brand b{font-weight:500;color:var(--sub);font-size:15px;padding-left:14px;border-left:1px solid var(--edge)}
.tag{font:600 12px var(--mono);color:var(--sub);gap:8px}.tag:before{content:'';width:7px;height:7px;background:currentColor;border-radius:50%}
.layout{display:grid;grid-template-columns:minmax(0,1fr) 338px;gap:16px;align-items:start}
.panel{background:#101824;border:1px solid var(--edge);border-radius:16px;overflow:hidden}
.strip{padding:12px 15px;font:12px var(--mono);color:var(--sub);flex-wrap:wrap}
.strip strong{color:var(--fg);font-weight:550}.legend{display:flex;gap:15px;flex-wrap:wrap;font:12px -apple-system,sans-serif}
.legend i{display:inline-block;border:1.5px solid currentColor;border-radius:2px;width:10px;height:10px;margin-right:5px}
.img{position:relative;background:#080e16}canvas{display:block;width:100%;height:auto;aspect-ratio:4/3}
#mask{position:absolute;inset:0;display:grid;place-items:center;background:#080e16d9;padding:12%;text-align:center;line-height:1.65;color:#c3d6ea}
#mask[hidden]{display:none}
h2{font-size:12px;letter-spacing:1.35px;color:var(--sub);text-transform:uppercase;font-weight:600;margin:0}
section{padding:17px 18px}section+section{border-top:1px solid var(--edge)}
#phase{font-size:23px;font-weight:600;letter-spacing:-.65px;margin:12px 0 7px;color:var(--ice)}
#note,#extra,small,.quiet{font-size:12px;line-height:1.5;color:var(--sub)}
#note{min-height:36px}.mono,output{font:13px var(--mono);font-variant-numeric:tabular-nums}
#count{font:12px var(--mono);color:var(--ice)}
.values{margin-top:15px;gap:4px}.values>div{flex:1}.values output{display:block;font-size:17px;margin-top:6px;white-space:nowrap}
.axis{display:grid;grid-template-columns:1fr 79px 79px;gap:12px 8px;align-items:center;margin:14px 0}
.axis>*:not(:nth-child(3n+1)){text-align:right}
.axis span{font:14px var(--mono);color:var(--ice)}
.axis em{color:var(--sub);font:10px var(--mono);margin-right:5px}
button{border:1px solid var(--edge);background:#182434;color:var(--fg);cursor:pointer;padding:10px 13px;border-radius:9px;font:600 13px -apple-system,sans-serif;transition:background .15s}
button:hover:not(:disabled){filter:brightness(1.14)}button:disabled{opacity:.43;cursor:default}
#go{background:var(--hot);color:#04261e;flex:1}#stop{color:var(--red);border-color:#6a4148;background:#311e29}
#zoom[aria-pressed=true]{color:var(--ice);border-color:var(--ice)}
#msg{font-size:13px;line-height:1.45;margin:11px 0;overflow-wrap:anywhere;min-height:19px}
.good{color:var(--hot)}.warn{color:var(--amber)}.blue{color:var(--ice)}.red{color:var(--red)}
.actions{margin-top:12px}.actions button{height:44px}
#objects{margin-top:9px;max-height:120px;overflow:auto}.data{display:grid;grid-template-columns:40px 61px 1fr 1fr;gap:4px;font:12px var(--mono);padding:7px 0;border-bottom:1px solid #202b3a}
.data:last-child{border:0}.data :last-child{text-align:right}
footer{padding:13px 2px;display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
@media(max-width:940px){.layout{grid-template-columns:1fr}main{width:min(96%,720px);min-width:0}.brand b{display:none}section{padding:15px}.layout{gap:12px}header{padding:0 3px 14px}#note{min-height:18px}}
@media(max-width:500px){.brand{font-size:16px}.tag{font-size:11px}.legend{gap:9px;font-size:11px}.strip{padding:10px}.layout{display:flex;flex-direction:column}.panel{width:100%}}
#motion{position:absolute;top:9px;right:10px;background:#07111de8;color:var(--amber);font:600 11px var(--mono);padding:7px 10px;border-radius:6px;pointer-events:none}
#motion.active{color:var(--hot);box-shadow:inset 0 0 0 1px #67f5c66b}
#motion.alarm{color:var(--red)}
.switch{display:flex;align-items:center;gap:6px;cursor:pointer;color:var(--fg);font-size:13px;padding:4px 0}
.switch input{accent-color:var(--hot);width:16px;height:16px;margin:0}
#details{font:11px var(--mono);color:var(--sub);min-height:17px}
#rawlabel{font-size:12px;color:var(--sub)}
#msg{min-height:24px;margin:8px 0 2px}
#timer{font-size:12px}.axis{margin:9px 0;gap:7px}.axis #a3{font-size:12px;color:var(--amber)}
#objects{max-height:92px}section{padding:13px 16px}
#go:disabled{opacity:.65}#stop{min-width:76px}
@media(max-width:940px){.panel:first-child{position:sticky;top:0;z-index:1}.img canvas{max-height:48vh;object-fit:contain}.panel:first-child>.strip:last-child{display:none}}
</style></head>
<body><main>
<header><div class="brand"><svg width="30" height="30" viewBox="0 0 32 32" fill="none" stroke="#67f5c6" stroke-width="2.4" stroke-linecap="round"><path d="M4 11V5h7M21 5h7v6M28 21v6h-7M11 27H4v-6"/><circle cx="16" cy="16" r="6"/><circle cx="16" cy="16" r="1"/></svg> PiCar X <b>Оптический стенд · 2.1</b></div>
<div class="tag" id="live">ПОДКЛЮЧЕНИЕ</div></header>
<div class="layout"><div class="panel">
<div class="strip"><strong id="sensor">IMX500 · 640 × 480</strong><span id="fps">· FPS</span><span id="num"># ·</span></div>
<div class="img"><span id="motion">ПРОСМОТР · СЕРВЫ ВЫКЛ</span><canvas id="screen" width="1280" height="960"></canvas><div id="mask">Загружается модель IMX500. Первый кадр может занять несколько минут.</div></div>
<div class="strip"><div class="legend"><span class="good"><i></i>Выбран</span><span class="blue"><i></i>Кандидат</span><span class="warn"><i></i>Пауза / фильтр</span></div><span id="pixels">XY · px</span></div>
</div>
<aside class="panel">
<section><div class="row"><h2>Распознавание</h2><span id="count">Класс 0</span></div>
<div id="phase">Ожидание</div><div id="note">Жду данные камеры</div>
<div class="values"><div><small>Пик модели</small><output id="peak">·</output></div><div><small>Серия</small><output id="hits">·</output></div><div><small>Сенсор</small><output id="age">·</output></div></div>
</section>
<section><div class="row"><h2>Приводы</h2><span class="mono" id="timer">PWM · OFF</span></div>
<div class="axis"><small>Команды</small><small>Поворот</small><small>Наклон</small>
<div>Камера</div><span id="a0">·</span><span id="a1">·</span>
<div>Пушка</div><span id="a2">·</span><span id="a3">P3 выкл.</span></div>
<label class="switch"><input type="checkbox" id="pan">Также поворачивать пушку · P2</label>
<div class="actions"><button id="go" disabled>Запустить сервы</button><button id="stop">Стоп</button></div>
<div id="msg" aria-live="polite">Только видео до включения слежения</div>
<div id="details"></div><small>В демо работают виртуальные приводы. Пробел останавливает их. На Pi доступен только просмотр.</small></section>
<section><div class="row"><h2>Область сети</h2><button id="zoom" disabled aria-pressed="false">Увеличить центр</button></div>
<div id="extra">Полный кадр · XYXY</div>
<label id="rawlabel" class="switch"><input type="checkbox" id="raw">Показать все рамки</label><div id="objects"></div></section>
</aside></div>
<footer class="quiet"><span>Гусеницы и спуск не управляются · Углы без обратной связи</span><span class="mono" id="mode">P1 / P0 · P2 по выбору</span></footer>
</main>
<script>
'use strict';
const $=id=>document.getElementById(id), ctx=$('screen').getContext('2d'), key='__TOKEN__';
const client=Array.from(crypto.getRandomValues(new Uint32Array(4))).join('-');
const txt=(k,v)=>{$(k).textContent=v}, pct=n=>(n*100).toFixed(1)+'%', sign=n=>(n>0?'+':'')+n;
const mint='#67f5c6', ice='#7cddff', gold='#ffca7a';
const hints={WIDE:'Рамка слишком широкая. Возможен захват руки или фона.',DETAIL:'Мало резких границ внутри рамки. Проверь свет и смаз.',CORNER:'Рамка обрезана с двух сторон. Покажи фигурку целиком в кадре.',EMPTY:'Сеть не выдала рамок. Попробуй приблизить фигурку или увеличить центр.',WEAK:'Есть слабые рамки. Жду 5 совпадений за 7 кадров, из них 2 от 48%.',SMALL:'Малая рамка. Попробуй увеличить центр.',SHAPE:'Геометрия не подходит для фигурки.',GEOMETRY:'Координаты вне кадра или перепутан порядок осей.',WARMUP:'Стабилизация после включения или смены области.',STALE:'Кадр устарел. Движение заблокировано.','NO TENSOR':'От камеры нет тензора IMX500.','OTHER CLASS':'Сеть вернула другой класс.',BOX:'Идёт подтверждение по соседним кадрам.'};
let viewFps=0, fpsTime=0, drawnCount=0, seenRev=-1, startedRev=-1, seq=0, last=0, latest={}, mine=false, busy=false, beat=0, waiting=false, actionId=0, notice='', until=0;
function tell(t){notice=t;until=Date.now()+3000;txt('msg',t)}
async function command(op,keepalive=false,reason="user"){
  const reply=await fetch('/control',{method:'POST',keepalive,signal:AbortSignal.timeout(1100),headers:{'Content-Type':'application/json','X-Bench':key},body:JSON.stringify({op,seq,rev:latest.rev,client,reason,pan:!!$("pan").checked})});
  if(!reply.ok){const data=await reply.json();throw Error(data.error||'Обнови страницу')}
  await reply.json()
}
function stop(force=false,reason="user"){
  const send=force||mine||busy; if(!send)return; ++actionId;mine=false;busy=false;
  until=0;txt('msg','Останавливаю…');
  command('stop',true,reason).catch(()=>tell('Нет связи. Проверь питание серв.'));
}
$('stop').onclick=()=>stop(true);
$('go').onclick=async()=>{
  const id=++actionId;startedRev=latest.rev;busy=true;$('go').disabled=true;tell('Запрашиваю запуск…');
  try{await command('start'); if(id!==actionId||document.hidden){stop(true);return}mine=true;beat=performance.now();until=0}
  catch(e){if(id===actionId){if(e.name!=='Error')stop(true,'lease');tell(e.message)}}finally{if(id===actionId)busy=false}
};
$('zoom').onclick=async()=>{try{$('zoom').disabled=true;await command('zoom')}catch(e){tell(e.message)}};
window.addEventListener('keydown',e=>{if(e.code==='Space'||e.key==='Escape'){e.preventDefault();stop(true)}});
window.addEventListener('pagehide',()=>stop(false,'hidden'));
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop(false,'hidden')});
function line(x,y,u,v,c,width=1){
  ctx.beginPath();ctx.strokeStyle=c;ctx.lineWidth=width;ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.stroke()
}
function label(x,y,text,c){
  ctx.font='bold 11px monospace';const w=ctx.measureText(text).width+10;
  x=Math.min(639-w,Math.max(1,x));y=Math.min(462,Math.max(1,y));
  ctx.fillStyle='#07111ded';ctx.fillRect(x,y,w,17);ctx.fillStyle=c;ctx.fillText(text,x+5,y+12)
}
function draw(a,img){
  ctx.setTransform(2,0,0,2,0,0);
  if(img){ctx.drawImage(img,0,0,640,480);if(img.close)img.close()}
  else{
    ctx.fillStyle='#162333';ctx.fillRect(0,0,640,480);
    for(let x=0;x<640;x+=40)line(x,0,x,480,'#1e3146');
    for(let y=0;y<480;y+=40)line(0,y,640,y,'#1e3146');
    a.box.forEach(([x,y,w,h])=>{ctx.fillStyle='#7490a5';ctx.fillRect(x+5,y+5,w-10,h-10)});
    label(12,12,'DEMO / SIMULATION',gold)
  }
  const [rx,ry,rw,rh]=a.roi;
  if(rw<638||rh<478){
    ctx.save();ctx.setLineDash([5,4]);ctx.strokeStyle='#c4b7ff';ctx.lineWidth=1.3;ctx.strokeRect(rx,ry,rw,rh);ctx.restore();
    label(rx,ry-18,'IMX ROI','#d0c3ff')
  }
  for(const d of [-1,1]){
    for(const [c,t] of [['#0b1826ad',3],['#f7fcff',1]]){
      line(320+5*d,240,320+17*d,240,c,t);line(320,240+5*d,320,240+17*d,c,t)
    }
    for(let x=32;x<315;x+=32)line(320+x*d,237,320+x*d,243,'#ffffff7a');
    for(let y=32;y<235;y+=32)line(317,240+y*d,323,240+y*d,'#ffffff7a')
  }
  ctx.fillStyle='#fff';ctx.fillRect(319,239,2,2);
  if(a.track && (!a.lock || !a.trusted)){
    const [u,v,w,h]=a.track;ctx.save();ctx.setLineDash([5,4]);ctx.strokeStyle=gold;ctx.lineWidth=1.5;
    ctx.strokeRect(u,v,w,h);label(u,v-19,'HOLD',gold);ctx.restore()
  }
  const labels=[];
  const order=a.box.map((_,i)=>i).sort((i,j)=>(i===a.pick?-1:j===a.pick?1:i-j));
  for(const i of order){
    const orig=a.box[i], chosen=i===a.pick&&a.lock&&a.trusted;
    if(!$('raw').checked&&!chosen&&!a.visible.includes(i))continue;
    const [x,y,w,h]=chosen&&a.track?a.track:orig,s=orig[4],why=orig[5],c=chosen?mint:why||s<.48?gold:ice;
    const u=x+w/2,v=y+h/2;
    ctx.strokeStyle='#09111dda';ctx.lineWidth=2.8;ctx.strokeRect(x,y,w,h);
    ctx.strokeStyle=c;ctx.lineWidth=1.2;ctx.strokeRect(x,y,w,h);
    const len=Math.min(12,w/3,h/4);
    for(const dx of [1,-1])for(const dy of [1,-1]){
      const px=dx>0?x:x+w,py=dy>0?y:y+h;
      line(px,py,px+dx*len,py,c,2.6);line(px,py,px,py+dy*len,c,2.6)
    }
    if(chosen){ctx.save();ctx.setLineDash([3,4]);line(320,240,u,v,c);ctx.restore()}
    ctx.fillStyle=c;ctx.beginPath();ctx.arc(u,v,chosen?3:1.8,0,2*Math.PI);ctx.fill();
    let tx=Math.max(0,Math.min(x,525)),ty=y<21?y+h+3:y-20;
    for(let j=0;j<8&&labels.some(([a,b])=>Math.abs(tx-a)<116&&Math.abs(ty-b)<18);j++)ty+=ty<380?19:-19;
    labels.push([tx,ty]);label(tx,ty,'ST '+String(i+1).padStart(2,'0')+'  '+pct(s),c)
  }
}
function show(a){
  const b=a.state;latest=b;
  if(b.rev!==seenRev){
    seenRev=b.rev;
    if(b.on&&mine)$('pan').checked=b.pan;
  }
  $('pan').disabled=busy||b.on||b.view||b.stage!=='off';
  const running=b.on&&b.stage==='follow';
  $('motion').className=b.error?'alarm':running?'active':'';
  txt('motion',b.error?'ОШИБКА':b.on?(running?(b.pan?'КАМЕРА + P2':'КАМЕРА'):'ЦЕНТРИРОВАНИЕ'):b.stage==='off'?'ПРОСМОТР · СЕРВЫ ВЫКЛ':'ОСТАНОВКА');
  txt('details','Команд '+b.writes+(b.on?'  ·  Отставание '+b.lag+' кадр.':'  ·  Наклон пушки заблокирован'));
  const fresh=a.seq && !b.error && !b.stale;
  $('mask').hidden=!!fresh;
  if(!fresh)txt('mask',b.error||(!seq?'Загрузка IMX500. Первый кадр может занять несколько минут.':'Нет свежего кадра · слежение выключено'));
  txt('live',b.error?'ОШИБКА':!fresh?'ОЖИДАНИЕ':b.demo?'СИМУЛЯЦИЯ':'В ЭФИРЕ');
  $('live').className='tag '+(fresh&&!b.demo?'good':'warn');
  $('go').disabled=!!(busy||mine||b.on||!fresh||b.why||b.stage!=='off'||b.view);
  $('go').textContent=b.view?'Только просмотр':b.on?'Сервы включены':busy?'Запуск…':$('pan').checked?'Пуск камеры + P2':'Запустить камеру';
  $('zoom').disabled=b.on||!b.canZoom||!fresh||b.stage!=='off';
  $('zoom').setAttribute('aria-pressed',String(b.zoom));
  txt('zoom',b.zoom?'Вернуть весь кадр':'Увеличить центр');
  txt('timer',b.on?b.left+' с':b.stage==='off'?'PWM · OFF':'Остановка');
  txt('msg',b.error||(Date.now()<until?notice:b.why||(b.on?b.detail:b.previous||'Просмотр. Запуск приводов кнопкой выше.')));
  $('msg').className=b.error?'red':b.on?'good':'quiet';
  b.angles.slice(0,3).forEach((v,i)=>txt('a'+i,v===null?'·':sign(v.toFixed(1))+'°'));
  if(!fresh){
    txt('phase','Ожидание');txt('note',b.error||'Нет текущих данных');txt('pixels','XY · px');txt('count','Класс 0');
    for(const id of ['age','peak','hits','fps','num'])txt(id,'·');
    $('objects').replaceChildren();return
  }
  txt('fps','Pi '+a.fps.toFixed(1)+' · Экран '+(viewFps?viewFps.toFixed(1):'·')+' FPS');txt('num','# '+String(a.seq).padStart(6,'0'));
  txt('age',a.ms+' мс');txt('sensor',(b.demo?'DEMO':'IMX500')+' · 640 × 480');
  txt('peak',a.box.length?pct(a.peak):'·');txt('hits',a.hits+' / 5');txt('count',a.box.length+' шт. · класс 0');
  txt('extra',(b.zoom?'Центр':'Весь кадр')+' · '+a.size.join(' × ')+' · '+a.note+' · n='+a.n+(a.stats?' · Подтверждено '+a.stats[0]+'/'+a.stats[1]+' · Лучшая серия '+a.stats[3]:''));
  txt('phase',a.trusted?'Фигурка найдена':a.track?'Пауза · слабый сигнал':a.pick!==null?'Проверяю рамку':a.note==='CORNER'?'Край кадра':a.note==='WIDE'?'Широкая рамка':a.note==='DETAIL'?'Мало деталей':a.box.length?'Есть кандидаты':'Нет фигурки');
  $('phase').style.color=a.trusted?mint:a.track?gold:ice;
  const z=a.pick!==null?a.box[a.pick]:null;
  if(z){
    let [x,y,w,h]=a.track||z,u=Math.round(x+w/2),v=Math.round(y+h/2);
    txt('pixels','X '+u+'   Y '+v+' px');
    txt('note','ST '+String(a.pick+1).padStart(2,'0')+' · '+pct(z[4])+' · '+w+' × '+h+' px · ΔX '+sign(u-320)+'  ΔY '+sign(v-240))
  }else{txt('pixels','XY · px');txt('note',hints[a.note]||a.note)}
  const list=$('objects');list.replaceChildren();
  a.box.forEach(([x,y,w,h,s,why],i)=>{
    const chosen=i===a.pick&&a.lock&&a.trusted;
    if(!$('raw').checked&&!chosen&&!a.visible.includes(i))return;
    const item=document.createElement('div');
    item.className='data '+(chosen?'good':why||s<.48?'warn':'blue');
    for(const val of ['ST '+String(i+1).padStart(2,'0'),pct(s),w+'×'+h,chosen?'ВЫБРАН':why||(s<.48?'WEAK':'BOX')]){
      const sp=document.createElement('span');sp.textContent=val;item.append(sp)
    }list.append(item)
  })
}
function pause(t){return new Promise(resolve=>setTimeout(resolve,t))}
let pending=null, rendering=false, connection=0, pipe=null, received=0;
const decoder=new TextDecoder();
function offline(message){
  stop(false,'lost');pending=null;connection++;last=0;viewFps=0;fpsTime=0;
  $('mask').hidden=false;txt('mask','Нет связи с видеопотоком · '+message);
  $('go').disabled=true;$('zoom').disabled=true;txt('live','НЕТ СВЯЗИ');$('live').className='tag warn';
  txt('motion','НЕТ ВИДЕО');$('motion').className='alarm';
  txt('timer','Нет связи');txt('phase','Пауза');txt('note','Жду свежий кадр');
  $('objects').replaceChildren();
  if(pipe)pipe.abort()
}
async function render(){
  if(rendering)return;
  rendering=true;
  try{
    while(pending){
      const {data,id}=pending;pending=null;
      const cut=data.indexOf(10);
      if(cut<1)throw Error('Формат пакета');
      const a=JSON.parse(decoder.decode(data.subarray(0,cut)));
      if(id!==connection)continue;
      if(mine && !a.state.on && a.state.rev>startedRev)mine=false;
      if(!a.seq||a.state.stale||a.state.error){
        if(mine||busy)stop(false,'lost');
        show(a);continue
      }
      let img=null;
      if(!a.state.demo){
        const blob=new Blob([data.subarray(cut+1)],{type:'image/jpeg'});
        if(window.createImageBitmap)img=await createImageBitmap(blob);
        else{img=new Image();const url=URL.createObjectURL(blob);
          try{img.src=url;await img.decode()}finally{URL.revokeObjectURL(url)}}
      }
      if(id!==connection){if(img&&img.close)img.close();continue}
      draw(a,img);seq=a.seq;last=performance.now();
      if(!fpsTime){fpsTime=last;drawnCount=0}
      ++drawnCount;
      if(last-fpsTime>=1000){viewFps=(drawnCount-1)*1000/(last-fpsTime);fpsTime=last;drawnCount=1}
      show(a);
      if(mine && a.state.on && !waiting && !document.hidden && last-beat>190){
        waiting=true;beat=last;
        const op=actionId;
        command('beat').catch(e=>{
          if(op===actionId){stop(false,'lease');tell(e.message)}
        }).finally(()=>waiting=false)
      }
    }
  }catch(e){offline(e.message)}
  finally{rendering=false}
}
function enqueue(data,id){
  if(id!==connection)return;
  received=performance.now();pending={data,id};render()
}
async function stream(id,signal){
  const resp=await fetch('/stream',{cache:'no-store',signal});
  if(!resp.ok||!resp.body||!resp.body.getReader)throw Error('Поток недоступен');
  const reader=resp.body.getReader();
  // HTTP chunks can split even the four-byte length, or contain several records.
  let rest=new Uint8Array(0);
  try{
    while(id===connection){
      const {value,done}=await reader.read();
      if(done)throw Error('Поток закрыт');
      let bytes=value;
      if(rest.length){
        bytes=new Uint8Array(rest.length+value.length);
        bytes.set(rest);bytes.set(value,rest.length)
      }
      let offset=0, newest=null;
      while(bytes.length-offset>=4){
        const size=new DataView(bytes.buffer,bytes.byteOffset+offset,4).getUint32(0);
        if(!size||size>4194304)throw Error('Размер пакета');
        if(bytes.length-offset<4+size)break;
        offset+=4;newest=bytes.subarray(offset,offset+size);offset+=size
      }
      rest=bytes.subarray(offset);
      if(newest)enqueue(newest,id)
    }
  }finally{await reader.cancel().catch(()=>{})}
}
async function frames(){
  let failures=0;
  for(;;){
    const id=++connection;
    pipe=new AbortController();received=performance.now();
    const first=received;
    try{
      if(failures<2)await stream(id,pipe.signal);
      else{
        // Long polling for browsers and SSH proxies that buffer streaming output.
        let after=0;
        while(id===connection){
          const resp=await fetch('/frame?after='+after,{cache:'no-store',signal:pipe.signal});
          if(!resp.ok)throw Error('HTTP '+resp.status);
          const data=new Uint8Array(await resp.arrayBuffer());
          const info=JSON.parse(decoder.decode(data.subarray(0,data.indexOf(10))));
          if(info.seq)after=info.seq;
          enqueue(data,id);
          if(info.state.error)await pause(800)
        }
      }
    }catch(e){
      failures=received-first>3000?1:failures+1;
      if(id===connection)offline(e.message);
      await pause(450)
    }
  }
}
setInterval(()=>{
  const now=performance.now();
  if(last&&now-last>850){stop(false,'lost');$('go').disabled=true;$('mask').hidden=false;
    if(!latest.error)txt('mask','Нет свежего видео. Слежение остановлено.')}
  if(pipe&&!pipe.signal.aborted&&now-received>2200)offline('Тайм-аут')
},200);
frames()
</script></body></html>"""


def start_thread(fn, *args):
    thread = threading.Thread(target=fn, args=args, daemon=True)
    thread.start()
    return thread


def run_local(opts):
    b = Bench(view=not opts.demo, demo=opts.demo)
    print("[BENCH 2.1] P3 excluded", flush=True)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: b.quit.set())
    control = Control(b, FakeServo if b.demo else None)
    web = None
    if not opts.check:
        web = ThreadingHTTPServer(("127.0.0.1", opts.port), make_handler(b))
        start_thread(web.serve_forever, 0.1)
        print(f"[BENCH] http://127.0.0.1:{web.server_port}/", flush=True)
        print(
            "[MODE]",
            "DEMO"
            if b.demo
            else "VIEW ONLY"
            if b.view
            else "PREVIEW / click to start camera / P3 excluded. Disconnect P3 and trigger with power off first.",
            flush=True,
        )
    if not b.view and not b.demo:
        start_thread(watch_power, b)
    camera = start_thread(worker, b, opts)
    started = CLOCK()
    try:
        while not b.quit.wait(0.012):
            now = CLOCK()
            if not b.fatal and (
                now - (b.frame.at if b.frame else started) > (5 if b.frame else 300)
            ):
                b.fail("Тайм-аут камеры")
            try:
                control.tick(now)
            except Exception as error:  # noqa: BLE001 - fail closed at device boundary
                b.fail(f"Сервы: {error}")
                control.release()
            if b.fatal and opts.check:
                break
    finally:
        b.quit.set()
        b.stop("Завершение")
        try:
            control.release()
        finally:
            if web is not None:
                web.shutdown()
                web.server_close()
            camera.join(4)
            if camera.is_alive():
                print("[STOP] Камера не ответила за 4 с", flush=True)
    return int(bool(b.fatal or camera.is_alive()))


def mac_launcher(opts):
    """Start our remote script without root. Open the browser only after our server binds."""
    import webbrowser

    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", opts.port))
        except OSError:
            probe.bind(("127.0.0.1", 0))
        local = probe.getsockname()[1]
    remote = ["python3", "-u", REMOTE, "--port", str(opts.port)]
    for attr in ("view_only", "yxyx", "check"):
        if getattr(opts, attr):
            remote.append("--" + attr.replace("_", "-"))
    tunnel = [] if opts.check else ["-L", f"127.0.0.1:{local}:127.0.0.1:{opts.port}"]
    args = [
        "/usr/bin/ssh",
        "-tt",
        "-o",
        "ConnectTimeout=12",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=8",
        "-o",
        "ServerAliveCountMax=2",
        *tunnel,
        "picar",
        *remote,
    ]
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, text=True, errors="replace")
    try:
        opened = False
        for line in proc.stdout:
            if line.startswith("[BENCH] ") and not opened and not opts.check:
                opened = True
                url = f"http://127.0.0.1:{local}/"
                print("[MAC]", url, flush=True)
                try:
                    webbrowser.open_new_tab(url)
                except webbrowser.Error:
                    print("Открой ссылку вручную")
            else:
                print(line, end="", flush=True)
        return proc.wait()
    except KeyboardInterrupt:
        return 130
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def self_test():
    import unittest
    from http.client import HTTPConnection

    import numpy as np

    def tensor(coords, confidence=0.8, category=0, n=1):
        return [
            np.asarray([[coords, [0, 0, 1, 1]]]),
            np.array([[confidence, 0.99]]),
            np.array([[category, 0]]),
            np.array([[n]]),
        ]

    class Tests(unittest.TestCase):
        def setUp(self):
            self.b = Bench(demo=True)
            self.c = Control(self.b, FakeServo)
            self.client = "test-page-123"
            self.frame(0)
            self.box = Box(50, 130, 32, 79, 0.69)

        def frame(self, now, center=(520, 110), valid=True):
            seq = 1 if not self.b.frame else self.b.frame.num + 1
            self.b.publish(
                Frame(
                    seq,
                    now,
                    b"jpeg",
                    {"gen": self.b.generation, "seq": seq},
                    center,
                    valid,
                )
            )

        def act(self, op, now, client=None, pan=False):
            return self.b.action(
                {
                    "op": op,
                    "seq": self.b.frame.num,
                    "rev": self.b.revision,
                    "client": client or self.client,
                    "pan": pan,
                },
                now,
            )

        def active(self, pan=False):
            self.assertFalse(self.act("start", 0, pan=pan))
            for i in range(26):
                at = i * 0.05
                self.frame(at)
                if i % 4 == 0:
                    self.assertFalse(self.act("beat", at))
                self.c.tick(at)
            self.assertEqual(self.b.stage, "follow")

        def test_padding_empty(self):
            self.assertEqual(
                decode(tensor([0, 0, 1, 1], n=0), (320, 320)), ([], 0, "EMPTY")
            )
            self.assertEqual(decode(None, (320, 320))[2], "NO TENSOR")
            self.assertEqual(
                decode(tensor([0, 0, 1, 1], category=1), (320, 320))[2], "OTHER CLASS"
            )

        def test_clipped_corner(self):
            # Actual camera samples: x=0, lower edge at 478..480. Stable even
            # at high scores, but the box centre cannot be trusted.
            t = Tracker()
            for i in range(40):
                x, y, w, h, score = [
                    (0, 260, 136, 220, 0.3789),
                    (0, 258, 138, 220, 0.5312),
                    (0, 255, 138, 223, 0.5),
                    (0, 250, 138, 228, 0.86),
                ][i % 4]
                boxes, n, note = decode(
                    tensor([x / W, y / H, (x + w) / W, (y + h) / H], score), (320, 320)
                )
                self.assertEqual(note, "CORNER")
                self.assertEqual(n, 1)
                self.assertIsNone(t.step(boxes, i * 0.05))
                self.assertFalse(t.trusted)
                self.assertFalse(t.visible)
            # Other corners and inference-window boundaries in zoom mode.
            for bb in [[0, 0, 0.15, 0.34], [0.85, 0.66, 1, 1], [0.85, 0, 1, 0.34]]:
                self.assertEqual(decode(tensor(bb), (320, 320))[2], "CORNER")
                self.assertEqual(
                    decode(tensor(bb), (320, 320), (200, 120, 240, 240))[2], "CORNER"
                )

        def test_clip_during_tracking(self):
            t = Tracker()
            valid = decode(tensor([0, 0.48, 0.20, 0.92]), (320, 320))[0]
            self.assertFalse(valid[0].why)
            for i in range(6):
                t.step(valid, i * 0.05)
            self.assertTrue(t.trusted)
            clipped = decode(tensor([0, 0.53, 0.20, 1]), (320, 320))[0]
            self.assertIsNone(t.step(clipped, 0.30))
            self.assertFalse(t.trusted)
            t.step(valid, 0.35)
            self.assertTrue(t.trusted)

        def test_pixel_and_normalized(self):
            a = decode(tensor([0.25, 0.25, 0.50, 0.75]), (320, 320))
            self.assertEqual(a[0][0].wire()[:4], [160, 120, 160, 240])
            self.assertEqual(a, decode(tensor([80, 80, 160, 240]), (320, 320)))
            self.assertEqual(a, decode(tensor([80, 80, 240, 160]), (320, 320), yx=True))
            self.assertEqual(len(a[0]), 1)

        def test_zoom(self):
            full = (0, 0, 4056, 3040)
            roi = map_rect(crop_rect(full), full)
            a = decode(tensor([0.25, 0.25, 0.75, 0.75]), (320, 320), roi)[0][0]
            self.assertEqual(a.center, (320.0, 240.0))
            self.assertEqual(a.h, 120)
            self.b.zoom_supported = True
            self.assertFalse(self.act("zoom", 0))
            self.assertTrue(self.act("start", 0))

        def test_bad_data(self):
            for coords, n in [([0, 0, 1, 1], 3), ([0, 0.2, math.nan, 0.3], 1)]:
                with self.assertRaises(ValueError):
                    decode(tensor(coords, n=n), (320, 320))
            self.assertEqual(
                decode(tensor([0.35, 0.3, 0.22, 0.46]), (320, 320))[2], "GEOMETRY"
            )

        def test_weak_and_small_never_acquire(self):
            t = Tracker()
            for i in range(25):
                self.assertIsNone(
                    t.step(
                        [Box(40, 60, 30, 45, 0.47), Box(39, 45, 5, 7, 0.9, "SMALL")],
                        i * 0.05,
                    )
                )
            self.assertFalse(t.locked)

        def test_identity_and_lost(self):
            t = Tracker()
            for i in range(NEED):
                self.assertEqual(t.step([self.box], i * 0.05), 0)
                self.assertEqual(t.locked, i + 1 >= NEED)
            other = Box(510, 80, 60, 110, 0.99)
            self.assertEqual(t.step([other, Box(51, 130, 31, 78, 0.38)], 0.26), 1)
            self.assertIsNone(t.step([other], 0.31))
            self.assertIsNone(t.step([], 0.37))
            self.assertEqual(t.step([other], 0.64), 0)
            self.assertFalse(t.locked)

        def test_stuck_one_frame(self):
            self.active()
            pose = self.c.rig.pose
            for i in range(6):
                self.c.tick(1.251 + i * 0.01)
            self.assertEqual(pose, self.c.rig.pose)
            self.frame(1.32, None)
            self.c.tick(1.32)
            self.assertEqual(pose, self.c.rig.pose)
            self.c.tick(1.8)
            self.assertFalse(self.b.owner)
            self.assertFalse(self.c.rig.axes)

        def test_channels_and_stop(self):
            self.active(True)
            axes = self.c.rig.axes[:]
            self.assertEqual([a.pin for a in axes], list(PINS))
            self.assertLess(axes[0].value, HOME[0])
            self.assertLess(axes[1].value, HOME[1])
            self.assertAlmostEqual(axes[0].value - axes[2].value, 3.5)
            self.assertEqual(PINS, ("P1", "P0", "P2"))
            self.assertIsNone(self.b.angles[3])
            self.assertGreater(self.b.writes, 3)
            self.assertFalse(self.act("stop", 1.26))
            self.c.tick(1.27)
            self.assertTrue(all(a.value is None for a in axes))

        def test_limits(self):
            self.assertEqual(step_pose((0.0, 0.0), (321, 239), 0.08), (0.0, 0.0))
            for xy, target in [((0, 0), (32, -22)), ((640, 480), (-32, 14))]:
                pos = (0.0, 0.0)
                for _ in range(300):
                    new = step_pose(pos, xy, 0.05)
                    self.assertLessEqual(
                        max(abs(a - b) for a, b in zip(pos, new)), 1.21
                    )
                    pos = new
                self.assertEqual(pos, target)

        def test_session_limit(self):
            self.active()
            self.b.beat = self.c.last_seen = SESSION
            self.frame(SESSION)
            self.c.tick(SESSION)
            self.assertFalse(self.c.rig.axes)
            self.assertIn("90", self.b.last_stop)

        def test_closed_tab(self):
            self.active()
            self.assertTrue(self.act("beat", 1.3, "other-page"))
            self.frame(2.5)
            self.c.tick(2.5)
            self.assertFalse(self.c.rig.axes)
            self.assertTrue(self.act("beat", 2.52))

        def test_request_replay(self):
            self.assertFalse(self.act("start", 0))
            self.assertTrue(self.act("beat", 0.02))
            self.assertTrue(self.act("start", 0.04))
            self.assertTrue(self.act("zoom", 0.05))
            self.b.stop("stop")
            self.assertTrue(
                self.b.action(
                    {"op": "start", "client": self.client, "rev": 0, "seq": 1}, 0.06
                )
            )

        def test_faults(self):
            self.b.view = True
            self.assertTrue(self.act("start", 0))
            self.b.view = False
            self.b.demo = False
            self.assertTrue(self.act("start", 0))
            self.b.power_time = 0
            self.b.power = ""
            self.assertFalse(self.act("start", 0))
            self.c.tick(0)
            self.b.power = "fault"
            self.c.tick(0.1)
            self.assertFalse(self.c.rig.axes)
            self.b.power = ""
            self.frame(0.3, valid=False)
            self.assertTrue(self.act("start", 0.3))

        def test_stuck_off(self):
            # No start command, even with 100 valid frames at the edge.
            for i in range(100):
                self.frame(i * 0.05)
                self.c.tick(i * 0.05)
            self.assertFalse(self.c.rig.axes)
            self.assertFalse(self.b.writes)
            self.assertEqual(self.b.stage, "off")

        def test_partial_init(self):
            class Failing(FakeServo):
                def angle(self, v):
                    raise OSError("test")

            with self.assertRaises(OSError):
                self.c.rig.initialize_one(0, Failing)
            self.assertEqual(len(self.c.rig.axes), 1)
            self.c.release()
            self.assertFalse(self.c.rig.axes)

        def test_camera_only(self):
            self.active()
            self.assertEqual([a.pin for a in self.c.rig.axes], ["P1", "P0"])
            self.assertEqual(self.b.angles[2:], [None, None])
            before = self.b.writes
            self.frame(1.3)
            self.b.frame.info["rev"] = self.b.revision - 1
            self.c.tick(1.30)
            self.assertEqual(self.b.writes, before)
            self.frame(1.35)
            self.c.tick(1.35)
            self.assertGreater(self.b.writes, before)

        def test_score_dips(self):
            t = Tracker()

            def box(score):
                return [Box(50, 130, 32, 79, score)]

            for i, s in enumerate((0.65, 0.406, 0.32, 0.7, 0.293, 0.53)):
                t.step(box(s), i * 0.05)
            self.assertTrue(t.trusted)
            for i, score in enumerate((0.27, 0.293)):
                t.step(box(score), 0.30 + i * 0.05)
                self.assertFalse(t.trusted)
                self.assertTrue(t.locked)
            self.assertIsNone(t.step([], 0.40))
            self.assertFalse(t.trusted)
            self.assertTrue(t.overlay(0.40))
            t.step(box(0.406), 0.45)
            self.assertTrue(t.trusted)
            for i in range(10):
                t.step(box(0.36), 0.50 + 0.05 * i)
            self.assertFalse(t.locked)
            self.assertFalse(t.trusted)
            self.assertIsNone(t.overlay(1.0))

        def test_check_coverage(self):
            self.assertTrue(check_coverage([25, 18, 18], True))
            self.assertTrue(check_coverage([85, 0, 0], False))
            self.assertFalse(check_coverage([25, 1, 18], True))
            self.assertFalse(check_coverage([1, 0, 0], False))

        def test_screen_examples(self):
            for w, h, score, want in [
                (154, 154, 0.730, "WIDE"),
                (80, 127, 0.652, "BOX"),
                (98, 206, 0.754, "BOX"),
            ]:
                xy = [0.25, 0.25, 0.25 + w / W, 0.25 + h / H]
                boxes, _, why = decode(tensor(xy, score), (320, 320))
                self.assertEqual(why, want)
                t = Tracker()
                for j in range(15):
                    t.step(boxes, j / 20)
                self.assertEqual(t.trusted, want == "BOX")

        def test_detail_in_object_only(self):
            data = tensor([0.25, 0.25, 0.5, 0.75], 0.99)
            frame = np.random.default_rng(42).integers(
                0, 255, (H, W, 3), dtype=np.uint8
            )
            frame[120:360, 160:320] = np.arange(160, dtype=np.uint8)[None, :, None]
            self.assertEqual(decode(data, (320, 320), image=frame)[2], "DETAIL")
            frame[120:360, 160:320] = np.random.default_rng(5).integers(
                110, 121, (240, 160, 1), dtype=np.uint8
            )
            self.assertEqual(decode(data, (320, 320), image=frame)[2], "DETAIL")
            frame[155:270, 220:237] = 210
            self.assertEqual(decode(data, (320, 320), image=frame)[2], "BOX")

        def test_weak_drift(self):
            t = Tracker()
            for i in range(5):
                t.step([self.box], i / 20)
            self.assertTrue(t.trusted)
            for j in range(1, 6):
                t.step([Box(50 + 12 * j, 130, 32, 79, 0.37)], 0.2 + j / 20)
            self.assertFalse(t.trusted)
            self.assertLessEqual(t.last.x, 80)

        def test_shape_cannot_replace_lock(self):
            t = Tracker()
            for i in range(5):
                t.step([self.box], i / 20)
            new = Box(40, 130, 54, 80, 0.95)
            for j in range(1, 5):
                self.assertIsNone(t.step([new], 0.2 + j / 20))
                self.assertFalse(t.trusted)
            self.assertEqual(t.step([new, self.box], 0.45), 1)

        def test_weak_does_not_pin_unconfirmed(self):
            t = Tracker()
            t.step([self.box], 0)
            for j in range(1, 11):
                t.step([Box(50, 130, 32, 79, 0.38)], j / 20)
            self.assertIsNone(t.last)
            other = Box(450, 100, 50, 90, 0.9)
            self.assertEqual(t.step([other], 0.55), 0)
            self.assertFalse(t.locked)

        def test_outlier_and_duplicates(self):
            t = Tracker()
            a = Box(100, 55, 80, 127, 0.652)
            copy = Box(102, 57, 79, 125, 0.55)
            other = Box(300, 55, 80, 127, 0.73)
            self.assertEqual(deduplicate([copy, other, a]), [other, a])
            for i in range(NEED):
                t.step([a], i * 0.05)
            self.assertTrue(t.trusted)
            self.assertIsNone(t.step([Box(80, 53, 154, 154, 0.73)], 0.25))
            self.assertFalse(t.trusted)
            self.assertEqual(t.overlay(0.25), a.wire())
            self.assertEqual(t.step([a], 0.30), 0)
            self.assertTrue(t.trusted)
            self.assertIsNone(t.step([a], 0.30))
            self.assertFalse(t.trusted)
            self.assertIsNone(t.overlay(0.55))

        def test_hud_suppresses_flashes(self):
            t = Tracker()
            t.step([self.box], 0)
            self.assertFalse(t.visible)
            t.step([self.box], 0.05)
            self.assertEqual(t.visible, [0])
            t.step([Box(400, 130, 40, 90, 0.83), self.box], 0.1)
            self.assertEqual(t.visible, [1])

        def test_noise(self):
            t = Tracker()
            xx = []
            for i in range(40):
                t.step([Box(100 + (-1) ** i * 5, 130, 32, 79, 0.73)], i * 0.05)
                if t.trusted:
                    xx.append(t.smooth.x)
            self.assertGreater(len(xx), 25)
            self.assertLess(max(xx) - min(xx), 6)

        def test_stop_before_start(self):
            self.assertFalse(self.act("stop", 0))
            self.assertTrue(
                self.b.action(
                    {"op": "start", "client": self.client, "seq": 1, "rev": 0}, 0.01
                )
            )
            self.c.tick(0.02)
            self.assertFalse(self.c.rig.axes)

        def test_stream(self):
            with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.b)) as server:
                thread = start_thread(server.serve_forever, 0.02)
                http = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                try:
                    self.frame(CLOCK())
                    http.request("GET", "/stream")
                    response = http.getresponse()
                    self.assertEqual(response.status, 200)
                    for k in range(2, 5):
                        if k > 2:
                            self.frame(CLOCK())
                        size = int.from_bytes(response.read(4), "big")
                        line, jpeg = response.read(size).split(b"\n", 1)
                        a = json.loads(line)
                        self.assertEqual(a["seq"], k)
                        self.assertFalse(a["state"]["on"])
                        self.assertEqual(jpeg, b"jpeg")
                finally:
                    self.b.quit.set()
                    with self.b.cv:
                        self.b.cv.notify_all()
                    http.close()
                    server.shutdown()
                    thread.join(1)

        def test_idle(self):
            self.active()
            self.frame(16, None)
            self.b.beat = 16
            self.c.tick(16)
            self.assertFalse(self.b.owner)
            self.assertFalse(self.c.rig.axes)

        def test_http(self):
            with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.b)) as server:
                thread = start_thread(server.serve_forever, 0.02)
                http = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                try:
                    http.request("GET", "/")
                    page = http.getresponse().read()
                    self.assertIn(self.b.token.encode(), page)
                    self.frame(CLOCK())
                    http.request("GET", "/frame?after=0")
                    data, image = http.getresponse().read().split(b"\n", 1)
                    self.assertEqual(image, b"jpeg")
                    self.assertEqual(json.loads(data)["seq"], 2)
                    for token, origin, expected in [
                        ("x", "local", 403),
                        (self.b.token, "bad", 403),
                        (self.b.token, "local", 200),
                    ]:
                        base = (
                            f"http://127.0.0.1:{server.server_port}"
                            if origin == "local"
                            else "http://external.invalid"
                        )
                        http.request(
                            "POST",
                            "/control",
                            json.dumps(
                                {
                                    "op": "start",
                                    "client": self.client,
                                    "seq": 2,
                                    "rev": 0,
                                }
                            ),
                            {"X-Bench": token, "Origin": base},
                        )
                        res = http.getresponse()
                        res.read()
                        self.assertEqual(res.status, expected)
                finally:
                    http.close()
                    server.shutdown()
                    thread.join(1)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    return int(not unittest.TextTestRunner().run(suite).wasSuccessful())


def main():
    parser = argparse.ArgumentParser(description="PiCar camera bench · localhost")
    parser.add_argument(
        "--port", type=int, default=8080, help="loopback port, default 8080"
    )
    parser.add_argument(
        "--yxyx", action="store_true", help="alternate order for a different model"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--self-test",
        action="store_true",
        help="offline regression tests with simulated actuators",
    )
    group.add_argument(
        "--check",
        action="store_true",
        help="90 camera frames, no HAT, web page or image storage",
    )
    group.add_argument(
        "--view-only", action="store_true", help="live video without servo access"
    )
    group.add_argument(
        "--demo", action="store_true", help="synthetic browser test, no hardware"
    )
    opts = parser.parse_args()
    if not 1024 <= opts.port <= 65535:
        parser.error("Choose a port between 1024 and 65535")
    if opts.self_test:
        return self_test()
    if opts.demo:
        return run_local(opts)
    # The public build never arms hardware. The simulator keeps its interactive controls.
    opts.view_only = not opts.check
    if sys.platform == "darwin":
        return mac_launcher(opts)
    if sys.platform != "linux":
        parser.error("Requires a Raspberry Pi or the Mac SSH launcher")
    # Same locally installed dependencies as the main Pi project.
    if "/usr/local/lib/python3.11/dist-packages" not in sys.path:
        sys.path.append("/usr/local/lib/python3.11/dist-packages")
    if not Path(MODEL).is_file():
        parser.error("Missing model: " + MODEL)
    with socket.socket(socket.AF_UNIX) as lock:
        try:
            lock.bind("\0picarx.terminator.lock")
        except OSError:
            parser.error(
                "Робот занят. Заверши предыдущий процесс terminator.py или camera_bench.py"
            )
        return run_local(opts)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as exc:
        sys.exit(f"[BENCH] {exc}")
