#!/usr/bin/env python3
"""PiCar-X v5.7. Public snapshot for sensor checks and offline tests.
The public CLI does not start tracks or actuators. Use --vision-check,
--vision-survey, --tof-check or --check on a configured Raspberry Pi.
"""
import argparse
from dataclasses import dataclass
import fcntl
import queue
from statistics import median
import sys

sys.path.append("/usr/local/lib/python3.11/dist-packages")  # ДО импорта тяжёлых модулей

import os
import time
import math
import socket
import signal
import logging
import threading
import traceback
import glob
import concurrent.futures
from pathlib import Path
from collections import Counter, deque

import cv2
import numpy as np
import camera_bench as optics
import board
import busio
import adafruit_vl53l0x
from flask import Flask, Response, jsonify
from picamera2 import Picamera2
from libcamera import Transform
from picamera2.devices.imx500 import IMX500


# ==========================================================
# 1. КОНФИГУРАЦИЯ И КАЛИБРОВКА
# ==========================================================
def _env_num(name, default, lo=None, hi=None, cast=float):
    try:
        v = cast(os.environ.get(name, default))
    except (TypeError, ValueError):
        v = default
    if lo is not None:
        v = max(lo, v)
    if hi is not None:
        v = min(hi, v)
    return v


MODEL_PATH = str(Path(__file__).resolve().with_name("network.rpk"))

clock = time.monotonic
TARGET_CLASS_ID = int(os.getenv("TARGET_CLASS_ID") or "0")
# Фильтрация боксов от фонового мусора
MAX_BOX_WIDTH_FRAC = 0.90
MAX_BOX_AREA_FRAC = 0.60
MIN_BOX_W = 24
MIN_BOX_H = 34
MIN_BOX_ASPECT = 0.65
MAX_BOX_ASPECT = 3.60

# Гистерезис уверенности и серия подтверждения
CONF_ACQUIRE = _env_num("CONF_ACQUIRE", 0.56, 0.15, 0.95)
CONF_MAINTAIN = _env_num("CONF_MAINTAIN", 0.36, 0.10, 0.90)
CONF_FAST_ACQUIRE = 0.80
PREVIEW_CONF = 0.42  # HUD only. Never feeds the tracker.
ACQUIRE_CONFIRM_FRAMES = _env_num("ACQUIRE_CONFIRM_FRAMES", 4, 1, 10, cast=int)


TARGET_MEMORY_FRAMES = 5
POST_LOST_COOLDOWN = 0.6
# Калибровка углов камеры и пушки ('+' = влево, '-' = вправо)
CAM_CENTER_PAN, CAM_CENTER_TILT = 0.0, -6.0
# P3 positive is down. One degree lower than 5.1, independent of camera tilt.
GUN_OFFSET_PAN = _env_num("GUN_OFFSET_PAN", -3.5, -40.0, 40.0)
GUN_OFFSET_TILT = _env_num("GUN_OFFSET_TILT", -13.0, -40.0, 40.0)
GUN_PARALLAX_PAN = _env_num("GUN_PARALLAX_PAN", 0.0, -0.15, 0.15)

PAN_TRIM = _env_num("PAN_TRIM", -3.5, -30.0, 30.0)
CAM_CENTER_PAN += PAN_TRIM
GUN_OFFSET_PAN += PAN_TRIM

GUN_MAX_PAN_LEFT, GUN_MAX_PAN_RIGHT = 80.0, -80.0
GUN_MAX_TILT_DOWN, GUN_MAX_TILT_UP = 10.0, -80.0
CAM_MAX_PAN_LEFT, CAM_MAX_PAN_RIGHT = 80.0, -80.0
CAM_MAX_TILT_DOWN, CAM_MAX_TILT_UP = 10.0, -80.0

INVERT_PAN = -1.0
INVERT_TILT = 1.0

FOV_PAN, FOV_TILT = 66.3, 52.3

# Плавное наведение без дёрганий и гудения серв
AIM_DEADZONE_IN = 0.035
AIM_DEADZONE_OUT = 0.055
FOLLOW_GAIN = 0.18  # 20 Hz. Larger corrections oscillated with delayed camera feedback.

CAM_MAX_DEG_S = 75.0
GUN_MAX_DEG_S = 95.0
AVOID_CAM_DEG_S = 110.0
MIN_ANGLE_CHANGE = 0.24
RADAR_SWEEP_ANGLE = 24.0
RADAR_SCAN_HZ = _env_num("RADAR_SCAN_HZ", 0.34, 0.1, 0.55)
# Моторы танка (PiCar-X Robot HAT)
MOTOR_LEFT_ID = 1
MOTOR_RIGHT_ID = 2
MOTOR_LEFT_DIR = 1
MOTOR_RIGHT_DIR = -1
BASE_SPEED = _env_num("BASE_SPEED", 24.0, 20.0, 30.0)
SLOW_SPEED = 21.0
YAW_RATE_COEFF = 1.45

# Боевой модуль
LOCK_ON_FRAMES = 7
LOCK_ERR_MAX = _env_num("LOCK_ERR_MAX", 0.13, 0.05, 0.30)
GUN_ALIGN_TOL_DEG = 2.5
BURST_TIME = 0.65
POST_KILL_COOLDOWN = 2.5
WARMUP_S = 3.0


DRY_RUN = True  # Public sensor build.
TOF_STALE_S = 0.23
TOF_MAX_VALID_MM = 2000
WATCHDOG_TIMEOUT_S = 0.50
CAMERA_TIMEOUT_S = 3.0
CAMERA_FIRST_FRAME_TIMEOUT_S = 300.0
SHOOTER_MAX_ON_S = BURST_TIME + 0.07
LEFT_GAIN = _env_num("LEFT_GAIN", 1.04, 0.8, 1.2)
RIGHT_GAIN = _env_num("RIGHT_GAIN", 0.88, 0.8, 1.2)
SLOW_LEFT = _env_num("SLOW_LEFT", LEFT_GAIN, 0.8, 1.2)
SLOW_RIGHT = _env_num("SLOW_RIGHT", RIGHT_GAIN, 0.8, 1.2)
TURN_LEFT = _env_num("TURN_LEFT", 1.0, 0.8, 1.2)
TURN_RIGHT = _env_num("TURN_RIGHT", 0.95, 0.8, 1.2)
MIN_MOTOR_CMD, MAX_MOTOR_CMD = 19, 32
AVOID_ENTER_CM = _env_num("AVOID_ENTER_CM", 17.0, 16.0, 35.0)
AVOID_EMERGENCY_CM = 9.5
SLOW_ZONE_CM = max(31.0, AVOID_ENTER_CM + 10.0)
CLEAR_CM = max(28.0, AVOID_ENTER_CM + 7.0)
# Гироскоп MPU6050 (если подключён)
GYRO_MODE = os.environ.get("GYRO", "auto").strip().lower()
GYRO_BUS = _env_num("GYRO_BUS", 1, cast=int)
GYRO_ADDR = _env_num("GYRO_ADDR", 0x68, cast=lambda x: int(str(x), 0))
GYRO_SIGN = -1.0 if _env_num("GYRO_SIGN", 1.0) < 0 else 1.0
GYRO_DEADBAND_DPS = 0.15

HOLD_KP, HOLD_KD = 0.55, 0.08
HOLD_MAX = 5.0
LOG_ENABLED = os.environ.get("LOG", "1").strip().lower() not in ("0", "off", "no", "false")
LOG_DIR = os.environ.get("LOG_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "turret_logs"))
LOG_MAX_BYTES = _env_num("LOG_MAX_BYTES", 5 * 1024 * 1024, 10_000, cast=int)
LOG_KEEP_FILES = _env_num("LOG_KEEP_FILES", 10, 1, cast=int)

# Защита железа
SLEW_PER_S = _env_num("SLEW_PER_S", 260.0, 50.0)
REVERSAL_DWELL_S = 0.08
POWER_GUARD = os.environ.get("POWER_GUARD", "1").strip().lower() not in ("0", "off", "no", "false")
TEMP_LIMP_C, TEMP_HALT_C = 75.0, 82.0
LIMP_MAX_CMD = 21

TOF_ON_TURRET = os.getenv("TOF_MOUNT", "turret").lower() != "body"
CAM_SETTLE_S = 0.22
SCAN_DEG = 43.0
RECHECK_DEG = 23.0
START_CM = AVOID_ENTER_CM + 3.0
RECOVERABLE = ("NO EXIT", "NO SIDE DATA", "BLOCKED")
HUD_HOST = "127.0.0.1"
try:
    HUD_PORT = int(os.environ.get("HUD_PORT", "8080"))
except ValueError:
    HUD_PORT = 8080

hw_lock = threading.RLock()
frame_lock = threading.Lock()
running = True
px = shooter_pwm = None
servos = ()
shared_jpeg_bytes = None
shared_frame_id = hud_clients = 0
telemetry = {}


class GyroMPU6050:
    SCALE = 131.0

    def __init__(self, bus_id, addr, sign):
        import smbus2

        self.addr = addr
        self.sign = sign
        self.bus = smbus2.SMBus(bus_id)
        self.bias = 0.0
        self.total_deg = 0.0
        self.rate_dps = 0.0
        self.last_ok = 0.0
        self.errors = 0

    def _raw_z(self):
        hi, lo = self.bus.read_i2c_block_data(self.addr, 0x47, 2)
        v = (hi << 8) | lo
        return v - 65536 if v & 0x8000 else v

    def start(self):
        self.bus.write_byte_data(self.addr, 0x6B, 0x00)
        time.sleep(0.1)
        self.bus.write_byte_data(self.addr, 0x1A, 0x03)
        self.bus.write_byte_data(self.addr, 0x1B, 0x00)
        time.sleep(0.05)
        if self.bus.read_byte_data(self.addr, 0x75) & 0x7E != 0x68:
            raise ValueError("unexpected gyro ID")
        samples = []
        for _ in range(150):
            samples.append(self._raw_z() / self.SCALE)
            time.sleep(0.006)
        self.bias = float(np.median(samples))
        spread = float(np.std(samples))
        if spread > 1.0:
            raise ValueError(
                f"[WARN] Гироскоп: при калибровке нуля робот двигался (разброс {spread:.2f} град/с)."
            )
        self.last_ok = clock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        t_prev = time.perf_counter()
        while running:
            try:
                rate = (self._raw_z() / self.SCALE - self.bias) * self.sign
                t = time.perf_counter()
                dt = t - t_prev
                t_prev = t
                if abs(rate) < GYRO_DEADBAND_DPS:
                    rate = 0.0
                if dt < 0.5:
                    self.total_deg += rate * dt
                self.rate_dps = rate
                self.last_ok = clock()
            except Exception:
                self.errors += 1
                t_prev = time.perf_counter()
                time.sleep(0.025)
                continue
            time.sleep(0.015)

    def fresh(self):
        return (clock() - self.last_ok) < 0.3


class HeadingEstimator:
    def __init__(self, gyro=None):
        self.gyro = gyro
        self._last_total = gyro.total_deg if gyro is not None else 0.0

    @property
    def source(self):
        g = self.gyro
        return "gyro" if (g is not None and g.fresh()) else "cmd"

    def step(self, dt, cmd_l, cmd_r):
        g = self.gyro
        if g is not None:
            total = g.total_deg
            if g.fresh():
                d = total - self._last_total
                self._last_total = total
                return d, g.rate_dps, True
            self._last_total = total
        if cmd_l or cmd_r:
            return (cmd_r - cmd_l) * YAW_RATE_COEFF * dt, None, False
        return 0.0, None, False


def create_heading_estimator():
    gyro = None
    if GYRO_MODE not in ("0", "off", "no", "false"):
        try:
            gyro = GyroMPU6050(GYRO_BUS, GYRO_ADDR, GYRO_SIGN)
            gyro.start()
            print(
                f"[INFO] Гироскоп MPU6050 активен (ноль {gyro.bias:+.2f} град/с). Удержание курса включено."
            )
        except ImportError:
            gyro = None
            print("[INFO] Гироскоп выключен: нет модуля smbus2. Курс считается по командам моторов.")
        except Exception as e:
            gyro = None
            level = "WARN" if GYRO_MODE in ("1", "on", "yes", "true") else "INFO"
            print(f"[{level}] Гироскоп не найден ({e!r}). Курс считается по командам моторов.")
    return HeadingEstimator(gyro)


class CsvLogger:
    HEADER = [
        "t",
        "state",
        "substate",
        "cmd_l",
        "cmd_r",
        "tof_cm",
        "tof_fwd_cm",
        "yaw_deg",
        "yaw_src",
        "cam_pan",
        "locked",
        "firing",
        "fps",
        "raw_mm",
        "age_ms",
        "pan_tgt",
        "score",
        "reason",
        "temp",
        "flags",
        "dry_run",
        "v",
        "tof_serial",
        "ray_deg",
        "cam_tilt",
        "p2",
        "p3",
        "vision",
        "top_class",
        "top_score",
        "probe",
        "tof_code",
        "tof_quality",
        "signal_mcps",
        "ambient_mcps",
        "tof_streak",
        "acquire_threshold",
        "raw_count", "sight_cm", "sight_count", "sight_status", "nav_state", "nav_reason",
        "p4", "simulated", "scan_deg", "left_cm", "right_cm", "detection_note", "box_wh",
    ]

    def __init__(self, directory, max_bytes, keep):
        self.dir, self.max_bytes, self.keep = directory, max_bytes, keep
        self.stamp = time.strftime("%Y%m%d_%H%M%S")
        self.part = 0
        self.f = None
        self.size = 0
        self.errors = 0
        self.last_flush = time.time()
        os.makedirs(directory, exist_ok=True)
        self._chown(directory)
        self._open()

    @staticmethod
    def _chown(path):
        try:
            uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
            if uid is not None and gid is not None:
                os.chown(path, int(uid), int(gid))
        except Exception:
            pass

    def _open(self):
        self.close()
        path = os.path.join(self.dir, f"terminator_v5_{self.stamp}_{self.part:02d}.csv")
        self.f = open(path, "w", encoding="utf-8")
        self._chown(path)
        line = ",".join(self.HEADER) + "\n"
        self.f.write(line)
        self.f.flush()
        self.size = len(line)
        self.part += 1
        files = sorted(glob.glob(os.path.join(self.dir, "terminator_v5_*.csv")), key=os.path.getmtime)
        for old in files[: -self.keep]:
            try:
                os.remove(old)
            except OSError:
                pass

    def write(self, row):
        if self.f is None:
            return
        try:
            line = ",".join(str(x) for x in row) + "\n"
            self.f.write(line)
            self.size += len(line)
            if self.size >= self.max_bytes:
                self._open()
            elif time.time() - self.last_flush > 1.0:
                self.f.flush()
                os.fsync(self.f.fileno())
                self.last_flush = time.time()
        except Exception as e:
            self.errors += 1
            if self.errors >= 5:
                print(f"[WARN] Журнал отключён: {e!r}")
                self.close()

    def close(self):
        f, self.f = self.f, None
        if f is not None:
            try:
                f.flush()
                f.close()
            except Exception:
                pass


# ==========================================================
# 5. ВЕБ-СЕРВЕР (HUD)
# ==========================================================
HUD_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>TERMINATOR HUD</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { --c:#00f3ff; --bg:#020205; --warn:#ffb000; --bad:#ff2d2d; --ok:#38ff7a; }
  body { background:var(--bg); color:var(--c); font-family:monospace; margin:0; padding:20px; text-align:center; }
  .hud-header { font-size:18px; font-weight:bold; letter-spacing:2px; margin-bottom:14px; text-shadow:0 0 10px var(--c); }
  .container { position:relative; display:inline-block; padding:6px; border:2px solid var(--c);
               background:#000; box-shadow:0 0 25px rgba(0,243,255,.4); max-width:100%; }
  .container::after { content:""; position:absolute; inset:6px; pointer-events:none;
        background:repeating-linear-gradient(0deg, rgba(0,0,0,.18) 0 1px, transparent 1px 3px); }
  img { width:640px; max-width:100%; height:auto; display:block; }
  #telemetry { margin:14px auto 0; width:640px; max-width:100%; display:grid;
               grid-template-columns:repeat(4, 1fr); gap:6px; font-size:12px; }
  .cell { border:1px solid rgba(0,243,255,.35); padding:6px 4px; background:rgba(0,243,255,.05); }
  .cell b { display:block; font-size:15px; margin-top:3px; }
  .warn b { color:var(--warn); } .bad b { color:var(--bad); } .ok b { color:var(--ok); }
</style></head>
<body>
  <div class="hud-header">&#9660; TERMINATOR v5.7 / PiCar-X &#9660;</div>
  <div class="container"><img src="/video_feed" alt="video"></div>
  <div id="telemetry"></div>
<script>
const cells = [
  ["MODE",  s => s.state + (s.substate !== "NONE" ? ":" + s.substate : ""), s => s.state === "ENGAGE" ? "bad" : (s.state === "AVOID" ? "warn" : "ok")],
  ["TOF",   s => s.tof_ok ? (s.tof_cm < 900 ? s.tof_cm.toFixed(1) + " cm" : "> 2 m") : "NO DATA", s => !s.tof_ok ? "bad" : (s.tof_cm <= s.stop_cm ? "warn" : "ok")],
  ["YAW",   s => (s.yaw >= 0 ? "+" : "") + s.yaw.toFixed(0) + "\\u00b0" + (s.yaw_src === "gyro" ? " gyro" : " cmd"), s => ""],
  ["CAM",   s => (s.cam_pan >= 0 ? "+" : "") + s.cam_pan.toFixed(0) + "\\u00b0", s => ""],
  ["TARGET",s => s.locked ? "LOCKED" : "SEARCH", s => s.locked ? "bad" : ""],
  ["P4",    s => s.p4, s => s.firing ? "bad" : (s.simulated ? "warn" : "ok")],
  ["FPS",   s => s.fps.toFixed(1), s => ""],
  ["WATCHDOG", s => s.watchdog_ok ? "OK" : "TRIPPED", s => s.watchdog_ok ? "ok" : "bad"],
];
cells.push(["TRACKS",s=>s.cmd_l+" / "+s.cmd_r, s=>""],
["TEMP",s=>s.temp_c==null?"?":s.temp_c+" C", s=>s.throttled?"warn":""],
["SCORE",s=>s.preview ? "PREVIEW "+Math.round(s.preview[6]*100)+"%" : Math.round(s.score*100)+"%",s=>s.preview?"warn":""],
["VIEW",s=>s.sight_status==="OK"?s.sight_cm.toFixed(1)+" cm":s.sight_status,s=>""],
["NAV",s=>s.nav_state+" "+s.nav_reason,s=>""],
["STATE",s=>(s.bench?"BENCH ":"")+s.reason,s=>s.reason==="OK"?"":"warn"],
["BOX",s=>[s.detection_note,s.box_wh].join(" "),s=>""],
["SHAPE ?",s=>s.shapes.length+" hints",s=>s.shapes.length?"warn":""],
["IMX",s=>s.vision,s=>""],["RAW",s=>s.raw_mm+" mm",s=>""],
["TOF AGE",s=>s.age_ms+" ms",s=>""],["RAY",s=>s.probe || (s.front?"FRONT":"OFF AXIS"),s=>""]);
const root = document.getElementById("telemetry");
cells.forEach(c => { const d = document.createElement("div"); d.className = "cell"; d.innerHTML = c[0] + "<b>--</b>"; root.appendChild(d); });
async function tick() {
  try {
    const s = await (await fetch("/status",{cache:"no-store"})).json();
    [...root.children].forEach((d, i) => { d.className = "cell " + cells[i][2](s); d.querySelector("b").textContent = cells[i][1](s); });
  } catch (e) { root.children[0].querySelector("b").textContent="OFFLINE"; }
  setTimeout(tick, 250);
}
tick();
</script></body></html>"""

app = Flask(__name__)


def generate_frames():
    global hud_clients
    hud_clients += 1
    try:
        yield from _generate_frames()
    finally:
        hud_clients = max(0, hud_clients - 1)


def _generate_frames():
    last_id = -1
    while running:
        try:
            with frame_lock:
                fid = shared_frame_id
                jpg = shared_jpeg_bytes if fid != last_id else None
            if jpg is None:
                time.sleep(0.01)
                continue
            last_id = fid
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.02)
        except GeneratorExit:
            raise
        except Exception as e:
            print(f"[WARN] HUD frame error: {e}")
            time.sleep(0.05)


@app.route("/")
def index():
    return HUD_HTML


@app.route("/video_feed")
def video_feed():
    response = Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


@app.route("/status")
def status():
    return jsonify(telemetry)


def probe_port_available(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def select_hud_port(host, base_port, max_offset=5):
    for offset in range(max_offset + 1):
        candidate = base_port + offset
        if probe_port_available(host, candidate):
            if offset > 0:
                print(f"[HUD WARNING] Порт {base_port} занят! Выбран резервный порт: {candidate}")
            else:
                print(f"[HUD INFO] Выбран порт HUD: {candidate}")
            return candidate
    print(f"[HUD ERROR] Все порты {base_port}..{base_port + max_offset} заняты! Работаю без HUD.")
    return None


def run_flask():
    global HUD_PORT
    try:
        logging.getLogger("werkzeug").setLevel(logging.ERROR)
        chosen_port = select_hud_port(HUD_HOST, HUD_PORT, max_offset=5)
        if chosen_port is None:
            return
        HUD_PORT = chosen_port
        app.run(host=HUD_HOST, port=HUD_PORT, threaded=True, debug=False, use_reloader=False)
    except Exception as e:
        print(f"[HUD ERROR] Сбой HUD на порту {HUD_PORT}: {e!r}")
        traceback.print_exc()


class PowerMonitor(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.temp_c = None
        self.throttled = 0
        self.limp = False
        self.halt = False
        self.reason = ""
        self.available = POWER_GUARD
        self.last_sample = 0.0

    def _read_temp(self):
        try:
            with open("/sys/class/thermal/thermal_zone0/temp") as f:
                return int(f.read().strip()) / 1000.0
        except Exception:
            return None

    def _read_throttled(self):
        try:
            import subprocess

            out = subprocess.run(
                ["vcgencmd", "get_throttled"], check=True, capture_output=True, text=True, timeout=1.0
            ).stdout
            return int(out.strip().split("=")[1], 16)
        except Exception:
            return None

    def evaluate(self, now, temp_c, thr):
        if self.halt:
            return True, True, self.reason
        if thr is None:
            return True, True, "нет данных vcgencmd"
        if thr & 1:
            return True, True, "просадка питания"
        if temp_c is not None and temp_c >= TEMP_HALT_C:
            return True, True, f"перегрев {temp_c:.0f}C"
        limp = bool(thr & 0xC) or (temp_c is not None and temp_c >= TEMP_LIMP_C)
        return limp, False, ""

    def run(self):
        if not self.available:
            return
        while running:
            now = clock()
            self.temp_c = self._read_temp()
            thr = self._read_throttled()
            changed = thr is not None and (not self.last_sample or thr != self.throttled)
            self.throttled = thr
            limp, halt, reason = self.evaluate(now, self.temp_c, thr)
            if halt:
                self.halt, self.reason = True, reason
                fail("POWER " + reason)
                cleanup_hardware()
            if changed:
                stage(f"throttled={thr:#x} undervoltage_now={int(bool(thr & 1))} "
                      f"undervoltage_since_boot={int(bool(thr & 0x10000))}")
            if halt:
                return
            if limp and not self.limp:
                print("[ПИТАНИЕ] Ограничение скорости (просадка/перегрев).")
            self.limp, self.halt, self.reason = limp, halt, reason
            self.last_sample = now
            for _ in range(5):
                if not running:
                    return
                time.sleep(0.1)


# ==========================================================
# 8. HUD (рисование поверх кадра)
# ==========================================================
FONT = cv2.FONT_HERSHEY_SIMPLEX
C_CYAN = (255, 243, 0)
C_GREEN = (90, 255, 60)
C_AMBER = (0, 176, 255)
C_RED = (45, 45, 255)
C_WHITE = (235, 235, 235)
C_GREY = (150, 150, 150)
STATE_COLORS = {
    "STARTUP": C_GREY,
    "SCAN_WARMUP": C_AMBER,
    "PATROL": C_GREEN,
    "AVOID": C_AMBER,
    "ENGAGE": C_RED,
}


def _text(img, s, org, color=C_WHITE, scale=0.45, thick=1):
    x, y = org
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        cv2.putText(img, s, (x + dx, y + dy), FONT, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def _brackets(img, x1, y1, x2, y2, color, thick=2, ln=16):
    ln = max(4, int(min(ln, (x2 - x1) // 2, (y2 - y1) // 2)))
    for x, y, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (x, y), (x + dx * ln, y), color, thick, cv2.LINE_AA)
        cv2.line(img, (x, y), (x, y + dy * ln), color, thick, cv2.LINE_AA)


def light_shapes(image):
    """Advisory HUD overlay for narrow light objects. Never a model detection."""
    height, width = image.shape[:2]
    # Reject saturated coloured details. Work on a sparse grid, then verify contrast.
    grid = image[::3, ::3, :3]
    low = np.minimum(grid[..., 0], grid[..., 1])
    v = np.minimum(low, grid[..., 2]).astype(np.int16)
    hi = np.maximum(np.maximum(grid[..., 0], grid[..., 1]), grid[..., 2])
    ys, xs = np.nonzero((v >= 134) & (hi - v < 84))
    keep = (ys*3 > height*.14) & (ys*3 < height*.87) & (xs*3 > width*.06) & (xs*3 < width*.94)
    ys, xs = ys[keep], xs[keep]
    if not len(xs) or len(xs) > 12000:
        return ()
    found = []
    for half in (2, 3, 4, 5, 7, 9):
        ok = (xs > 3*half) & (xs < v.shape[1]-3*half) & (ys < v.shape[0]-6*half)
        x, y = xs[ok], ys[ok]
        if not len(x):
            continue
        # Bright top above a broader patch, then two separated light patches.
        def sample(dy, dx):
            return v[y+round(dy*half), x+round(dx*half)]

        def contrast(dy, level):
            return level - np.maximum(sample(dy, -2), sample(dy, 2))

        top = contrast(0, sample(0, 0))
        strong = top > 34
        x, y, top = x[strong], y[strong], top[strong]
        if not len(x):
            continue
        body = contrast(1, (sample(1, -.5) + sample(1, 0) + sample(1, .5)) // 3)
        legs = np.minimum(sample(3.5, -.5), sample(3.5, .5))
        gap = legs - sample(3.5, 0)
        lower = contrast(3.5, legs)
        tip = contrast(4, np.minimum(sample(4, -.5), sample(4, .5)))
        score = top + body + lower + tip + gap
        passing = (top > 34) & (body > 24) & (lower > 16) & (tip > 12) & (gap > 15) & (score >= 195)
        for idx in np.flatnonzero(passing)[:64]:
            found.append((int(score[idx]), int(x[idx])*3, int(y[idx])*3, half*3))
    result = []
    for _, x, y, radius in sorted(found, reverse=True):
        if any(abs(x-(bx+bw/2)) < bw and by-radius <= y < by+bh for bx, by, bw, bh in result):
            continue
        result.append((x-radius, y-radius//2, radius*2, 5*radius))
        if len(result) == 3:
            break
    return tuple(result)


def draw_hud(img, hud):
    h, w = img.shape[:2]
    blink = int(time.time() * 4) % 2 == 0
    state = hud["state"]
    col = STATE_COLORS.get(state, C_CYAN)

    bar = img[0:34]
    cv2.addWeighted(np.zeros_like(bar), 0.55, bar, 0.45, 0, dst=bar)
    label = f"{state}:{hud['substate']}" if state == "AVOID" else state
    (tw, _), _ = cv2.getTextSize(label, FONT, 0.5, 2)
    cv2.rectangle(img, (8, 6), (8 + tw + 14, 27), col, -1)
    cv2.putText(img, label, (15, 22), FONT, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
    tof_txt = (
        hud["tof_quality"] if not hud["tof_ok"] else (f"{hud['tof_cm']:.1f}cm" if hud["tof_cm"] < 900 else ">2.0m")
    )
    _text(
        img,
        f"TOF {tof_txt}   YAW {hud['yaw']:+.0f}{'g' if hud.get('yaw_src') == 'gyro' else ''}   CAM {hud['cam_pan']:+.0f}   {hud['fps']:.0f} FPS",
        (24 + tw, 22),
        C_CYAN,
        0.45,
    )

    _brackets(img, 6, 40, w - 7, h - 7, C_CYAN, 1, 26)

    cx, cy = w // 2, h // 2
    ccol = C_RED if hud["firing"] else (C_AMBER if hud["locked"] else C_GREEN)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        cv2.line(img, (cx + dx * 7, cy + dy * 7), (cx + dx * 20, cy + dy * 20), ccol, 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 24, ccol, 1, cv2.LINE_AA)

    y0, y1 = 64, h - 70
    cv2.rectangle(img, (14, y0), (26, y1), C_GREY, 1)
    if hud["tof_ok"]:
        d = min(60.0, hud["tof_cm"]) if hud["tof_cm"] < 900 else 60.0
        fy = int(y1 - (y1 - y0) * d / 60.0)
        fcol = C_RED if d <= AVOID_EMERGENCY_CM else (C_AMBER if d <= AVOID_ENTER_CM else C_GREEN)
        cv2.rectangle(img, (15, fy), (25, y1 - 1), fcol, -1)
    for mark in (AVOID_EMERGENCY_CM, AVOID_ENTER_CM):
        my = int(y1 - (y1 - y0) * mark / 60.0)
        cv2.line(img, (10, my), (30, my), C_WHITE, 1)
        _text(img, f"{mark:g}", (34, my + 4), C_GREY, 0.35)
    _text(img, "TOF", (10, y0 - 6), C_CYAN, 0.4)

    tx0, tx1, ty = 120, w - 120, h - 24

    def ang_x(a):
        return int(tx0 + (a + 80.0) / 160.0 * (tx1 - tx0))

    cv2.line(img, (tx0, ty), (tx1, ty), C_GREY, 1)
    cv2.line(
        img,
        (ang_x(CAM_CENTER_PAN - RADAR_SWEEP_ANGLE), ty),
        (ang_x(CAM_CENTER_PAN + RADAR_SWEEP_ANGLE), ty),
        C_CYAN,
        3,
    )
    for a in range(-80, 81, 20):
        cv2.line(img, (ang_x(a), ty - 4), (ang_x(a), ty + 4), C_GREY, 1)
    mx = ang_x(max(-80.0, min(80.0, hud["cam_pan"])))
    cv2.fillPoly(img, [np.array([(mx, ty - 3), (mx - 6, ty - 13), (mx + 6, ty - 13)], np.int32)], ccol)

    for x, y, sw, sh in hud.get("shapes", ()):
        _brackets(img, x, y, x + sw, y + sh, C_AMBER, 1, 5)
        _text(img, "SHAPE ?", (x, max(54, y-7)), C_AMBER, 0.36)
    tgt = hud["target"]
    if tgt is not None:
        bx, by, bw, bh, ex, ey = tgt
        _brackets(img, bx, by, bx + bw, by + bh, ccol, 2, 14)
        sweep = int(360 * min(1.0, hud["lock_frames"] / float(LOCK_ON_FRAMES)))
        cv2.ellipse(img, (int(ex), int(ey)), (26, 26), -90, 0, sweep, ccol, 2, cv2.LINE_AA)
        cv2.circle(img, (int(ex), int(ey)), 3, C_RED, -1, cv2.LINE_AA)
        _text(
            img,
            f"STORMTROOPER {int(hud['score'] * 100)}%  LOCK {hud['lock_frames']}/{LOCK_ON_FRAMES}",
            (bx, max(54, by - 8)),
            ccol,
            0.45,
        )

    if hud["preview"]:
        bx, by, bw, bh, _, _, score = hud["preview"]
        _brackets(img, bx, by, bx + bw, by + bh, C_AMBER, 1, 10)
        tag = "SMALL" if hud["preview_small"] else "PREVIEW"
        _text(img, f"{tag} {score:.0%}", (bx, max(54, by - 8)), C_AMBER)
    _text(img, f"P4 {hud['p4']}", (w - 126, 55), C_AMBER, 0.40)
    if hud["locked"]:
        sight = hud["sight_status"]
        if sight == "OK":
            sight = f"{hud['sight_cm']:.1f}cm"
        _text(img, "VIEW " + sight, (w - 150, 76), C_CYAN, 0.38)
    if hud["firing"] or hud["simulated"]:
        if hud.get("dry_run"):
            cv2.rectangle(img, (cx - 105, h - 62), (cx + 105, h - 40), C_AMBER, -1)
            cv2.putText(img, "DRY RUN: would fire", (cx - 92, h - 45), FONT, 0.52, (0, 0, 0), 2, cv2.LINE_AA)
        elif blink:
            cv2.rectangle(img, (cx - 55, h - 62), (cx + 55, h - 40), C_RED, -1)
            cv2.putText(img, "FIRING", (cx - 38, h - 45), FONT, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    warn_y = 62
    for msg in hud["warnings"]:
        if blink or "DRY RUN" in msg:
            _text(img, msg, (w // 2 - 90, warn_y), C_AMBER if "DRY RUN" in msg else C_RED, 0.55, 2)
        warn_y += 22
    _text(img, f"IMX {hud['vision']}  top {hud['top_class']}:{hud['top_score']:.3f}  "
          f"acquire {hud['acquire_threshold']:.2f}", (16, h - 12), C_CYAN, 0.37)
    _text(img, "TERMINATOR v5.7", (w - 140, h - 12), C_GREY, 0.35)


# All timeouts use monotonic time. Position is a sent command, not encoder feedback.
HOME = (CAM_CENTER_PAN, CAM_CENTER_TILT, GUN_OFFSET_PAN, GUN_OFFSET_TILT)
LIMITS = (
    (CAM_MAX_PAN_RIGHT, CAM_MAX_PAN_LEFT),
    (CAM_MAX_TILT_UP, CAM_MAX_TILT_DOWN),
    (GUN_MAX_PAN_RIGHT, GUN_MAX_PAN_LEFT),
    (GUN_MAX_TILT_UP, GUN_MAX_TILT_DOWN),
)


def clip(x, lo, hi):
    return min(hi, max(lo, x))


def tof_to_cm(mm):
    if mm is None or not math.isfinite(mm) or not 0 < mm <= TOF_MAX_VALID_MM:
        return None
    return mm / 10.0


# Raw VL53L0X RESULT_RANGE_STATUS bits 6..3. Not ST's translated API RangeStatus.
# RANGECOMPLETE is necessary but does not rule out reflections or a bad range.
RANGE_COMPLETE = 11


def read_tof(sensor):
    """One single-shot result. Read diagnostics BEFORE read_range clears the interrupt."""
    deadline = clock() + 0.20
    sensor.do_range_measurement()
    while not sensor.data_ready:
        if clock() >= deadline:
            raise TimeoutError("VL53L0X data ready")
        time.sleep(0.002)
    # Adafruit CircuitPython VL53L0X 3.6.19 lacks public status/rate accessors.
    # Do not fall back to unqualified .range if this driver interface changes.
    code = (sensor._read_u8(0x14) >> 3) & 15
    signal_mcps = sensor._read_u16(0x1A) / 128.0
    ambient_mcps = sensor._read_u16(0x1C) / 128.0
    return int(sensor.read_range()), code, signal_mcps, ambient_mcps


@dataclass(frozen=True)
class Range:
    serial: int = 0
    t: float = 0.0
    cm: float | None = None
    raw: int = -1
    ray: float | None = None
    count: int = 0
    code: int | None = None
    signal_mcps: float | None = None
    ambient_mcps: float | None = None
    # A settled tilted camera can measure along its line of sight, never the path ahead.
    view: tuple | None = None
    sight_cm: float | None = None
    sight_count: int = 0
    series: int = 0

    def sight_reason(self, now, view):
        if not TOF_ON_TURRET:
            return "BODY SENSOR"
        if self.code != RANGE_COMPLETE or self.sight_cm is None or not 0 <= now - self.t < TOF_STALE_S:
            status = self.quality(now)
            return "WAIT RANGE" if status == "OK" else status
        if not self.series or not 0 < self.sight_cm <= TOF_MAX_VALID_MM / 10:
            return "INVALID"
        if self.view != view or self.t < view[2] + CAM_SETTLE_S:
            return "SETTLING"
        if self.sight_count < 3:
            return "WAIT RANGE"
        if self.sight_cm <= AVOID_ENTER_CM:
            return "TOO CLOSE"
        return "OK"

    def quality(self, now):
        if not self.serial:
            return "WAIT"
        if self.code is None:
            return "BUS ERROR"
        if not 0 <= now - self.t < TOF_STALE_S:
            return "STALE"
        if self.code != RANGE_COMPLETE:
            return {4: "NO TARGET", 6: "PHASE", 9: "PHASE"}.get(self.code, f"STATUS {self.code}")
        if self.raw <= 0:
            return "ZERO"
        if self.raw > TOF_MAX_VALID_MM:
            return "NO RETURN"
        if self.ray is None:
            return "OFF AXIS"
        return "OK" if self.cm is not None else "INVALID"

    def fresh(self, now):
        return self.code == RANGE_COMPLETE and self.cm is not None and 0 <= now - self.t < TOF_STALE_S

    def at(self, now, angle=0.0):
        return self.fresh(now) and self.ray is not None and abs(self.ray - angle) < 1.5


class RangeFilter:
    def __init__(self):
        self.prev = Range()
        self.samples = deque(maxlen=3)

    def feed(self, mm, start, end, before, after, code, signal_mcps=None, ambient_mcps=None):
        # Drop measurements spanning any servo motion, including a return to the same angle.
        pan, tilt, moved = before
        settled = before == after and start >= moved + CAM_SETTLE_S
        view = before if TOF_ON_TURRET and settled else None
        ray = pan - HOME[0] if settled and abs(tilt - HOME[1]) < 1.5 else None
        if not TOF_ON_TURRET:
            ray = 0.0
        usable = (code == RANGE_COMPLETE and (settled or not TOF_ON_TURRET)
                  and 0 <= end - start < TOF_STALE_S)
        value = tof_to_cm(mm) if usable else None
        prev = self.prev
        if value is None or prev.view != view or not 0 < start - prev.t < TOF_STALE_S:
            self.samples.clear()
        serial = prev.serial + 1
        series = prev.series if self.samples else serial
        if value is not None:
            self.samples.append(value)
        # React to the nearest sample immediately. Require repeated clear returns.
        cm = min(self.samples, default=None)
        n = len(self.samples)
        self.prev = Range(serial, start, cm if ray is not None else None, mm if mm is not None else -1,
                          ray, n if ray is not None else 0, code, signal_mcps, ambient_mcps,
                          view, cm if view else None, n if view else 0, series)
        return self.prev


class Navigation:
    def __init__(self):
        self.state = "CENTER"
        self.since = clock()
        self.next_look = 0.0
        self.last = 0
        self.hits = 0
        self.direction = 0
        self.options = {}
        self.measured_at = {}
        self.span = SCAN_DEG
        self.near_since = None
        self.last_clear = None
        self.scan_timeout = 0.0
        self.turns = deque()
        self.yaw0 = 0.0
        self.reason = "WAIT"
        self.ref = None
        self.attempts = 0
        self.good_since = None
        self.recheck = False
        self.rescanned = False
        self.clear_since = None

    def go(self, state, now, r, yaw):
        if self.state != state:
            if state in ("CENTER", "VERIFY"):
                self.reason = "RECHECK"
            elif state in ("LEFT", "RIGHT"):
                self.reason = "SCAN"
                # At 35 deg/s the bench needs 2.46 s just for the 86-degree traverse.
                # Reserve acceleration, settling and at least one second for readings.
                speed = min(35.0, AVOID_CAM_DEG_S) if rt.bench else AVOID_CAM_DEG_S
                travel = self.span * (2 if state == "RIGHT" else 1)
                self.scan_timeout = travel / speed + CAM_SETTLE_S + 1.35
            elif state in ("DRIVE", "TURN", "LOOK"):
                self.reason = "OK" if state == "DRIVE" else state
            print(f"[NAV] {self.state} -> {state} | {r.cm} cm | ray={r.ray} n={r.count}")
        self.state, self.since, self.last, self.hits, self.yaw0 = state, now, r.serial, 0, yaw
        self.ref = None
        self.clear_since = self.near_since = self.last_clear = None
        if state != "DRIVE":
            self.good_since = None

    def angle(self, now):
        if self.state == "LEFT":
            return self.span
        if self.state == "RIGHT":
            return -self.span
        if self.state == "LOOK":
            return RADAR_SWEEP_ANGLE * math.sin(
                min(2 * math.pi, 2 * math.pi * RADAR_SCAN_HZ * max(0.0, now - self.since - 0.18))
            )
        return 0.0

    def scan(self, now, r, yaw, retry=False):
        self.span = RECHECK_DEG if retry else SCAN_DEG
        self.options.clear()
        self.measured_at.clear()
        self.direction = 0
        self.go("LEFT", now, r, yaw)

    def turn_budget(self, now):
        while self.turns and now - self.turns[0] > 15.0:
            self.turns.popleft()
        return TOF_ON_TURRET and self.attempts < 2 and len(self.turns) < 4

    def choose(self, now):
        # A pause for vision must not make an old clear side valid indefinitely.
        # Allow the opposite traverse and the return to centre at the configured speed.
        max_age = 6.5 if rt.bench else 3.4
        for key in list(self.options):
            # Keep a negative observation for reporting only. Expire clearances.
            if self.options[key] >= CLEAR_CM and not 0 <= now - self.measured_at.get(key, -math.inf) <= max_age:
                del self.options[key]
        allowed = [d for d, cm in self.options.items() if cm >= CLEAR_CM]
        self.direction = max(allowed, key=self.options.get, default=0)

    def halt(self, now, r, yaw, reason):
        self.reason = reason
        self.go("HALT", now, r, yaw)
        print(f"[HOLD] {reason} front={r.cm} start>{START_CM} side>={CLEAR_CM} "
              f"scan=±{self.span} L={self.options.get(1)} R={self.options.get(-1)} "
              f"turns={self.attempts} motors requested=(0,0)", flush=True)

    def step(self, now, r, yaw, observed=False):
        new = r.serial > self.last
        if new:
            self.last = r.serial
        age = now - self.since
        front = r.at(now)
        if self.state == "HALT":
            # Stalls are latched. A blocked view is recoverable only from fresh front data.
            if self.reason not in RECOVERABLE:
                return
            if not front or r.count < 3 or r.t < self.since + 0.25:
                self.hits = 0
                self.clear_since = self.near_since = self.last_clear = None
                return
            if not new:
                return
            if self.last_clear is None or not 0 < r.t - self.last_clear < TOF_STALE_S:
                self.hits = 0
                self.clear_since = self.near_since = None
            self.last_clear = r.t
            if r.cm > START_CM:
                self.near_since = None
                if self.clear_since is None:
                    self.clear_since = r.t
                self.hits += 1
                if self.hits >= 5 and r.t - self.clear_since >= 0.45:
                    self.recheck = True
                    self.go("CENTER", now, r, yaw)
            else:
                self.hits = 0
                self.clear_since = None
                if r.cm <= AVOID_EMERGENCY_CM:
                    self.near_since = None
                elif self.near_since is None:
                    self.near_since = r.t
                elif (not self.rescanned and age >= 4.0 and r.t - self.near_since >= 0.25
                      and self.turn_budget(now)):
                    self.rescanned = True
                    self.scan(now, r, yaw, retry=True)
            return
        self.reason = "OK" if front else ("NO RETURN" if not r.fresh(now) else "CENTERING")
        if self.state == "LOOK":
            self.reason = "LOOK"
            if age >= 0.18 + 1 / RADAR_SCAN_HZ:
                self.go("CENTER", now, r, yaw)
            return
        if self.state in ("LEFT", "RIGHT"):
            self.reason = "SCAN"
            measured = new and r.at(now, self.angle(now)) and r.count >= 3 and r.t > self.since
            if measured or age > self.scan_timeout:
                key = 1 if self.state == "LEFT" else -1
                if measured:
                    self.options[key] = r.cm
                    self.measured_at[key] = r.t
                if key == 1:
                    self.go("RIGHT", now, r, yaw)
                else:
                    self.choose(now)
                    self.go("VERIFY", now, r, yaw)
            return
        if self.state == "TURN":
            self.reason = "TURN"
            progress = (yaw - self.yaw0) * self.direction
            if not front or r.count < 3 or r.cm <= AVOID_EMERGENCY_CM:
                self.recheck = True
                self.go("CENTER", now, r, yaw)
            elif observed and (progress < -8 or (age > 0.65 and progress < 4)):
                self.halt(now, r, yaw, "TURN STALL")
            elif (age >= (0.55 if self.span == RECHECK_DEG else 0.92)
                  or progress >= (25 if self.span == RECHECK_DEG else 50)
                  or (progress >= min(26, self.span * 0.7) and r.cm >= CLEAR_CM and r.count >= 3)):
                self.recheck = True
                self.go("CENTER", now, r, yaw)
            return
        if not front:
            self.hits = 0
            if self.state == "DRIVE":
                self.go("CENTER", now, r, yaw)
            elif self.state == "VERIFY" and age > 2.6:
                self.halt(now, r, yaw, "NO SIDE DATA" if len(self.options) < 2 else "BLOCKED")
            # Missing range is never a reason to sweep again.
            return
        if self.state == "DRIVE":
            if r.cm <= AVOID_ENTER_CM or r.count < 3:
                self.go("CENTER", now, r, yaw)
            elif now >= self.next_look and r.cm > SLOW_ZONE_CM:
                self.next_look = now + 9.0
                self.go("LOOK", now, r, yaw)
            elif new:
                if r.cm < 45.0:
                    if self.ref is None:
                        self.ref = (now, r.cm)
                    elif now - self.ref[0] > 2.5:
                        if self.ref[1] - r.cm < 3.0:
                            self.halt(now, r, yaw, "NO PROGRESS")
                        self.ref = (now, r.cm)
                else:
                    self.ref = None
                if self.good_since is None:
                    self.good_since = now
                if now - self.good_since > 2.0:
                    self.attempts = 0
                    self.rescanned = False
            return
        if r.cm <= AVOID_EMERGENCY_CM:
            self.reason = "TOO CLOSE"
            self.hits = 0
            # Already stopped in VERIFY. Do not latch a single return at 95 mm.
            if self.state == "VERIFY" and age > 2.6:
                self.halt(now, r, yaw, "NO SIDE DATA" if len(self.options) < 2 else "BLOCKED")
            return
        # Use only unique readings taken after the stop, never frame counts.
        if r.cm <= START_CM:
            self.reason = "CHECK NEAR"
        if not new or r.t < self.since + 0.14:
            return
        self.hits += 1
        if self.hits < 3 or r.count < 3:
            return
        if r.cm > START_CM:
            self.recheck = False
            if not self.next_look:
                self.next_look = now + 6.0
            self.go("DRIVE", now, r, yaw)
        elif self.state == "VERIFY":
            self.choose(now)
            if not self.turn_budget(now):
                self.halt(now, r, yaw, "BLOCKED")
                return
            if not self.direction:
                self.halt(now, r, yaw, "NO EXIT" if len(self.options) == 2 else "NO SIDE DATA")
                return
            self.attempts += 1
            self.turns.append(now)
            self.go("TURN", now, r, yaw)
        else:
            if self.turn_budget(now):
                self.scan(now, r, yaw)
            else:
                self.halt(now, r, yaw, "BLOCKED")


@dataclass(frozen=True)
class Command:
    t: float = 0.0
    state: str = "STARTUP"
    angles: tuple = HOME
    direction: int = 0
    yaw0: float = 0.0
    pulse: bool = False
    series: int = 0
    burst: float | None = None


def plan_motion(c, r, now, yaw, rate, limp):
    if not 0 <= now - c.t <= 0.20 or not r.at(now) or r.count < 3:
        return 0.0, 0.0
    if c.state == "TURN" and r.cm > AVOID_EMERGENCY_CM and not limp:
        return -c.direction * 21 * TURN_LEFT, c.direction * 21 * TURN_RIGHT
    if c.state != "DRIVE" or r.cm <= AVOID_ENTER_CM:
        return 0.0, 0.0
    slow = r.cm <= SLOW_ZONE_CM or limp
    v = SLOW_SPEED if slow else BASE_SPEED
    gl, gr = (SLOW_LEFT, SLOW_RIGHT) if slow else (LEFT_GAIN, RIGHT_GAIN)
    corr = clip((yaw - c.yaw0) * HOLD_KP + rate * HOLD_KD, -HOLD_MAX, HOLD_MAX) if rate is not None else 0.0
    l = (v + corr) * gl
    rr = (v - corr) * gr
    boost = max(1.0, MIN_MOTOR_CMD / min(l, rr))
    return l * boost, rr * boost


class Drive:
    # picarx 2.0.5 uses floor(abs(cmd)/2)+50. Diffuse fractions in PWM units.
    def __init__(self):
        self.vel = [0.0, 0.0]
        self.err = [0.0, 0.0]
        self.last = (0, 0)
        self.dwell = 0.0

    def step(self, pair, now, dt, limp):
        if not all(pair) or any(a * b < 0 for a, b in zip(pair, self.last, strict=True)) or now < self.dwell:
            if any(self.last):
                self.dwell = now + REVERSAL_DWELL_S
            self.vel = [0.0, 0.0]
            self.err = [0.0, 0.0]
            self.last = (0, 0)
            return self.last
        limit = LIMP_MAX_CMD if limp else MAX_MOTOR_CMD
        out = []
        for i, v in enumerate(pair):
            target = clip(abs(v), MIN_MOTOR_CMD, limit)
            self.vel[i] = min(target, max(MIN_MOTOR_CMD, self.vel[i]) + dt * min(SLEW_PER_S, 65.0))
            value = max(MIN_MOTOR_CMD // 2, self.vel[i] / 2) + self.err[i]
            q = clip(round(value), MIN_MOTOR_CMD // 2, limit // 2)
            self.err[i] = clip(value - q, -0.5, 0.5)
            out.append(int(math.copysign(max(MIN_MOTOR_CMD, 2 * q), v)))
        self.last = tuple(out)
        return self.last


class Gimbal:
    def __init__(self):
        self.pos = list(HOME)
        self.velocity = [0.0] * 4
        self.sent = HOME

    def step(self, c, dt):
        out = list(self.sent)
        for i, goal in enumerate(c.angles):
            goal = clip(goal, *LIMITS[i])
            err = goal - self.pos[i]
            vmax = (
                (AVOID_CAM_DEG_S if c.state in ("LEFT", "RIGHT", "VERIFY") else CAM_MAX_DEG_S)
                if i < 2
                else GUN_MAX_DEG_S
            )
            if rt.bench:
                vmax = min(vmax, 35.0)
            acc = 440.0
            want = math.copysign(min(vmax, math.sqrt(2 * acc * abs(err))), err)
            self.velocity[i] += clip(want - self.velocity[i], -acc * dt, acc * dt)
            delta = dt * self.velocity[i]
            if abs(err) < 0.04 or (delta * err >= 0 and abs(delta) >= abs(err)):
                self.pos[i] = goal
                self.velocity[i] = 0.0
            else:
                self.pos[i] = clip(self.pos[i] + delta, *LIMITS[i])
            if abs(self.pos[i] - self.sent[i]) >= MIN_ANGLE_CHANGE or self.velocity[i] == 0:
                out[i] = round(self.pos[i], 1)
        return tuple(out)


# network.rpk from this robot uses a post-processed set of boxes.
# Keep the old XYXY convention unless a different layout is explicitly configured.
BOX_ORDER_YX = os.getenv("BOX_ORDER", "xyxy").lower() == "yxyx"


@dataclass
class Vision:
    status: str = "NO TENSOR"
    cls: int = -1
    score: float = 0.0
    raw_count: int = 0
    preview: tuple | None = None
    note: str = ""
    box_wh: str = ""
    raw_box: tuple | None = None
    small: tuple | None = None
    target_peak: float = 0.0
    observations: tuple = ()  # Passive check only, never motion input


def parse_detections(imx500, metadata, width, height, in_w, in_h, threshold, anchor, diag=None, roi=None, image=None):
    if diag is None:
        diag = Vision()
    if "CnnOutputTensor" not in metadata:
        return []
    outputs = imx500.get_outputs(metadata, add_batch=True)
    if outputs is None:
        return []
    boxes, scores, classes, padded = optics.unpack_outputs(outputs)
    diag.status = "EMPTY"
    n = diag.raw_count = len(scores)
    if not n:
        diag.note = "COUNT ZERO / PADDED" if padded else "COUNT ZERO"
        return []
    top = int(np.argmax(scores[:n]))
    diag.score, diag.cls = float(scores[top]), int(classes[top])
    ids = np.flatnonzero((classes[:n] == TARGET_CLASS_ID) & (scores[:n] > 0))
    if not len(ids):
        diag.status = "OTHER CLASS" if diag.score else "EMPTY"
        diag.note = diag.status if diag.score else "ZERO SCORES"
        return []
    strongest = int(ids[np.argmax(scores[ids])])
    diag.target_peak = float(scores[strongest])
    diag.raw_box = tuple(round(float(v), 5) for v in boxes[strongest])
    diag.status = "BOX FILTER" if diag.target_peak >= threshold else "LOW SCORE"
    if BOX_ORDER_YX:
        boxes = boxes[:, [1, 0, 3, 2]]
    # Normalize each box separately. Map passive survey crops back to the full HUD.
    if in_w <= 0 or in_h <= 0:
        raise ValueError("invalid IMX input size")
    # Weak observations are available only to the passive, camera-only tracker.
    floor = min(threshold, PREVIEW_CONF, 0.25) if rt.check else min(threshold, PREVIEW_CONF)
    ids = ids[(scores[ids] >= floor) | (ids == strongest)]
    observations = []
    pixels = np.max(boxes[ids], axis=1) > 1.5
    if np.any(pixels):
        boxes = boxes.copy()
        boxes[ids[pixels]] /= np.array([in_w, in_h, in_w, in_h])
    ox, oy, rw, rh = roi if roi is not None else (0, 0, width, height)
    result = []
    for i in ids:
        b = boxes[i]
        if b.min() < -0.08 or b.max() > 1.08:
            if i == strongest:
                diag.note = "OUTSIDE"
            continue
        coords = np.clip(b, 0, 1) * [rw, rh, rw, rh] + [ox, oy, ox, oy]
        x, y, x2, y2 = np.rint(np.clip(coords, 0, [width, height, width, height])).astype(int).tolist()
        w, h = x2 - x, y2 - y
        cx, cy = x + 0.5 * w, y + 0.38 * h
        score = float(scores[i])
        box = (x, y, w, h, cx, cy, score)
        if w <= 0 or h <= 0:
            reason = "REVERSED"
        elif w < MIN_BOX_W or h < MIN_BOX_H:
            reason = "TOO SMALL"
        elif not MIN_BOX_ASPECT < h / w < MAX_BOX_ASPECT:
            reason = "ASPECT"
        elif w >= MAX_BOX_WIDTH_FRAC * width or w * h > MAX_BOX_AREA_FRAC * width * height:
            reason = "TOO LARGE"
        else:
            reason = optics.box_issue(x, y, w, h, (ox, oy, rw, rh), image, (width, height))
        if i == strongest:
            diag.box_wh = f"{w}x{h}"
            diag.note = reason or ("WEAK" if score < threshold else "SIZE OK")
        if reason:
            # A small box can be useful to an observer, never to the actuators.
            if (reason == "TOO SMALL" and score >= PREVIEW_CONF and w >= 8 and h >= 16
                    and 0.65 < h / w < 5 and (diag.small is None or score > diag.small[-1])):
                diag.small = box
            continue
        if rt.check:
            observations.append(optics.Box(x, y, w, h, score))
        if score >= PREVIEW_CONF and (diag.preview is None or score > diag.preview[-1]):
            diag.preview = box
        if score < threshold:
            continue
        rank = score
        diag.status = "ANCHOR"
        if anchor is not None:
            d = math.hypot(cx - anchor[0], cy - anchor[1])
            gate = clip(0.60 * anchor[2], 26.0, 80.0)
            if d > gate or not 0.58 < h / anchor[2] < 1.72:
                continue
            rank -= 0.32 * d / gate
        result.append((rank, box))
    if observations:
        diag.observations = tuple(optics.deduplicate(observations))
    if result:
        diag.status = "BOX"
    return result


class Tracker:
    def __init__(self):
        self.anchor = None
        self.locked = False
        self.count = 0
        self.lost = 0
        self.steady = 0
        self.series = 0
        self.last_seen = 0.0
        self.lock_time = None
        self.timed_out = False
        self.start = None
        self.pan_hold = self.tilt_hold = False
        self.angles = HOME
        self.bbox = None
        self.score = 0.0
        self.done = False

    def update(self, candidates, now, pose, stopped, w, h, r):
        best = max(candidates, key=lambda e: e[0])[1] if candidates else None
        self.bbox = None
        self.score = 0.0
        self.lost += 1
        if self.start is not None and (self.start == rt.cancelled_burst or now - self.last_seen >= 0.12):
            self.done = True
            return False
        if self.locked and self.start is None and now - self.lock_time > 3.5:
            self.timed_out = True
            self.done = True
            return False
        if best is None:
            self.steady = 0
            if not self.locked:
                self.__init__()
            elif self.start is not None or self.lost > TARGET_MEMORY_FRAMES or now - self.last_seen > 0.32:
                self.done = True
            return False
        if self.last_seen and now - self.last_seen > 0.12:
            self.steady = 0
        if self.last_seen and now - self.last_seen > 0.26:
            if self.locked:
                self.done = True
                return False
            self.__init__()
        self.last_seen = now
        self.lost = 0
        x, y, bw, bh, cx, cy, self.score = best
        raw_error = math.hypot(cx / (w * 0.5) - 1, cy / (h * 0.5) - 1)
        if self.anchor is not None:
            ax, ay, ah = self.anchor
            cx, cy, bh_avg = 0.55 * cx + 0.45 * ax, 0.55 * cy + 0.45 * ay, 0.25 * bh + 0.75 * ah
        else:
            bh_avg = bh
        self.anchor = (cx, cy, bh_avg)
        self.bbox = (x, y, bw, bh, cx, cy)
        self.count += 1
        need = max(3, ACQUIRE_CONFIRM_FRAMES - (self.score >= CONF_FAST_ACQUIRE))
        if not self.locked:
            if self.count < need:
                return False
            self.locked = True
            self.lock_time = now
            self.angles = pose
        cp, ct, gp, gt = pose
        ex, ey = cx / (w * 0.5) - 1, cy / (h * 0.5) - 1
        self.pan_hold = abs(ex) < (AIM_DEADZONE_OUT if self.pan_hold else AIM_DEADZONE_IN)
        self.tilt_hold = abs(ey) < (AIM_DEADZONE_OUT if self.tilt_hold else AIM_DEADZONE_IN)
        p = cp if self.pan_hold else cp + ex * FOV_PAN * 0.5 * INVERT_PAN * FOLLOW_GAIN
        t = ct if self.tilt_hold else ct + ey * FOV_TILT * 0.5 * INVERT_TILT * FOLLOW_GAIN
        # Pose includes the timestamp of the latest pan/tilt write (same angles can recur).
        ready = (r.sight_reason(now, rt.view) == "OK" and pose[:2] == rt.view[:2]
                 and not rt.tof_fault and not rt.power.limp and not rt.power.halt)
        if r.series != self.series:
            self.steady = 0
            self.series = r.series
            if self.start is not None:
                self.done = True
                return False
        near = max(0.0, 45.0 - r.sight_cm) * 0.08 if ready else 0.0
        desired = (
            p,
            t,
            HOME[2] + p - HOME[0] + bh_avg * GUN_PARALLAX_PAN,
            HOME[3] + t - HOME[1] + bh_avg * 0.055 + near,
        )
        self.angles = tuple(clip(a, *lim) for a, lim in zip(desired, LIMITS, strict=True))
        aligned = (
            stopped
            and ready
            and raw_error < LOCK_ERR_MAX
            and all(abs(a - b) < 0.01 for a, b in zip(self.angles, desired, strict=True))
            and max(abs(p - cp), abs(t - ct)) < 0.45
            and max(abs(desired[2] - gp), abs(desired[3] - gt)) <= GUN_ALIGN_TOL_DEG
            and math.hypot(ex, ey) < LOCK_ERR_MAX
            and self.score >= CONF_ACQUIRE
        )
        if not aligned:
            self.steady = 0
            if self.start is not None:
                self.done = True
            return False
        self.steady += 1
        if self.steady < LOCK_ON_FRAMES:
            return False
        if self.start is None:
            self.start = now
        if now - self.start >= BURST_TIME:
            self.done = True
        return not self.done


class Runtime:
    def __init__(self):
        self.command = Command()
        self.sample = Range()
        self.pose = HOME
        self.view = (HOME[0], HOME[1], clock())
        self.motors = (0, 0)
        self.stopped_at = clock()
        self.yaw = 0.0
        self.real = False
        self.power = PowerMonitor()
        self.heading = HeadingEstimator()
        self.io_time = 0.0
        self.armed = False
        self.pulse_start = None
        self.simulated = False
        self.cancelled_burst = None
        self.vision_only = False
        self.survey = False
        self.require_target = False
        self.error = ""
        self.rows = queue.Queue(128)
        self.start = clock()
        self.writer = None
        self.writer_stop = threading.Event()
        self.tof_fault = ""
        self.check = False
        self.reference_cm = None
        self.bench = False
        self.probe = False
        self.release_errors = set()


rt = Runtime()
ROBOT_STATE = "STARTUP"
avoid_substate = "NONE"
target_locked = False


def stage(message):
    # Leave a durable breadcrumb even if power is lost before the first CSV row.
    print("[START/STOP]", message, flush=True)
    if LOG_ENABLED:
        try:
            os.makedirs(LOG_DIR, exist_ok=True)
            with open(os.path.join(LOG_DIR, "startup_v56.log"), "a", encoding="utf8") as log:
                print(time.strftime("%F %T"), os.getpid(), message, file=log, flush=True)
                os.fsync(log.fileno())
        except OSError as ex:
            print("[LOG]", ex, flush=True)


def boot_info():
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        boot = "unknown"
    try:
        data = Path("/proc/device-tree/chosen/power/power_reset").read_bytes()
        reset = hex(int.from_bytes(data, "big")) if len(data) == 4 else "unknown"
    except OSError:
        reset = "unavailable"
    info = f"boot_id={boot} power_reset={reset}"
    if reset.startswith("0x"):
        names = ("OVER_VOLTAGE", "UNDER_VOLTAGE", "OVER_TEMP", "ENABLE", "WATCHDOG")
        flags = [name for i, name in enumerate(names) if int(reset, 16) & (1 << i)]
        if flags:
            info += " PMIC_LAST_RESET=" + ",".join(flags) + " (boot history)"
    return info


AXIS_PINS = ("P1", "P0", "P2", "P3")


def track_driver():
    # Picarx 2.0.5 constructor writes steering to P2 and swapped camera centers.
    # Bind just its two motor methods to the actual motor pins, without those writes.
    from picarx import Picarx
    from robot_hat import Pin, PWM
    import ast

    class Tracks:
        set_motor_speed = Picarx.set_motor_speed
        stop = Picarx.stop

    tracks = Tracks()
    tracks.cali_dir_value = [1, 1]
    config = Path(Picarx.CONFIG)
    if config.exists():
        for line in config.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "picarx_dir_motor":
                signs = ast.literal_eval(value.strip())
                if len(signs) != 2 or any(x not in (-1, 1) for x in signs):
                    raise ValueError("invalid picarx_dir_motor")
                tracks.cali_dir_value = list(signs)
    tracks.cali_speed_value = [0, 0]
    tracks.motor_direction_pins = [Pin("D4"), Pin("D5")]
    tracks.motor_speed_pins = [PWM("P13"), PWM("P12")]
    tracks.stop()
    for pin in tracks.motor_speed_pins:
        pin.period(Picarx.PERIOD)
        pin.prescaler(Picarx.PRESCALER)
    tracks.stop()
    return tracks


def init_hardware():
    global px, servos
    if rt.check:
        raise RuntimeError("sensor checks cannot initialize hardware")
    from robot_hat import Servo, device

    if not all(lo <= a <= hi for a, (lo, hi) in zip(HOME, LIMITS, strict=True)):
        raise ValueError("invalid servo center")
    if not rt.bench:
        stage("HAT reset")
        device.reset_mcu()
        time.sleep(0.25)
        px = track_driver()
    # P2 and the stuck P3 never receive a centre command or an angle.
    # Explicit --release can still zero their PWM without setting a position.
    axes = []
    for pin, a in zip(AXIS_PINS[:2], HOME[:2], strict=True):
        if not running or rt.power.halt:
            raise RuntimeError("startup interrupted")
        stage(f"center {pin} {a}")
        servo = Servo(pin)
        axes.append(servo)
        servos = tuple(axes)  # allow cleanup even if the next write raises
        servo.angle(a)
        time.sleep(0.25)
    rt.view = (HOME[0], HOME[1], clock())


def release_axes(axes=None):
    """Explicit release uses only P0..P3. No angle, HAT reset, camera or drive."""
    if axes is None:
        from robot_hat import PWM
    pins = AXIS_PINS if axes is None else AXIS_PINS[:len(axes)]
    for i, pin in enumerate(pins):
        try:
            channel = PWM(pin) if axes is None else axes[i]
            channel.pulse_width(0)
            rt.release_errors.discard(pin)
        except Exception as ex:
            rt.release_errors.add(pin)
            print(f"[RELEASE FAILED] {pin}: {ex!r}", flush=True)
    if not rt.release_errors:
        print("[STOP] PWM off:", *pins, flush=True)
    return not rt.release_errors


def cleanup_hardware():
    global servos
    # Do not wait forever for a worker that has failed inside the bus driver.
    if not hw_lock.acquire(timeout=0.18):
        print("[FAULT] I2C busy. Cut actuator power!", flush=True)
        return
    try:
        for action in (
            lambda: shooter_pwm.pulse_width_percent(0) if shooter_pwm is not None else None,
            lambda: px.set_motor_speed(MOTOR_LEFT_ID, 0) if px is not None else None,
            lambda: px.set_motor_speed(MOTOR_RIGHT_ID, 0) if px is not None else None,
            lambda: px.stop() if px is not None else None,
        ):
            try:
                action()
            except Exception as e:
                print("[STOP FAILED]", e, flush=True)
        # A neutral angle still holds torque. Stop the pulses on every initialized pin.
        if servos and release_axes(servos):
            servos = ()
        rt.motors = (0, 0)
        rt.pulse_start = None
        rt.simulated = False
    finally:
        hw_lock.release()


def handle_stop_signal(sig, frame):
    global running
    running = False


def fail(reason):
    global running
    running = False
    if not rt.error:
        rt.error = reason
        print("[STOP]", reason, flush=True)


def guarded(fn):
    try:
        fn()
    except Exception as ex:
        fail(f"{fn.__name__}: {ex!r}")
        cleanup_hardware()
        traceback.print_exc()


def spawn(fn):
    t = threading.Thread(target=guarded, args=(fn,), daemon=True, name=fn.__name__)
    t.start()
    return t


def tof_reader_loop():
    # Never reuse a clear sample across a bus error or restart. Serial stays monotonic.
    filt = RangeFilter()
    restarts = 0
    while running:
        i2c = None
        try:
            i2c = busio.I2C(board.SCL, board.SDA)
            sensor = adafruit_vl53l0x.VL53L0X(i2c, io_timeout_s=0.20)
            sensor.measurement_timing_budget = 33000
            good = 0
            while running:
                before = rt.view
                start = clock()
                mm, code, sig, bg = read_tof(sensor)
                rt.sample = filt.feed(mm, start, clock(), before, rt.view, code, sig, bg)
                good += 1
                if good >= 3:
                    rt.tof_fault = ""
                if good >= 30:
                    restarts = 0
                time.sleep(0.018)
        except (OSError, RuntimeError, ValueError, TimeoutError) as ex:
            now = clock()
            rt.sample = filt.feed(None, now, now, rt.view, rt.view, None)
            restarts += 1
            rt.tof_fault = "TOF BUS"
            print(f"[ToF] reset {restarts}: {ex!r}", flush=True)
            if restarts > 3:
                raise
        finally:
            if i2c is not None:
                i2c.deinit()
        if running:
            time.sleep(0.4 * restarts)


def healthy(now):
    pm = rt.power
    return (
        running
        and not rt.error
        and not pm.halt
        and (not pm.available or (pm.last_sample > 0 and now - pm.last_sample < 4.0))
        and (not rt.armed or now - rt.command.t < WATCHDOG_TIMEOUT_S)
    )


def watchdog_loop():
    while running:
        time.sleep(0.04)
        if not running:
            cleanup_hardware()
            return
        now = clock()
        pulse = rt.pulse_start
        if rt.armed and running:
            if now - rt.io_time > 0.30:
                fail("HAT control timeout")
            elif now - rt.command.t >= WATCHDOG_TIMEOUT_S:
                fail("frame timeout")
            elif not healthy(now) and running:
                fail("power monitor fault")
        if pulse is not None and now - pulse > SHOOTER_MAX_ON_S:
            fail("P4 timeout")
        if not running:
            cleanup_hardware()


def set_shooter(on, now):
    # Disabled while P3 is blocked. Even a legacy request cannot write PWM.
    rt.simulated = False
    rt.pulse_start = None


def pulse_allowed(c, r, now, stationary):
    # Re-evaluate with current data at the HAT, even between two camera frames.
    return (
        c.pulse and c.state == "ENGAGE" and c.burst is not None
        and c.burst != rt.cancelled_burst and 0 <= now - c.burst < BURST_TIME
        and rt.armed and not rt.check and healthy(now) and not rt.power.limp
        and not rt.tof_fault and not any(rt.motors) and now - rt.stopped_at > 0.18
        and stationary and c.series == r.series and r.sight_reason(now, rt.view) == "OK"
        and 0 <= now - c.t < 0.12
    )


def movement_thread_loop():
    # Single writer for the HAT. No frame capture, HTTP, logging or ToF sleeps here.
    gov = Drive()
    gimbal = Gimbal()
    prev = clock()
    while running:
        now = clock()
        dt = clip(now - prev, 0.001, 0.06)
        prev = now
        dy, rate, real = rt.heading.step(dt, *rt.motors)
        rt.real = real
        if real or rt.motors[0] * rt.motors[1] < 0:
            rt.yaw += dy
        c = rt.command
        r = rt.sample
        safe = (not rt.bench and not rt.check and not rt.tof_fault and healthy(now)
                and rt.armed and 0 <= now - c.t < 0.18)
        if safe and c.state == "DRIVE" and real and abs(rt.yaw - c.yaw0) > 19:
            fail("heading deviation")
            break
        # A reading can still look fresh after a subsequent command moved the camera.
        view_ready = not TOF_ON_TURRET or (r.view == rt.view and r.t >= rt.view[2] + CAM_SETTLE_S)
        pair = plan_motion(c, r, now, rt.yaw, rate, rt.power.limp) if safe and view_ready else (0.0, 0.0)
        motors = gov.step(pair, now, dt, rt.power.limp)
        responsive = healthy(now) and not rt.tof_fault and c.state not in ("WAIT_AI", "WAIT_TOF")
        angles = gimbal.step(c, dt) if responsive else gimbal.sent
        if not responsive:
            gimbal.pos[:] = gimbal.sent
            gimbal.velocity[:] = [0.0] * 4
        stationary = angles[:2] == gimbal.sent[:2] and all(
            abs(a - b) <= GUN_ALIGN_TOL_DEG for a, b in zip(angles[2:], c.angles[2:], strict=True)
        )
        pulse = pulse_allowed(c, r, now, stationary)
        with hw_lock:
            if not running:
                break
            if any(motors):
                latest = rt.sample
                # Recheck after I/O contention. A fresh stop must beat an old drive decision.
                if (c is not rt.command or not healthy(clock()) or rt.tof_fault
                        or (TOF_ON_TURRET and latest.view != rt.view)
                        or not all(plan_motion(c, latest, clock(), rt.yaw, rate, rt.power.limp))):
                    motors = gov.step((0, 0), clock(), dt, rt.power.limp)
            if not pulse:
                set_shooter(False, now)
            if motors != rt.motors:
                px.set_motor_speed(MOTOR_LEFT_ID, motors[0] * MOTOR_LEFT_DIR)
                px.set_motor_speed(MOTOR_RIGHT_ID, motors[1] * MOTOR_RIGHT_DIR)
                if not any(motors):
                    rt.stopped_at = clock()
                rt.motors = motors
            for i, servo in enumerate(servos[:2]):
                if angles[i] != gimbal.sent[i]:
                    servo.angle(angles[i])
            if angles[:2] != gimbal.sent[:2]:
                rt.view = (*angles[:2], clock())
            gimbal.sent = angles
            rt.pose = (*angles[:2], *rt.pose[2:])  # Never report a virtual axis as moved.
            if c.pulse:
                current = rt.command
                send = (pulse and current.burst == c.burst
                        and pulse_allowed(current, rt.sample, clock(), stationary))
                if not send:
                    rt.cancelled_burst = c.burst
                set_shooter(send, clock())
            rt.io_time = clock()
        time.sleep(max(0.001, 0.02 - (clock() - now)))


def log_loop():
    try:
        logger = CsvLogger(LOG_DIR, LOG_MAX_BYTES, LOG_KEEP_FILES)
    except OSError as ex:
        print("[CSV]", ex)
        return
    try:
        while not rt.writer_stop.is_set() or not rt.rows.empty():
            try:
                row = rt.rows.get(timeout=0.15)
            except queue.Empty:
                continue
            logger.write(row)
    finally:
        logger.close()


class TiltProbe:
    """Finite, supervised servo survey. Samples are for diagnosis only."""

    STOPS = (
        ("LEVEL", 0, 0), ("UP", 0, -8), ("DOWN", 0, 5), ("CENTER", 0, 0),
        ("LEFT23", RECHECK_DEG, 0), ("LEFT43", SCAN_DEG, 0),
        ("RIGHT23", -RECHECK_DEG, 0), ("RIGHT43", -SCAN_DEG, 0), ("BACK", 0, 0),
    )

    def __init__(self):
        self.done = False
        self.phase = ""
        self.index = 0
        self.since = 0.0
        self.samples = []
        self.last = 0
        self.summary = {}
        self.goal = HOME

    def begin(self, now):
        self.phase, pan, tilt = self.STOPS[self.index]
        self.since = now
        self.samples.clear()
        self.goal = (HOME[0] + pan, HOME[1] + tilt, *HOME[2:])
        self.deadline = now + max(abs(a-b) for a,b in zip(self.goal[:2], rt.pose[:2])) / 35 + 2.1

    def step(self, now, r, nav):
        if self.done or not (rt.bench and rt.probe and DRY_RUN and TOF_ON_TURRET):
            return False
        if rt.tof_fault or any(rt.motors) or rt.power.limp or rt.power.halt:
            self.done = True
            self.phase = ""
            self.goal = HOME
            fail("probe interrupted")
            return False
        if not self.phase:
            self.begin(now)
        pan, tilt, moved = rt.view
        if (r.serial > self.last and r.t >= max(self.since, moved) + CAM_SETTLE_S
                and 0 <= now - r.t < TOF_STALE_S
                and abs(pan - self.goal[0]) < 0.4 and abs(tilt - self.goal[1]) < 0.4):
            self.last = r.serial
            value = r.raw if r.view == rt.view and r.code == RANGE_COMPLETE and r.sight_cm is not None else None
            self.samples.append(value)
        if len(self.samples) >= 11 or now >= self.deadline:
            good = [v for v in self.samples if tof_to_cm(v) is not None]
            self.summary[self.phase] = median(good) if len(good) >= 8 else None
            print(f"[PROBE] {self.phase} cmd={self.goal[:2]} usable={len(good)}/{len(self.samples)} "
                  f"median_mm={self.summary[self.phase]} raw={self.samples}", flush=True)
            self.index += 1
            if self.index == len(self.STOPS):
                self.phase = ""
                self.goal = HOME
                self.done = True
                print("[PROBE] mm", self.summary, flush=True)
            else:
                self.begin(now)
        return True


def output_status():
    if rt.pulse_start is not None:
        return "ON"
    if rt.simulated:
        return "SIMULATED"
    if rt.check or rt.bench or DRY_RUN:
        return "OFF"
    return "IDLE"


class Pipeline:
    def __init__(self):
        self.nav = Navigation()
        self.track = Tracker()
        self.cool = 0.0
        self.warm = None
        self.last_ts = None
        self.last = 0.0
        self.fps = 0.0
        self.last_print = None
        self.last_jpeg = 0.0
        self.probe = TiltProbe()
        self.vision = Vision()
        self.sample = Range()
        self.last_diag = None
        self.printed_at = -10.0
        self.warm_sweep = None
        self.shape_time = -1.0
        self.shapes = ()
        self.shape_seen = self.shape_checks = 0
        self.shape_pose = None
        self.survey_roi = None
        self.check_anchor = None
        self.observer = optics.Tracker()

    def resume_navigation(self, now, r):
        # No side choices or clearance from before visual tracking can authorize motion.
        n = self.nav
        n.options.clear()
        n.measured_at.clear()
        n.direction = 0
        n.recheck = True
        n.go("HALT" if n.state == "HALT" else "CENTER", now, r, rt.yaw)

    def warm_angle(self, now, r, candidates):
        # One small scan only if initial front samples are clear. End early for a box.
        age = now - self.warm
        if candidates or self.vision.preview or rt.power.limp or rt.probe:
            self.warm_sweep = False
        if self.warm_sweep is None and age >= 0.35:
            self.warm_sweep = r.at(now) and r.count >= 3 and r.cm >= CLEAR_CM
        if self.warm_sweep and age < 2.55:
            return 12.0 * math.sin(2 * math.pi * (age - 0.35) / 2.2)
        return 0.0

    def update(self, now, imx, meta, w, h, in_w, in_h, image=None):
        global ROBOT_STATE, avoid_substate, target_locked
        if self.warm is None:
            self.warm = self.nav.since = now
        if self.last:
            elapsed = now - self.last
            if elapsed >= WATCHDOG_TIMEOUT_S:
                raise TimeoutError("late frame")
            inst = 1 / max(0.001, elapsed)
            self.fps = 0.9 * self.fps + 0.1 * inst if self.fps else inst
        self.last = now
        stamp = meta.get("SensorTimestamp")
        if stamp is not None and self.last_ts is not None and stamp <= self.last_ts:
            raise ValueError("stale camera frame")
        self.last_ts = stamp
        nav = self.nav
        tr = self.track
        r = rt.sample
        state = nav.state
        pose = rt.pose
        pulse = False
        reason = "OK"
        self.sample = r
        # Keep inference visible on the HUD while the motion interlock is active.
        self.vision = Vision()
        try:
            candidates = parse_detections(
                imx,
                meta,
                w,
                h,
                in_w,
                in_h,
                CONF_MAINTAIN if tr.locked else CONF_ACQUIRE,
                self.check_anchor if rt.check else tr.anchor,
                self.vision,
                self.survey_roi if rt.survey and rt.check else None,
                image,
            )
        except (ValueError, IndexError, TypeError, OverflowError) as ex:
            if self.last_diag != str(ex):
                print("[IMX] invalid output:", ex, flush=True)
                self.last_diag = str(ex)
            self.vision.status = "BAD OUTPUT"
            candidates = []
        invalid = self.vision.status in ("NO TENSOR", "BAD OUTPUT") or bool(rt.tof_fault)
        angles = HOME
        if rt.check:
            # No servos in this mode. Never pretend we measured a side ray.
            state = "CHECK"
            # Compare successive boxes around the same object when scores of two figures cross.
            self.check_anchor = None
            if candidates:
                box = max(candidates, key=lambda item: item[0])[1]
                self.check_anchor = (box[4], box[5], box[3])
            if self.vision.status in ("NO TENSOR", "BAD OUTPUT"):
                self.observer = optics.Tracker()
            else:
                self.observer.step(self.vision.observations, now)
            reason = self.vision.status if rt.vision_only else r.quality(now)
        elif invalid:
            if tr.start is not None:
                self.cool = now + POST_KILL_COOLDOWN
            tr.__init__()
            self.probe.phase = ""
            self.resume_navigation(now, r)
            state = "WAIT_TOF" if rt.tof_fault else "WAIT_AI"
            reason = rt.tof_fault or self.vision.status
            angles = pose
        elif now - self.warm < WARMUP_S:
            state = "SCAN_WARMUP"
            reason = "WARMUP"
            angles = (HOME[0] + self.warm_angle(now, r, candidates), *HOME[1:])
        elif rt.bench and rt.probe:
            self.probe.step(now, r, nav)
            state = "PROBE"
            reason = self.probe.phase or ("DONE" if self.probe.done else "WAIT")
            angles = self.probe.goal
        else:
            # A blocked path does not mean the camera stopped seeing the figurine.
            # Pause the chassis AND the sweep on the first valid candidate.
            was_tracking = bool(tr.count)
            was_locked = tr.locked
            blocked = nav.state == "HALT" and nav.reason not in RECOVERABLE
            can_track = (not blocked and nav.state != "TURN" and not rt.power.limp and now >= self.cool)
            if can_track:
                pulse = tr.update(
                    candidates, now, pose, not any(rt.motors) and now - rt.stopped_at > 0.18, w, h, r
                )
            else:
                if tr.start is not None:
                    self.cool = now + POST_KILL_COOLDOWN
                tr.__init__()
            if tr.done:
                fired_or_timeout = tr.start is not None or tr.timed_out
                self.cool = now + (POST_KILL_COOLDOWN if fired_or_timeout else POST_LOST_COOLDOWN)
                tr.__init__()
                pulse = False
            if tr.locked:
                state, angles = "ENGAGE", tr.angles
                range_reason = r.sight_reason(now, rt.view)
                reason = "LOST" if tr.bbox is None else ("LOCK" if range_reason == "OK" else range_reason)
            elif tr.count:
                state, angles = "ACQUIRE", pose
                reason = f"CONFIRM {tr.count}"
            else:
                if was_tracking:
                    if not was_locked and nav.state in ("LEFT", "RIGHT", "VERIFY"):
                        # No chassis movement or tracking correction in ACQUIRE. Stay stopped,
                        # resume the unfinished sweep and require new measurements.
                        nav.last, nav.hits = r.serial, 0
                        nav.choose(now)
                        if nav.state in ("LEFT", "RIGHT"):
                            # The timeout must run even on alternating hit/miss frames.
                            nav.step(now, r, rt.yaw, rt.real)
                        elif now - nav.since > 2.6:
                            nav.halt(now, r, rt.yaw, "BLOCKED")
                    else:
                        self.resume_navigation(now, r)
                if now < self.cool and candidates:
                    # Do not resume patrol toward a still-visible figurine during cooldown.
                    state, reason, angles = "COOLDOWN", "WAIT", pose
                else:
                    if not was_tracking:
                        nav.step(now, r, rt.yaw, rt.real)
                    state, reason = nav.state, nav.reason
                    angles = (HOME[0] + nav.angle(now), *HOME[1:])
        # Passive boxes never enter the control path.
        if not tr.locked and not tr.count:
            tr.bbox, tr.score = None, 0.0
            if candidates:
                best = max(candidates, key=lambda e: e[0])[1]
                tr.bbox, tr.score = best[:6], best[6]
        target_locked = tr.locked
        avoid_substate = state if state in ("LEFT", "RIGHT", "VERIFY", "TURN") else "NONE"
        ROBOT_STATE = "AVOID" if avoid_substate != "NONE" else ("PATROL" if state == "DRIVE" else state)
        if not r.fresh(now) and state in ("CENTER", "DRIVE", "VERIFY", "TURN"):
            reason = r.quality(now)
        if state == "CENTER" and r.at(now) and r.cm <= AVOID_EMERGENCY_CM:
            reason = "TOO CLOSE / CHECK TOF"
        if rt.power.limp:
            reason = "POWER LIMIT"
        rt.command = Command(now, state, angles, nav.direction, nav.yaw0, pulse, r.series, tr.start)
        elapsed_print = now - self.printed_at
        if (
            self.last_print is None
            or state != self.last_print[0]
            or elapsed_print >= (15 if state == "HALT" else 3)
            or ((state, reason) != self.last_print and elapsed_print >= 1)
        ):
            print(
                f"[v5.7] {state} {reason} | ToF {r.cm} raw {r.raw} "
                f"{r.quality(now)} code={r.code} n={r.count} | {self.fps:.1f} fps"
                f" | IMX {self.vision.status} top {self.vision.cls}:{self.vision.score:.2f}"
                f" n={self.vision.raw_count} {self.vision.note} {self.vision.box_wh} accepted {tr.score:.2f}"
                f" | sight={r.sight_cm} P4={output_status()}",
                flush=True,
            )
            self.printed_at = now
            self.last_print = (state, reason)
        return reason

    def publish(self, now, img, reason):
        global telemetry, shared_frame_id, shared_jpeg_bytes
        tr = self.track
        r = self.sample
        pm = rt.power
        left, right = rt.motors
        valid = r.fresh(now)
        front = r.at(now)
        fired = rt.pulse_start is not None
        preview = (self.vision.preview or self.vision.small) if not tr.bbox and not tr.locked else None
        age = max(0, int((now - r.t) * 1000)) if r.serial else -1
        # The HUD is downstream of rt.command. Never feed a visual hint into control.
        if (not DRY_RUN or tr.bbox or tr.locked or preview or not (rt.check or hud_clients)
                or any(rt.motors) or img is None or now - rt.view[2] < CAM_SETTLE_S):
            self.shapes = ()
        elif now - self.shape_time >= 0.25:
            self.shape_time, self.shape_pose = now, rt.view
            self.shapes = light_shapes(img)
            self.shape_checks += 1
            self.shape_seen += int(bool(self.shapes))
        elif self.shape_pose != rt.view:
            self.shapes = ()
        hud = dict(
            shapes=self.shapes,
            state=ROBOT_STATE,
            substate=avoid_substate,
            tof_cm=r.cm if valid else -1.0,
            tof_ok=valid,
            yaw=round(rt.yaw - self.nav.yaw0, 2),
            yaw_src="gyro" if rt.real else "cmd",
            cam_pan=rt.pose[0],
            fps=round(self.fps, 1),
            locked=tr.locked,
            firing=fired,
            simulated=rt.simulated,
            p4=output_status(),
            preview=preview,
            preview_small=bool(preview and self.vision.preview is None),
            raw_count=self.vision.raw_count,
            sight_cm=r.sight_cm,
            sight_status=r.sight_reason(now, rt.view),
            sight_count=r.sight_count,
            nav_state=self.nav.state,
            nav_reason=self.nav.reason,
            scan_deg=self.nav.span, left_cm=self.nav.options.get(1), right_cm=self.nav.options.get(-1),
            detection_note=self.vision.note, box_wh=self.vision.box_wh,
            dry_run=DRY_RUN,
            lock_frames=tr.steady,
            target=tr.bbox,
            score=tr.score,
            warnings=[] if reason in ("OK", "LOCK", "LOOK") else [reason],
            reason=reason,
            temp_c=pm.temp_c,
            throttled=pm.throttled,
            cmd_l=left,
            cmd_r=right,
            raw_mm=r.raw,
            age_ms=age,
            front=front,
            watchdog_ok=healthy(now),
            stop_cm=AVOID_ENTER_CM,
            mode=rt.command.state,
            bench=rt.bench,
            vision=self.vision.status,
            top_class=self.vision.cls,
            top_score=round(self.vision.score, 3),
            probe=self.probe.phase,
            cam_tilt=rt.pose[1],
            p2=rt.pose[2],
            p3=rt.pose[3],
            tof_serial=r.serial,
            ray_deg=r.ray,
            tof_code=r.code,
            tof_quality=r.quality(now),
            signal_mcps=r.signal_mcps,
            ambient_mcps=r.ambient_mcps,
            tof_streak=r.count,
            acquire_threshold=CONF_ACQUIRE,
            uptime=round(now - rt.start, 1),
        )
        telemetry = hud
        if LOG_ENABLED and not rt.check:
            row = [
                round(time.time(), 3),
                ROBOT_STATE,
                avoid_substate,
                left,
                right,
                hud["tof_cm"],
                r.cm if front else -1,
                hud["yaw"],
                hud["yaw_src"],
                rt.pose[0],
                int(tr.locked),
                int(fired),
                hud["fps"],
                r.raw,
                age,
                round(rt.command.angles[0], 2),
                round(tr.score, 3),
                reason,
                pm.temp_c,
                pm.throttled,
                int(DRY_RUN),
                "5.7",
                r.serial,
                r.ray if r.ray is not None else "",
                hud["cam_tilt"],
                hud["p2"],
                hud["p3"],
                hud["vision"],
                hud["top_class"],
                hud["top_score"],
                hud["probe"],
                r.code,
                hud["tof_quality"],
                r.signal_mcps,
                r.ambient_mcps,
                r.count,
                CONF_ACQUIRE,
                hud["raw_count"], hud["sight_cm"], hud["sight_count"], hud["sight_status"],
                hud["nav_state"], hud["nav_reason"], hud["p4"], int(hud["simulated"]),
                hud["scan_deg"], hud["left_cm"], hud["right_cm"], hud["detection_note"], hud["box_wh"],
            ]
            try:
                rt.rows.put_nowait(row)
            except queue.Full:
                pass
        if (rt.check or hud_clients or shared_jpeg_bytes is None) and now - self.last_jpeg >= 0.040:
            self.last_jpeg = now
            draw_hud(img, hud)
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
            if ok:
                with frame_lock:
                    shared_jpeg_bytes = buf.tobytes()
                    shared_frame_id += 1


def range_check(samples, reference_cm=None):
    """Project diagnostic only. Rejections stay in the denominator."""
    good = [v for v in samples if tof_to_cm(v) is not None]
    required = max(10, math.ceil(0.8 * len(samples)))
    if reference_cm is None:
        return sum(v > 10 * START_CM for v in good) >= required
    expected = reference_cm * 10
    tolerance = max(30, expected * 0.15)
    return sum(abs(v - expected) <= tolerance for v in good) >= required


def report_tof(samples, reference_cm=None):
    # Use the individual raw measurements, not the rolling minimum used to brake.
    values = [r.raw if r.code == RANGE_COMPLETE and r.cm is not None else None for r in samples]
    good = [v for v in values if tof_to_cm(v) is not None]
    codes = Counter(r.code for r in samples)
    signal = [r.signal_mcps for r in samples if r.signal_mcps is not None]
    ambient = [r.ambient_mcps for r in samples if r.ambient_mcps is not None]
    passed = range_check(values, reference_cm)
    if reference_cm is not None:
        label = f"reference={reference_cm}cm " + ("PASS" if passed else "FAIL")
    else:
        label = "CLEAR SAMPLE SET" if passed else "BLOCKED OR UNRELIABLE"
    close = sum(v <= AVOID_EMERGENCY_CM * 10 for v in good)
    free = sum(v > START_CM * 10 for v in good)
    if reference_cm is None and not passed:
        if len(good) < max(10, math.ceil(0.8 * len(values))):
            label = "INSUFFICIENT VALID READINGS"
        elif max(good) <= START_CM*10:
            label = "BLOCKED AT CURRENT ANGLE"
        else:
            label = "INTERMITTENT CLEARANCE"
    print(f"[ToF] {label} usable={len(good)}/{len(samples)} close={close} clear={free} "
          f"start_over_mm={START_CM*10:g} min_mm={min(good, default=None)} max_mm={max(good, default=None)} "
          f"median_mm={median(good) if good else None} raw_codes={dict(codes)} "
          f"signal_mcps={median(signal) if signal else None} "
          f"ambient_mcps={median(ambient) if ambient else None}", flush=True)
    return passed


def check_tof_only():
    # Same device and validation path as navigation, without camera or Robot HAT.
    deadline = clock() + 12
    samples = []
    last = 0
    while running and clock() < deadline and len(samples) < 60:
        r = rt.sample
        if r.serial > last:
            last = r.serial
            samples.append(r)
        time.sleep(0.005)
    ok = report_tof(samples, rt.reference_cm)
    if len(samples) < 60 or not ok:
        fail("incomplete ToF check" if len(samples) < 60 else "ToF check failed")


def sensor_rect(imx):
    rect = imx.config.get("roi")
    if rect is None:
        raise RuntimeError("IMX500 ROI unavailable, use --vision-check")
    return tuple(rect.to_tuple() if hasattr(rect, "to_tuple") else rect)


def set_survey_roi(imx, roi):
    if not (rt.survey and rt.check and rt.vision_only and DRY_RUN):
        raise RuntimeError("ROI change outside passive check")
    imx.set_inference_roi_abs(roi)
    # Some Picamera2 versions print a driver error instead of raising.
    if sensor_rect(imx) != roi:
        raise RuntimeError(f"IMX500 ROI not applied: {roi}")


def survey_rects(full):
    x, y, w, h = full
    if x != 0 or y != 0 or w < 640 or h < 640:
        raise ValueError(f"expected full sensor at start, got {full}")

    def square(side):
        return ((w-side)//2, (h-side)//2, side, side)

    size = min(w, h) // 4 * 4
    return (("FULL", full), ("SQUARE", square(size)), ("ZOOM", square(size//2)), ("BACK", full))


def hud_roi(rect, crop, w, h):
    # All three sensor crops are concentric, invariant under the installed 180° transform.
    x, y, rw, rh = rect
    cx, cy, cw, ch = crop
    if min(cw, ch, rw, rh) <= 0:
        raise ValueError("invalid sensor crop")
    return ((x-cx)*w/cw, (y-cy)*h/ch, rw*w/cw, rh*h/ch)


def run_camera(camera, imx):
    if not rt.survey:
        return run_frames(camera, imx)
    full = sensor_rect(imx)
    trials = survey_rects(full)
    results = []
    try:
        for label, rect in trials:
            if not running:
                break
            set_survey_roi(imx, rect)
            print(f"[ROI] {label} sensor={rect} discard=12", flush=True)
            result = run_frames(camera, imx, rect=rect, full=full)
            if result is None:
                break
            results.append((label, *result))
    finally:
        set_survey_roi(imx, full)
    print("[ROI] (name, peak, consecutive, confirmed, small_frames)", results, flush=True)
    if len(results) != len(trials):
        fail("incomplete vision survey")
    elif rt.require_target and not any(row[3] for row in results):
        fail("no sustained target in any crop")


def check_sensor_age(meta):
    """Use the same sensor clock and units as the IMX500 bench on Linux."""
    stamp = int(meta.get("SensorTimestamp", 0))
    if stamp <= 0:
        raise ValueError("missing SensorTimestamp")
    age = (optics.sensor_clock_ns() - stamp) / 1e9
    if not -0.05 <= age <= optics.STALE:
        raise ValueError(f"camera frame age {age:.3f}s")


def run_frames(camera, imx, rect=None, full=None):
    skip = 12 if rect else 0
    limit = 60 if rect else 120
    notes = Counter()
    best = None
    small = 0
    pipe = Pipeline()
    frames = valid_ai = last_serial = boxes = previews = longest = 0
    consecutive = 0
    anchor = None
    confirmed = False
    confirmed_frames = 0
    statuses = Counter()
    peak = 0.0
    ranges = []
    in_w, in_h = imx.get_input_size()
    print(f"[IMX] input {in_w}x{in_h} | class {TARGET_CLASS_ID} | first frame may take several minutes")
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        while running:
            future = pool.submit(camera.capture_request)
            deadline = clock() + (CAMERA_TIMEOUT_S if rt.armed else CAMERA_FIRST_FRAME_TIMEOUT_S)
            while not future.done():
                concurrent.futures.wait([future], timeout=0.08)
                if not future.done() and (not running or clock() > deadline):
                    if running:
                        fail("camera timeout")
                    return
            request = future.result()
            try:
                meta = request.get_metadata()
                img = cv2.cvtColor(request.make_array("main"), cv2.COLOR_RGB2BGR)
            finally:
                request.release()
            if not running:
                break
            if skip:
                skip -= 1
                rt.armed = True
                continue
            if rect:
                pipe.survey_roi = hud_roi(rect, meta.get("ScalerCrop", full), img.shape[1], img.shape[0])
            now = clock()
            # A growing sequence number alone cannot detect a delayed queue.
            check_sensor_age(meta)
            reason = pipe.update(now, imx, meta, img.shape[1], img.shape[0], in_w, in_h, img)
            if not rt.armed:
                stage("first frame")
            rt.armed = True
            pipe.publish(now, img, reason)
            if rt.bench and rt.probe:
                if pipe.probe.done:
                    if not pipe.probe.summary or None in pipe.probe.summary.values():
                        fail("probe incomplete")
                    return
                if now - pipe.warm > 45:
                    fail("probe timeout")
                    return
            if rt.check:
                frames += 1
                valid_ai += int(pipe.vision.status not in ("NO TENSOR", "BAD OUTPUT"))
                if pipe.vision.target_peak > peak:
                    peak = pipe.vision.target_peak
                    best = (pipe.vision.raw_box, pipe.vision.box_wh, pipe.vision.note)
                notes[pipe.vision.note or pipe.vision.status] += 1
                small += int(pipe.vision.small is not None)
                statuses[pipe.vision.status] += 1
                previews += int(pipe.vision.preview is not None)
                boxes += int(pipe.vision.status == "BOX")
                # Distinguish a sustained visual observation from the controller's
                # stricter consecutive-frame metric. No passive lock can drive.
                confirmed_frames += int(pipe.observer.trusted)
                confirmed |= pipe.observer.trusted
                if pipe.track.bbox:
                    _, _, _, bh, cx, cy = pipe.track.bbox
                    same = (anchor and math.hypot(cx - anchor[0], cy - anchor[1])
                            <= clip(0.60 * anchor[2], 26.0, 80.0) and 0.58 < bh / anchor[2] < 1.72)
                    consecutive = consecutive + 1 if same else 1
                    anchor = (cx, cy, bh)
                    longest = max(longest, consecutive)
                else:
                    consecutive = 0
                    anchor = None
                r = pipe.sample
                if r.serial != last_serial:
                    last_serial = r.serial
                    ranges.append(r)
                if frames >= limit:
                    print(f"[CHECK] frames={frames} tensors={valid_ai} jpeg={len(shared_jpeg_bytes or b'')} "
                          f"peak_class_{TARGET_CLASS_ID}={peak:.3f} acquire={CONF_ACQUIRE:.2f} "
                          f"preview_frames={previews} frames_with_box={boxes} longest={longest} "
                          f"visual_frames={confirmed_frames} target_confirmed={confirmed} motors={rt.motors} P4=OFF", flush=True)
                    print(f"[IMX] counts={dict(statuses)} notes={dict(notes)} small_frames={small} "
                          f"best=(raw,WxH,note) {best} order={'YXYX' if BOX_ORDER_YX else 'XYXY'}", flush=True)
                    print(f"[HUD] SHAPE?={pipe.shape_seen}/{pipe.shape_checks} passive samples", flush=True)
                    tof_ok = rt.vision_only or report_tof(ranges, rt.reference_cm)
                    errors = []
                    if valid_ai < math.ceil(0.8 * limit) or not shared_jpeg_bytes:
                        errors.append("IMX500 check incomplete")
                    if rt.require_target and not rect and not confirmed:
                        errors.append("no sustained target")
                    if not tof_ok:
                        errors.append("ToF check failed")
                    if errors:
                        fail(", ".join(errors))
                        return
                    return peak, longest, confirmed, small
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def main():
    global running
    parser = argparse.ArgumentParser(allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--vision-survey", action="store_true",
                       help="compare full, square and zoomed inference on IMX500 only, no HAT/ToF")
    modes.add_argument("--vision-check", action="store_true", help="120 IMX500 frames, no HAT, ToF or server")
    parser.add_argument("--require-target", action="store_true", help="fail camera check without a stable detection")
    modes.add_argument("--check", action="store_true", help="120 frames + ToF, no Robot HAT or network server")
    modes.add_argument("--tof-check", action="store_true", help="60 ToF samples, no camera, HAT or server")
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    modes.add_argument("--bench", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--reference-cm", type=int, choices=range(20, 151), metavar="20..150",
                        help="check a known distance with --tof-check or --check")
    args = parser.parse_args()
    if args.bench or args.probe:
        parser.error("Public build: motion is disabled.")
    if not (args.vision_survey or args.vision_check or args.tof_check):
        args.check = True
    if args.reference_cm is not None and not (args.check or args.tof_check):
        parser.error("--reference-cm requires --check or --tof-check")
    if args.probe and not args.bench:
        parser.error("--probe requires --bench")
    if args.require_target and not (args.check or args.vision_check or args.vision_survey):
        parser.error("--require-target requires --check, --vision-check or --vision-survey")
    if args.probe and not TOF_ON_TURRET:
        parser.error("--probe requires a turret-mounted sensor")
    rt.survey = args.vision_survey
    rt.vision_only = args.vision_check or rt.survey
    rt.require_target = args.require_target
    rt.probe = args.probe
    rt.reference_cm = args.reference_cm
    rt.check, rt.bench = args.check or args.tof_check or rt.vision_only, args.bench
    # Stable across atomic replacement, no extra lock file or sudo-owned artifacts.
    with open(__file__, "rb") as owner, socket.socket(socket.AF_UNIX) as lock:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.bind("\0picarx.terminator.lock")
        signal.signal(signal.SIGINT, handle_stop_signal)
        signal.signal(signal.SIGTERM, handle_stop_signal)
        signal.signal(signal.SIGHUP, handle_stop_signal)
        camera = None
        started = False
        tof = None
        try:
            mode = "CHECK no HAT" if rt.check else "BENCH servos only" if rt.bench else "TRACKS ACTIVE"
            if args.tof_check:
                mode = "TOF CHECK no HAT"
            elif rt.vision_only:
                mode = "VISION SURVEY no HAT or ToF" if rt.survey else "VISION CHECK no HAT or ToF"
            stage(f"v5.7 {mode} P2/P3 excluded P4=OFF camera={HOME[:2]}")
            stage(boot_info())
            if rt.check and not args.tof_check:
                stage(f"Passive vision {optics.NEED}/7 acquire={optics.ACQUIRE} hold={optics.HOLD}")
            stage(f"IMX class={TARGET_CLASS_ID} preview={PREVIEW_CONF} acquire={CONF_ACQUIRE} "
                  f"maintain={CONF_MAINTAIN} ToF={'turret' if TOF_ON_TURRET else 'body'}")
            rt.power.start()
            if rt.power.available:
                deadline = clock() + 2
                while not rt.power.last_sample and running and clock() < deadline:
                    time.sleep(0.02)
                if not healthy(clock()) or rt.power.limp:
                    raise RuntimeError("power preflight failed")
            if not rt.check:
                with hw_lock:
                    init_hardware()
                rt.heading = create_heading_estimator()
            if not running:
                if rt.error:
                    raise RuntimeError(rt.error)
                return
            if LOG_ENABLED and not rt.check:
                rt.writer = spawn(log_loop)
            if rt.check:
                # No HAT: the module stays at its physical position throughout.
                rt.view = (*HOME[:2], clock() - CAM_SETTLE_S)
            if not rt.vision_only:
                tof = spawn(tof_reader_loop)
            if args.tof_check:
                check_tof_only()
                if rt.error:
                    raise SystemExit(1)
                return
            if not rt.check:
                spawn(run_flask)
                spawn(movement_thread_loop)
                spawn(watchdog_loop)
            stage("IMX500 load")
            imx = IMX500(MODEL_PATH)
            camera = Picamera2(imx.camera_num)
            config = camera.create_preview_configuration(
                main={"size": (640, 480)}, controls={"FrameRate": 20, "AeConstraintMode": 1}, queue=False
            )
            config["buffer_count"] = 4
            config.update(imx.config)
            config["transform"] = Transform(hflip=True, vflip=True)
            camera.configure(config)
            imx.show_network_fw_progress_bar()
            if running:
                camera.start()
                started = True
                run_camera(camera, imx)
        except Exception as ex:
            fail(repr(ex))
            raise
        finally:
            running = False
            cleanup_hardware()
            if rt.release_errors or servos:
                fail("servo release incomplete")
            stage("exit " + (rt.error or "stop"))
            if tof:
                tof.join(0.4)
            rt.writer_stop.set()
            if rt.writer:
                rt.writer.join(0.5)
            if camera is not None:
                if started:
                    camera.stop()
                camera.close()
            print("[EXIT]", rt.error or "stop requested")
        if rt.error:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
