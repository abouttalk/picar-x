"""Offline regression suite. Runs without GPIO, Pi camera, network or real actuator writes."""

import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import numpy as np


def load():
    # Route decorators must leave Flask handlers callable.
    mods = {
        k: MagicMock()
        for k in (
            "cv2",
            "board",
            "busio",
            "adafruit_vl53l0x",
            "flask",
            "picamera2",
            "picamera2.devices",
            "picamera2.devices.imx500",
            "libcamera",
            "picarx",
            "robot_hat",
        )
    }
    mods["flask"].Flask.return_value.route.side_effect = lambda *a: lambda f: f
    spec = importlib.util.spec_from_file_location(
        "robot", Path(__file__).with_name("terminator.py")
    )
    m = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, mods), patch.dict(os.environ, {}, clear=True):
        spec.loader.exec_module(m)
    return m, mods


m, mods = load()


class TestRobot(unittest.TestCase):
    def setUp(self):
        m.rt = m.Runtime()
        m.running = True
        m.px = m.shooter_pwm = None
        m.servos = ()
        self.enterContext(patch.dict(sys.modules, mods))
        for mock in mods.values():
            mock.reset_mock()

    def test_centers_and_default(self):
        self.assertEqual(m.HOME, (-3.5, -6.0, -7.0, -13.0))
        self.assertTrue(m.DRY_RUN)
        m.shooter_pwm = MagicMock()
        m.set_shooter(True, 10)
        m.shooter_pwm.pulse_width_percent.assert_not_called()

    def test_no_mode_defaults_to_sensors_even_if_legacy_env_is_set(self):
        m.rt.power.available = False
        with (patch.dict(os.environ,{"DRY_RUN":"0"}), patch.object(m,"init_hardware") as hw,
              patch.object(m,"spawn") as spawn, patch.object(m,"run_camera") as run,
              patch.object(m,"stage"), patch.object(m,"signal"), patch.object(m,"socket"),
              patch.object(sys,"argv",["terminator.py"])):
            m.main()
        hw.assert_not_called()
        spawn.assert_called_once_with(m.tof_reader_loop)
        run.assert_called_once()
        self.assertTrue(m.rt.check and m.DRY_RUN)

    def test_no_hardware_in_check(self):
        camera = mods["picamera2"].Picamera2.return_value
        imx = mods["picamera2.devices.imx500"].IMX500.return_value
        imx.config = {}
        m.rt.power.available = False
        with (
            patch.object(m, "init_hardware") as hw,
            patch.object(m, "spawn") as spawn,
            patch.object(m, "run_camera") as run,
            patch.object(m, "stage"),
            patch.object(m, "signal"),
            patch.object(m, "socket"),
            patch.object(sys, "argv", ["terminator.py", "--check"]),
        ):
            m.main()
            hw.assert_not_called()
            spawn.assert_called_once_with(m.tof_reader_loop)
            run.assert_called_once_with(camera, imx)
            camera.close.assert_called_once()

    def test_init(self):
        hat = mods["robot_hat"]
        driver = mods["picarx"].Picarx
        driver.CONFIG = "/nonexistent/picar-x.conf"
        driver.stop = lambda self: None
        driver.set_motor_speed = lambda self, motor, speed: None
        with (
            patch.dict(sys.modules, mods),
            patch.object(m, "stage"),
            patch.object(m.time, "sleep"),
        ):
            m.init_hardware()
        driver.assert_not_called()
        hat.device.reset_mcu.assert_called_once_with()
        self.assertEqual(
            [e.args[0] for e in hat.Servo.call_args_list], ["P1", "P0"]
        )
        self.assertEqual(
            [e.args[0] for e in hat.Servo.return_value.angle.call_args_list],
            list(m.HOME[:2]),
        )
        self.assertEqual(
            [e.args[0] for e in hat.PWM.call_args_list], ["P13", "P12"]
        )

    @patch.object(m, "read_tof", return_value=(300, 11, 4.0, 0.1))
    def test_bus_recovery(self, read):
        m.rt.view = (*m.HOME[:2], m.clock() - 1)
        sensor = mods["adafruit_vl53l0x"].VL53L0X
        sensor.side_effect = [OSError("no ack"), MagicMock()]
        seen = []

        def tick(_):
            seen.append(m.rt.sample)
            if len(seen) == 4:
                m.running = False

        with patch.object(m.time, "sleep", tick):
            m.tof_reader_loop()
        self.assertEqual([r.count for r in seen], [0, 1, 2, 3])
        self.assertEqual([r.serial for r in seen], [1, 2, 3, 4])
        self.assertFalse(m.rt.tof_fault)
        self.assertEqual(mods["busio"].I2C.return_value.deinit.call_count, 2)

    def test_invalid_range(self):
        for x in [None, -1, 0, 8190, 8191, 65535, float("nan")]:
            self.assertIsNone(m.tof_to_cm(x))
        for raw in [
            10,
            15,
            5,
            19,
            14,
            0,
            22,
            25,
            23,
            10,
            26,
            27,
            19,
            3,
            14,
            41,
            6,
            17,
            29,
            12,
            45,
        ]:
            r = m.Range(4, 10, m.tof_to_cm(raw), raw, 0, 3, 11)
            for state in ("DRIVE", "TURN"):
                self.assertEqual(
                    m.plan_motion(
                        m.Command(10, state, direction=1), r, 10, 0, None, False
                    ),
                    (0, 0),
                )

    def test_safe_drive(self):
        filt = m.RangeFilter()
        v = (*m.HOME[:2], 0)
        for i, mm in enumerate(
            [400, 400, 400, 105, 400, 400, 400, None, 400, 400, 400]
        ):
            t = 1 + i * 0.075
            r = filt.feed(mm, t, t + 0.04, v, v, 11)
            cmd = m.Command(t, "DRIVE")
            out = m.plan_motion(cmd, r, t + 0.04, 0, None, False)
            self.assertEqual(all(out), i in (2, 6, 10))
        self.assertFalse(any(m.plan_motion(cmd, r, t + 0.3, 0, None, False)))
        self.assertFalse(filt.feed(400, 3, 3.05, v, (*v[:2], 3), 11).at(3.05))

    def test_halt_recovery(self):
        n = m.Navigation()
        n.halt(10, m.Range(), 0, "NO EXIT")
        for i in range(12):
            t = 10.4 + i * 0.10
            n.step(t, m.Range(i + 1, t, 45, 450, 0, 3, 11), 0)
        self.assertEqual(n.state, "DRIVE")
        n.halt(12, m.Range(), 0, "TURN STALL")
        for i in range(30):
            t = 12.4 + i * 0.1
            n.step(t, m.Range(i + 1, t, 45, 450, 0, 3, 11), 0)
        self.assertEqual(n.state, "HALT")

    def test_reference_distance(self):
        self.assertFalse(m.range_check([0, 19, 25, 8190] * 15))
        self.assertFalse(m.range_check([16, 45, 48, 39] * 15))
        self.assertFalse(m.range_check([130] * 30, 40))
        self.assertTrue(m.range_check([389, 406, 400, 425] * 10, 40))

    def test_zero_does_not_trigger_sweep(self):
        n = m.Navigation()
        n.since = 1
        n.step(8, m.Range(7, 8, None, 0, 0, 0), 0)
        self.assertEqual(n.state, "CENTER")

    def test_bench_motor_interlock(self):
        m.rt.armed = m.rt.bench = True
        m.rt.power.available = False
        m.rt.command = m.Command(m.clock(), "DRIVE")
        m.rt.sample = m.Range(4, m.clock() - 0.05, 50, 500, 0, 3, 11)
        m.rt.view = (*m.HOME[:2], m.clock() - 1)
        m.px = MagicMock()
        m.servos = tuple(MagicMock() for _ in range(4))

        def once(_):
            m.running = False

        with patch.object(m.time, "sleep", once):
            m.movement_thread_loop()
        m.px.set_motor_speed.assert_not_called()

    def test_power(self):
        p = m.PowerMonitor()
        self.assertTrue(p.evaluate(1, 46, 1)[1])
        self.assertTrue(p.evaluate(2, 85, 0)[1])
        self.assertFalse(p.evaluate(3, 46, 0)[1])

    def test_failure_stops_each_motor(self):
        m.px = MagicMock()
        m.px.set_motor_speed.side_effect = [OSError("left"), None]
        m.shooter_pwm = MagicMock()
        m.cleanup_hardware()
        self.assertEqual(
            [e.args for e in m.px.set_motor_speed.call_args_list], [(1, 0), (2, 0)]
        )
        m.px.stop.assert_called_once()
        m.shooter_pwm.pulse_width_percent.assert_called_once_with(0)

    def test_no_tensor_no_drive(self):
        p = m.Pipeline()
        p.warm = 1
        p.nav.state = "DRIVE"
        m.rt.sample = m.Range(8, 5, 60, 600, 0, 3, 11)
        p.update(5, None, {}, 640, 480, 320, 320)
        self.assertEqual(m.rt.command.state, "WAIT_AI")
        self.assertFalse(m.rt.command.pulse)

    def test_empty_and_malformed_tensor(self):
        imx = MagicMock()
        imx.get_outputs.return_value = [
            np.zeros((1, 1, 4)),
            np.zeros((1, 1)),
            np.zeros((1, 1)),
            np.array([0]),
        ]
        d = m.Vision()
        self.assertEqual(
            m.parse_detections(
                imx, {"CnnOutputTensor": 1}, 640, 480, 320, 320, 0.6, None, d
            ),
            [],
        )
        self.assertEqual(d.status, "EMPTY")
        imx.get_outputs.return_value = [np.zeros(1)]
        with self.assertRaises(ValueError):
            m.parse_detections(
                imx, {"CnnOutputTensor": 1}, 640, 480, 320, 320, 0.6, None
            )

    def test_tof_status_before_acknowledgement(self):
        sensor = MagicMock()
        sensor.data_ready = True
        sensor._read_u8.return_value = (11 << 3) | 0x87
        sensor._read_u16.side_effect = [192, 32]
        sensor.read_range.return_value = 412
        self.assertEqual(m.read_tof(sensor), (412, 11, 1.5, 0.25))
        self.assertEqual([(c[0], c.args) for c in sensor.method_calls], [
            ("do_range_measurement", ()), ("_read_u8", (0x14,)),
            ("_read_u16", (0x1A,)), ("_read_u16", (0x1C,)), ("read_range", ())])

    def test_tof_data_ready_timeout(self):
        sensor = MagicMock()
        sensor.data_ready = False
        with patch.object(m, "clock", side_effect=[0.0, 0.21]), self.assertRaises(TimeoutError):
            m.read_tof(sensor)
        sensor.read_range.assert_not_called()

    def test_error_code_invalidates_plausible_mm(self):
        view = (*m.HOME[:2], 0.0)
        filt = m.RangeFilter()
        for i, code in enumerate([11, 11, 11, 6, 11, 11, 11, 4, 9, 0, None]):
            t = 1 + 0.07 * i
            r = filt.feed(618, t, t + 0.04, view, view, code)
            cmd = m.Command(t, "DRIVE")
            self.assertEqual(all(m.plan_motion(cmd, r, t + 0.05, 0, None, False)), i in (2, 6))
            if code != 11:
                self.assertIsNone(r.cm)
                self.assertEqual(r.count, 0)
                self.assertNotEqual(r.quality(t + 0.05), "OK")

    def test_moving_or_tilted_cannot_prime_front(self):
        center = (*m.HOME[:2], 0)
        up = (m.HOME[0], m.HOME[1] - 8, 0)
        f = m.RangeFilter()
        for before, after in [(center, up), (up, up), (center, (*center[:2], 1.02))]:
            r = f.feed(500, 1, 1.05, before, after, 11)
            self.assertEqual(r.quality(1.06), "OFF AXIS")
            self.assertIsNone(r.cm)
        self.assertEqual(f.feed(500, 1.6, 1.65, center, center, 11).count, 1)

    def test_status_summary_denominator(self):
        ok = m.Range(1, 10, 40, 400, 0, 3, 11)
        bad = m.Range(2, 11, None, 400, 0, 0, 6)
        self.assertFalse(m.report_tof([ok] * 15 + [bad] * 5, 40))
        self.assertTrue(m.report_tof([ok] * 16 + [bad] * 4, 40))
        self.assertFalse(m.range_check([148] * 60))
        self.assertFalse(m.range_check([400] * 9 + [None], 40))

    def test_no_hardware_in_tof_only(self):
        m.rt.power.available = False
        with (patch.object(m, "init_hardware") as hw, patch.object(m, "stage"),
              patch.object(m, "spawn") as spawn, patch.object(m, "check_tof_only") as collect,
              patch.object(m, "socket"), patch.object(m, "signal"),
              patch.object(sys, "argv", ["terminator.py", "--tof-check", "--reference-cm", "80"])):
            m.main()
            hw.assert_not_called()
            self.assertEqual(m.rt.reference_cm, 80)
            mods["picamera2"].Picamera2.assert_not_called()
            spawn.assert_called_once_with(m.tof_reader_loop)
            collect.assert_called_once()

    def test_side_timeout_is_not_a_wall(self):
        nav = m.Navigation()
        near = m.Range(1, 1, 15, 150, 0, 3, 11)
        nav.go("LEFT", 1, near, 0)
        nav.step(4, m.Range(2, 4, None, 8190, 43, 0, 6), 0)
        nav.step(7, m.Range(3, 7, None, 8190, -43, 0, 4), 0)
        self.assertEqual(nav.state, "VERIFY")
        for i in range(3):
            t = 7.7 + i / 10
            nav.step(t, m.Range(4 + i, t, 15, 150, 0, 3, 11), 0)
        self.assertEqual((nav.state, nav.reason), ("HALT", "NO SIDE DATA"))
        for i in range(12):
            t = 8.3 + i / 10
            nav.step(t, m.Range(i + 7, t, 45, 450, 0, 3, 11), 0)
        self.assertEqual(nav.state, "DRIVE")

    def test_bench_can_finish_traverse(self):
        m.rt.bench = True
        nav = m.Navigation()
        nav.go("RIGHT", 1, m.Range(), 0)
        nav.step(3.7, m.Range(2, 3.7, None, 8190, -43, 0, 6), 0)
        self.assertEqual(nav.state, "RIGHT")
        nav.step(4.25, m.Range(3, 4.25, 42, 420, -43, 3, 11), 0)
        self.assertEqual((nav.state, nav.direction), ("VERIFY", -1))

    def test_no_sweeps_without_returns(self):
        nav = m.Navigation()
        nav.since = 1
        for i in range(1, 100):
            nav.step(i, m.Range(i, i, None, 8190, 0, 0, 4), 0)
            self.assertEqual(nav.state, "CENTER")

    def test_release_failure_does_not_skip_other_servos(self):
        axes = m.servos = tuple(MagicMock() for _ in range(4))
        axes[1].pulse_width.side_effect = [OSError("I2C"), None]
        m.cleanup_hardware()
        for axis in axes:
            axis.pulse_width.assert_called_once_with(0)
            axis.angle.assert_not_called()
        self.assertEqual(m.rt.release_errors, {"P0"})
        m.cleanup_hardware()
        self.assertFalse(m.rt.release_errors)
        self.assertEqual(m.servos, ())

    def test_interrupted_init_still_releases_servo(self):
        axis = MagicMock()
        axis.angle.side_effect = OSError("angle write")
        with (patch.dict(sys.modules, mods), patch.object(m, "stage"), patch.object(m, "track_driver"),
              patch.object(m.time, "sleep"), patch.object(mods["robot_hat"], "Servo", return_value=axis),
              self.assertRaises(OSError)):
            m.init_hardware()
        m.cleanup_hardware()
        axis.pulse_width.assert_called_once_with(0)

    def test_check_stays_passive_and_logs_low_score(self):
        m.rt.check = True
        p = m.Pipeline()
        p.warm = 1
        m.rt.sample = m.Range(8, 5, 60, 600, 0, 3, 11)
        imx = MagicMock()
        imx.get_outputs.return_value = [np.array([[[.2,.2,.4,.6]]]), np.array([[.531]]), np.array([[0]])]
        p.update(5, imx, {"CnnOutputTensor": 1}, 640, 480, 320, 320)
        self.assertEqual(p.vision.status, "LOW SCORE")
        self.assertFalse(p.track.locked)
        self.assertEqual(m.rt.command.state, "CHECK")
        self.assertFalse(m.rt.command.pulse)
        self.assertEqual(m.rt.command.angles, m.HOME)

    def test_csv_and_hud_diagnostics(self):
        p = m.Pipeline()
        p.sample = m.Range(8, 5, None, 618, 0, 0, 6, 0.5, 2.25)
        with patch.object(m, "shared_jpeg_bytes", b"jpg"):
            p.publish(5, None, "PHASE")
        row = dict(zip(m.CsvLogger.HEADER, m.rt.rows.get_nowait(), strict=True))
        for key in ("tof_code", "tof_quality", "signal_mcps", "ambient_mcps", "tof_streak"):
            self.assertEqual(row[key], m.telemetry[key])
        self.assertEqual(row["tof_cm"], -1)
        self.assertEqual(row["tof_quality"], "PHASE")

    def test_public_cli_rejects_motion(self):
        with patch.object(m,"init_hardware") as hw, contextlib.redirect_stderr(io.StringIO()):
            for argv in (["--drive"],["--bench"],["--release"],["--probe"]):
                with patch.object(sys,"argv",["terminator.py",*argv]), self.assertRaises(SystemExit) as err:
                    m.main()
                self.assertEqual(err.exception.code,2)
            hw.assert_not_called()

    def test_release_only_uses_zero_pwm(self):
        hat = mods["robot_hat"]
        with (patch.dict(sys.modules, mods), patch.object(m, "init_hardware") as hw,
              patch.object(m, "spawn") as spawn, patch.object(m, "socket"), patch.object(m, "signal"),
              patch.object(sys, "argv", ["terminator.py"])):
            self.assertTrue(m.release_axes())
        hw.assert_not_called()
        spawn.assert_not_called()
        hat.device.reset_mcu.assert_not_called()
        hat.Servo.assert_not_called()
        self.assertEqual([c.args[0] for c in hat.PWM.call_args_list], ["P1", "P0", "P2", "P3"])
        self.assertEqual([c.args for c in hat.PWM.return_value.pulse_width.call_args_list], [(0,)] * 4)

    def test_imx_box_layout(self):
        imx = MagicMock()
        boxes = np.array([[.2, .2, .4, .6], [.1, .2, .3, .5]])
        result = []
        for view in (boxes, boxes.T, boxes.flatten()):
            imx.get_outputs.return_value = [view[None], np.array([[.7,.2]]), np.array([[0,0]])]
            result.append(m.parse_detections(imx, {"CnnOutputTensor": 1}, 640, 480, 320, 320, .56, None))
        self.assertEqual(len(result[0]), 1)
        self.assertEqual(result[0], result[1])
        self.assertEqual(result[1], result[2])

    def test_drive_stops_and_reacquires_after_no_return(self):
        f = m.RangeFilter()
        view = (*m.HOME[:2], 0)
        n = m.Navigation()
        n.since = 1
        outputs = []
        for i, mm in enumerate([400] * 8 + [8190] + [400] * 9):
            now = 1.1 + i / 10
            r = f.feed(mm, now - .05, now, view, view, 11)
            n.step(now, r, 0)
            outputs.append(m.plan_motion(m.Command(now, n.state), r, now, 0, None, False))
        self.assertTrue(all(outputs[7]))
        self.assertTrue(all(pair == (0, 0) for pair in outputs[8:12]))
        self.assertTrue(all(outputs[-1]))

    def test_both_sides_measured_and_blocked(self):
        n = m.Navigation()
        n.go("LEFT", 1, m.Range(), 0)
        for i, angle in enumerate([43, -43, 0, 0, 0]):
            now = 2 + i
            n.step(now, m.Range(i + 1, now, 15, 150, angle, 3, 11), 0)
        self.assertEqual((n.state, n.reason), ("HALT", "NO EXIT"))

    def test_probe_requires_explicit_bench_opt_in(self):
        p = m.TiltProbe()
        n = m.Navigation()
        n.halt(1, m.Range(), 0, "NO EXIT")
        r = m.Range(2, 2, 14, 140, 0, 3, 11)
        self.assertFalse(p.step(2, r, n))
        m.rt.bench = True
        self.assertFalse(p.step(2, r, n))
        m.rt.probe = True
        self.assertTrue(p.step(2, r, n))

    def scene(self, state="CENTER", tilt=0.0):
        m.rt = m.Runtime()
        m.running = True
        self.pipe = m.Pipeline()
        self.pipe.warm = 1
        self.pipe.nav.since = 1
        self.pipe.nav.state = state
        self.filt = m.RangeFilter()
        self.imx = MagicMock()
        self.time = 10.0
        m.rt.armed = True
        m.rt.stopped_at = 1
        m.rt.power.available = False
        m.rt.pose = (m.HOME[0], m.HOME[1] + tilt, *m.HOME[2:])
        m.rt.view = (*m.rt.pose[:2], 8.0)
        m.px = MagicMock()
        m.servos = tuple(MagicMock() for _ in range(4))
        m.shooter_pwm = MagicMock()

    def frame(self, score=.89, mm=400, code=11, cx=320.0, cy=240.0, adopt=True):
        self.time += .05
        now = self.time
        view = m.rt.view
        m.rt.sample = self.filt.feed(mm, now-.04, now, view, view, code)
        boxes = np.zeros((1, 300, 4), dtype=np.float32)
        scores = np.zeros((1, 300), dtype=np.float32)
        boxes[0, 0] = [(cx-45)/640, (cy-.38*140)/480, (cx+45)/640, (cy+.62*140)/480]
        scores[0, 0] = score
        self.imx.get_outputs.return_value = [
            boxes, scores, np.zeros_like(scores), np.array([[int(score > 0)]])
        ]
        self.pipe.update(now, self.imx, {"CnnOutputTensor":1, "SensorTimestamp":round(now*1e9)},
                         640, 480, 320, 320)
        c = m.rt.command
        if adopt:
            if m.rt.pose[:2] != c.angles[:2]:
                m.rt.view = (*c.angles[:2], now)
            m.rt.pose = c.angles
        return c

    def test_low_score_preview_only(self):
        self.scene()
        for _ in range(18):
            c = self.frame(.531, 27)
            self.assertEqual(self.pipe.vision.status, "LOW SCORE")
            self.assertEqual(self.pipe.vision.raw_count, 1)
            self.assertIsNotNone(self.pipe.vision.preview)
            self.assertFalse(c.pulse or self.pipe.track.count)
            self.assertEqual(c.state, "CENTER")
        self.frame(.38, 27)
        self.assertIsNone(self.pipe.vision.preview)

    def test_real_shapes_tilt_and_normal_drive_separation(self):
        for tilt in (-8, -1.5, 4):
            self.scene(tilt=tilt)
            commands = [self.frame() for _ in range(15)]
            tilted = m.rt.sample
            stamp = self.time
            commands.extend(self.frame() for _ in range(30))
            self.assertEqual(commands[0].state, "ACQUIRE")
            self.assertEqual(commands[2].state, "ENGAGE")
            requests = [c for c in commands if c.pulse]
            self.assertGreaterEqual(len(requests), 12)
            self.assertLessEqual(len(requests), 14)
            self.assertEqual(len({c.burst for c in requests}), 1)
            self.assertFalse(tilted.at(stamp))
            self.assertIsNone(tilted.cm)
            self.assertEqual(tilted.quality(stamp), "OFF AXIS")
            self.assertEqual(tilted.sight_cm, 40)
            self.assertFalse(any(m.plan_motion(m.Command(stamp, "DRIVE"), tilted,
                                              stamp, 0, None, False)))

    def test_range_epoch_changes_even_same_angles(self):
        self.scene()
        for _ in range(10):
            self.frame()
        old = m.rt.sample
        self.assertEqual(old.sight_reason(self.time, m.rt.view), "OK")
        m.rt.view = (*m.rt.view[:2], self.time)
        self.assertNotEqual(old.sight_reason(self.time, m.rt.view), "OK")
        self.time += .25
        self.frame()
        self.assertEqual(m.rt.sample.count, 1)
        self.assertNotEqual(old.series, m.rt.sample.series)

    def test_no_tof_clearance_still_has_visual_lock(self):
        for mm, code in ((27, 11), (8190, 11), (0, 11), (581, 6), (500, 9)):
            self.scene("LEFT")
            self.pipe.nav.options[1] = 80
            for i in range(30):
                c = self.frame(.92, mm, code)
                self.assertIn(c.state, ("ACQUIRE", "ENGAGE"))
                self.assertFalse(c.pulse)
                self.assertFalse(any(m.plan_motion(c, m.rt.sample, self.time, 0, None, False)))
            self.assertTrue(self.pipe.track.locked)
            for _ in range(6):
                c = self.frame(0, mm, code)
            self.assertEqual(c.state, "CENTER")
            self.assertTrue(self.pipe.nav.recheck)
            self.assertFalse(self.pipe.nav.options)

    def test_halt_and_turn_do_not_lose_interlocks(self):
        for state, reason in (("HALT", "NO PROGRESS"), ("HALT", "TURN STALL"), ("TURN", "TURN")):
            self.scene(state)
            self.pipe.nav.since = self.time
            self.pipe.nav.reason = reason
            if state == "TURN":
                for _ in range(3):
                    self.frame(0)
                self.pipe.nav.state = "TURN"
            for _ in range(8):
                self.frame()
                self.assertFalse(self.pipe.track.locked)
        self.scene("HALT")
        self.pipe.nav.reason = "NO EXIT"
        for _ in range(12):
            self.frame(mm=130)
        self.assertTrue(self.pipe.track.locked)
        for _ in range(9):
            self.frame(0, 130)
        self.assertEqual(self.pipe.nav.state, "HALT")
        self.assertEqual(self.pipe.nav.reason, "NO EXIT")

    def test_stop_on_first_box_then_recheck(self):
        self.scene("DRIVE")
        for _ in range(8):
            self.frame(0)
        self.assertTrue(all(m.plan_motion(m.rt.command, m.rt.sample, self.time, 0, None, False)))
        self.assertEqual(self.frame().state, "ACQUIRE")
        self.assertFalse(any(m.plan_motion(m.rt.command, m.rt.sample, self.time, 0, None, False)))
        self.assertEqual(self.frame(0).state, "CENTER")
        for _ in range(8):
            c = self.frame(0)
        self.assertEqual(c.state, "DRIVE")

    def test_no_pulse_during_dropouts(self):
        for kind in ("empty","wait","far","stale","power","bus","raw_error"):
            self.scene()
            for _ in range(12):
                c = self.frame()
            self.assertTrue(m.pulse_allowed(c, m.rt.sample, self.time, True))
            if kind == "power":
                m.rt.power.limp = True
            if kind == "bus":
                m.rt.tof_fault = "TOF BUS"
            if kind == "stale":
                self.time += 0.13
            if kind == "wait":
                m.rt.view = (*m.rt.view[:2], self.time)
            c = self.frame(score=0 if kind=="empty" else .9, mm=8190 if kind=="far" else 400,
                           cx=366 if kind=="raw_error" else 320)
            self.assertFalse(c.pulse, kind)
            m.rt.power.limp = False
            m.rt.tof_fault = ""
            for _ in range(20):
                self.assertFalse(self.frame().pulse, kind)

    def test_no_rearm_between_frames(self):
        self.scene()
        for _ in range(12):
            c = self.frame()
        view = m.rt.view
        self.assertTrue(m.pulse_allowed(c, m.rt.sample, self.time, True))
        self.assertFalse(m.pulse_allowed(c, m.rt.sample, self.time+.13, True))
        self.assertFalse(m.pulse_allowed(c, m.rt.sample, self.time, False))
        for i, raw in enumerate((0,400,400,400)):
            t = self.time+i*.023
            r = self.filt.feed(raw, t, t+.02, view, view, 11)
            self.assertFalse(m.pulse_allowed(c, r, t+.02, True))
        self.assertEqual(r.sight_count, 3)
        self.assertNotEqual(r.series, c.series)

    def test_loop_with_fake_hat(self):
        for bench, dry in ((True, True), (False, True), (False, False)):
            self.scene()
            m.rt.bench = bench
            events = []
            origin = self.time
            def tick(_):
                self.time = round(self.time+.02, 3)
                events.append((m.rt.command.state, m.rt.simulated, m.rt.pulse_start))
                j = round((self.time-origin)*100)
                if j % 10 in (5, 1):
                    self.time -= .05
                    self.frame(adopt=False)
                if j >= 210:
                    m.running = False
            with patch.object(m, "clock", lambda: self.time), patch.object(m.time, "sleep", tick), \
                    patch.object(m, "DRY_RUN", dry):
                m.running = True
                self.frame(adopt=False)
                m.movement_thread_loop()
            calls = m.shooter_pwm.pulse_width_percent.call_args_list
            self.assertEqual(calls, [])
            self.assertFalse(any(e[1] or e[2] for e in events))
            for axis in m.servos[2:]:
                axis.angle.assert_not_called()
            self.assertEqual(m.rt.pose[2:], m.HOME[2:])
            # A completed lock must not cause any chassis command before centre revalidation.
            self.assertTrue(any(e[0] == "ENGAGE" for e in events))
            if bench:
                m.px.set_motor_speed.assert_not_called()

    def test_vision_check_no_bus_or_hat(self):
        m.rt.power.available = False
        imx = mods["picamera2.devices.imx500"].IMX500.return_value
        imx.config = {}
        with (
            patch.object(m, "init_hardware") as hw, patch.object(m, "spawn") as spawn,
            patch.object(m, "run_camera") as run, patch.object(m, "stage"),
            patch.object(m, "signal"), patch.object(m, "socket"),
            patch.object(sys, "argv", ["terminator.py", "--vision-check","--require-target"]),
        ):
            m.main()
            hw.assert_not_called()
            spawn.assert_not_called()
            run.assert_called_once()
            self.assertTrue(m.rt.vision_only and m.rt.require_target and m.DRY_RUN)

    def test_probe_explicitly_handles_27mm(self):
        self.scene()
        m.rt.bench = m.rt.probe = True
        stages = set()
        for _ in range(300):
            c = self.frame(mm=27)
            self.assertEqual(c.state, "PROBE")
            self.assertFalse(c.pulse)
            stages.add(self.pipe.probe.phase)
            if self.pipe.probe.done:
                break
        self.assertEqual(stages, {stop[0] for stop in m.TiltProbe.STOPS} | {""})
        self.assertEqual(list(self.pipe.probe.summary.values()), [27] * 9)
        self.assertEqual(c.angles, m.HOME)

    def test_power_reset_decoding(self):
        with patch.object(m.Path, "read_bytes", return_value=b"\0\0\0\1"):
            self.assertIn("PMIC_LAST_RESET=OVER_VOLTAGE", m.boot_info())

    def test_first_sweep_bounded_and_optional(self):
        for mm, score, expect in ((400, 0, True), (27, 0, False), (8190, 0, False), (400, .531, False)):
            self.scene()
            self.pipe.warm = None
            cmds = [self.frame(score, mm) for _ in range(59)]
            self.assertTrue(all(c.state == "SCAN_WARMUP" and not c.pulse for c in cmds))
            self.assertEqual(cmds[-1].angles, m.HOME)
            extent = max(abs(c.angles[0] - m.HOME[0]) for c in cmds)
            self.assertEqual(extent > 10, expect)
            self.assertLessEqual(extent, 12.0)

    def test_cooldown_holds_until_clear(self):
        self.scene()
        cmds = [self.frame() for _ in range(50)]
        self.assertIn("COOLDOWN", [c.state for c in cmds])
        self.assertFalse(any(c.state in ("DRIVE", "TURN") for c in cmds))
        for _ in range(8):
            self.frame(0)
        self.assertEqual(m.rt.command.state, "DRIVE")

    def test_repeat_frame_and_bus_error(self):
        self.scene()
        for _ in range(13):
            self.frame()
        with self.assertRaisesRegex(ValueError, "stale camera frame"):
            self.pipe.update(self.time+.01, self.imx, {"SensorTimestamp":self.pipe.last_ts}, 640,480,320,320)
        m.rt.tof_fault = "TOF BUS"
        self.assertEqual(self.frame().state, "WAIT_TOF")
        self.assertFalse(self.pipe.track.locked or m.rt.command.pulse)
        m.rt.tof_fault = ""
        for _ in range(18):
            self.assertFalse(self.frame().pulse)

    def test_stale_drive_cancelled_at_write(self):
        self.scene()
        for _ in range(9):
            self.frame(0)
        self.assertEqual(m.rt.command.state, "DRIVE")
        def change_reading():
            view = m.rt.view
            m.rt.sample = self.filt.feed(27, self.time-.03, self.time, view, view, 11)
        lock = MagicMock()
        lock.__enter__.side_effect = change_reading
        with patch.object(m, "hw_lock", lock), patch.object(m, "clock", lambda:self.time), \
                patch.object(m.time, "sleep", lambda dt: setattr(m,"running",False)):
            m.movement_thread_loop()
        m.px.set_motor_speed.assert_not_called()

    def test_mounted_sensor_pose_required(self):
        self.scene()
        orphan = m.Range(8, 10, 60, 600, 0, 3, 11)
        self.assertNotEqual(orphan.sight_reason(10, m.rt.view), "OK")
        with patch.object(m, "TOF_ON_TURRET", False):
            for _ in range(20):
                self.assertFalse(self.frame().pulse)
            self.assertTrue(m.rt.sample.at(self.time))

    @staticmethod
    def pattern():
        img = np.zeros((480,640,3),np.uint8)
        img[:,::6] = 160
        return img

    def test_check_camera_only_agrees_with_bench(self):
        self.scene()
        m.rt.check = m.rt.vision_only = True
        im = self.pattern()
        observer = m.optics.Tracker()
        seen = 0
        for i,score in enumerate([.65,.40,.32,.70,.29,.53,.38,0,.74,.4]):
            outputs = [np.array([[[.3,.15,.45,.6]]]), np.array([[score]]),
                       np.array([[0]]), np.array([[int(score>0)]])]
            self.imx.get_outputs.return_value = outputs
            at = 5 + .05*i
            observer.step(m.optics.decode(outputs,(320,320),image=im)[0],at)
            self.pipe.update(at,self.imx,{"CnnOutputTensor":1},640,480,320,320,im)
            self.assertEqual(observer.trusted, self.pipe.observer.trusted)
            seen += int(observer.trusted)
            self.assertEqual(m.rt.command.state,"CHECK")
            self.assertFalse(m.rt.command.pulse or self.pipe.track.locked)
        self.assertGreater(seen,2)
        self.pipe.update(5.5,self.imx,{},640,480,320,320,im)
        self.assertFalse(self.pipe.observer.trusted or self.pipe.observer.locked)

    def test_reject_ambiguous_regions(self):
        self.scene()
        for box, roi, frame, why in [
            ([0,.54,.21,1],None,None,"CORNER"),
            ([0,0,.3,.7],(200,120,240,240),None,"CORNER"),
            ([.25,.25,.50,.58],None,None,"WIDE"),
            ([.25,.25,.50,.75],None,np.zeros((480,640,3),np.uint8),"DETAIL"),
        ]:
            self.imx.get_outputs.return_value = [np.array([[box]]),np.array([[.97]]),np.array([[0]])]
            diag = m.Vision()
            self.assertFalse(m.parse_detections(self.imx,{"CnnOutputTensor":1},640,480,320,320,
                                                .56,None,diag,roi,frame))
            self.assertEqual(diag.note,why)
            self.assertFalse(diag.preview or diag.observations)

    def test_bench_never_initializes_tracks_or_auxiliary_axes(self):
        m.rt.bench = True
        hat = mods["robot_hat"]
        with patch.object(m,"track_driver") as tracks, patch.object(m.time,"sleep"), patch.object(m,"stage"):
            m.init_hardware()
        tracks.assert_not_called()
        hat.device.reset_mcu.assert_not_called()
        hat.PWM.assert_not_called()
        self.assertEqual([c.args[0] for c in hat.Servo.call_args_list],["P1","P0"])
        self.assertIsNone(m.shooter_pwm)
        m.cleanup_hardware()

    def test_sensor_mode_interlock(self):
        m.rt.check=True
        with self.assertRaises(RuntimeError):
            m.init_hardware()
        mods["robot_hat"].device.reset_mcu.assert_not_called()

    def test_sensor_timestamp_window(self):
        with patch.object(m.optics, "sensor_clock_ns", return_value=1_000_000_000):
            m.check_sensor_age({"SensorTimestamp":960_000_000})
            for stamp in (0, 5_000_000, 2_000_000_000):
                with self.assertRaises(ValueError):
                    m.check_sensor_age({"SensorTimestamp":stamp})

    def test_blocked_and_no_return_get_different_reports(self):
        for mm,label in ((105,"BLOCKED AT CURRENT ANGLE"),(8190,"INSUFFICIENT VALID READINGS")):
            sample=m.Range(1,10,mm/10 if mm==105 else None,mm,0,3,11)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertFalse(m.report_tof([sample]*60))
            self.assertIn(label,out.getvalue())
            self.assertIn("start_over_mm=200",out.getvalue())

    def test_mock_camera_requirement(self):
        for score, expected_error in ((0., True), (.47, True), (.53, False), (.92, False)):
            self.scene()
            self.frame(score)
            m.rt.armed = False
            m.rt.check = m.rt.vision_only = m.rt.require_target = True
            self.imx.get_input_size.return_value = (320, 320)
            camera = MagicMock()
            req = camera.capture_request.return_value
            req.get_metadata.side_effect = lambda: {"CnnOutputTensor":1, "SensorTimestamp":m.optics.sensor_clock_ns()}
            img = self.pattern()
            with patch.object(m, "stage"), patch.object(m.Pipeline, "publish"), \
                    patch.object(m, "shared_jpeg_bytes", b"jpg"), patch.object(m.cv2,"cvtColor",return_value=img):
                m.run_camera(camera,self.imx)
            self.assertEqual(req.release.call_count, 120)
            self.assertEqual(bool(m.rt.error), expected_error)
            self.assertEqual(m.rt.command.state, "CHECK")
            m.px.set_motor_speed.assert_not_called()
            m.shooter_pwm.pulse_width_percent.assert_not_called()

    def test_delayed_camera_closed_loop(self):
        # Simulate the apparent movement of a stationary object as pan and tilt change.
        # 20 Hz frames, 50 Hz servo writes. This is not a measurement of servo latency.
        for lag in range(6):
            for x in (-23, -17, -10, -4, 0, 5, 10, 17, 23):
                for y in (-15, -8, 0, 6, 10):
                    with self.subTest(lag=lag, x=x, y=y):
                        self.scene()
                        gimbal = m.Gimbal()
                        poses = [m.HOME] * (lag + 1)
                        requests = []
                        for j in range(76):
                            pan, tilt, *_ = poses[-1-lag]
                            cx = 320 + (pan - m.HOME[0] - x) * 640 / m.FOV_PAN
                            cy = 240 + (y + m.HOME[1] - tilt) * 480 / m.FOV_TILT
                            c = self.frame(cx=cx, cy=cy, adopt=False)
                            self.assertNotIn(c.state, ("DRIVE", "TURN"))
                            if c.pulse:
                                requests.append(c.burst)
                            for _ in range(2 + j % 2):
                                sent = gimbal.step(c, .02)
                                if sent[:2] != gimbal.sent[:2]:
                                    m.rt.view = (*sent[:2], self.time)
                                m.rt.pose = gimbal.sent = sent
                            poses.append(m.rt.pose)
                        self.assertEqual(len(set(requests)), 1)
                        self.assertTrue(12 <= len(requests) <= 14)

    def test_both_driver_channels_start_brake_and_recover(self):
        # Driver math and pin calls observed on PiCar-X 2.0.5. No import of a physical HAT.
        class Driver:
            CONFIG = "/nonexistent"
            PERIOD = 4095
            PRESCALER = 10

            def set_motor_speed(self, motor, speed):
                idx = motor - 1
                sign = self.cali_dir_value[idx] * (-1 if speed < 0 else 1)
                pin = self.motor_direction_pins[idx]
                pin.high() if sign < 0 else pin.low()
                duty = 50 + int(abs(speed)/2) if speed else 0
                self.motor_speed_pins[idx].pulse_width_percent(duty)

            def stop(self):
                for pin in self.motor_speed_pins:
                    pin.pulse_width_percent(0)

        self.scene()
        pins = {}
        def channel(name):
            pins[name] = MagicMock()
            return pins[name]

        with patch.dict(sys.modules, {"picarx": SimpleNamespace(Picarx=Driver),
                                      "robot_hat": SimpleNamespace(Pin=channel, PWM=channel)}):
            m.px = m.track_driver()
        self.assertEqual(set(pins), {"P13", "P12", "D4", "D5"})
        for i in range(9):
            self.frame(0, 400)
        self.assertEqual(m.rt.command.state, "DRIVE")
        timeline = []

        def tick(dt):
            k = len(timeline)
            timeline.append((m.rt.motors, *[pins[key].pulse_width_percent.call_args.args[0]
                                           for key in ("P13","P12")]))
            if k == 0:
                self.assertTrue(pins["D4"].low.called and pins["D5"].high.called)
            if k >= 60:
                m.running = False
                return
            self.time += .02
            if k == 10:
                # An obstacle arrives between two camera frames.
                m.rt.sample = self.filt.feed(88,self.time-.008,self.time,m.rt.view,m.rt.view,11)
            elif k % 3 == 0:
                self.time -= .05
                self.frame(0, 8190 if k == 33 else 400)

        with patch.object(m, "clock", lambda: self.time), patch.object(m.time, "sleep", tick):
            m.movement_thread_loop()
        for k in (0, 9, 31, 60):
            motors, left, right = timeline[k]
            self.assertTrue(all(motors))
            self.assertEqual((left,right), tuple(50 + int(abs(s)/2) for s in motors))
        for k in (11, 12, 34, 35, 36):
            self.assertEqual(timeline[k], ((0,0),0,0))
        m.shooter_pwm.pulse_width_percent.assert_not_called()

    def test_timed_traverse_matches_sensor_pose(self):
        # Real gimbal interpolation, no instant jumps. 20 Hz camera, 50 Hz output loop.
        for bench in (False, True):
            self.scene()
            m.rt.bench = bench
            nav = self.pipe.nav
            nav.since = self.time
            gimbal = m.Gimbal()
            states = []
            for i in range(420):
                pan = m.rt.view[0] - m.HOME[0]
                mm = 16 if pan > 2 else (270 if pan < -2 else 105)
                c = self.frame(0, mm, adopt=False)
                if not states or states[-1] != c.state:
                    states.append(c.state)
                if c.state == "HALT":
                    self.assertEqual(nav.options, {1:1.6, -1:27})
                for j in range(2 + i % 2):
                    angles = gimbal.step(c, .02)
                    if angles[:2] != gimbal.sent[:2]:
                        m.rt.view = (*angles[:2], self.time+.02*j)
                    m.rt.pose = gimbal.sent = angles
                self.assertFalse(c.pulse)
            self.assertEqual(states, ["CENTER","LEFT","RIGHT","VERIFY","HALT","LEFT","RIGHT","VERIFY","HALT"])

    def test_probe_uses_actual_gimbal_timing_and_stops(self):
        self.scene()
        m.rt.probe = m.rt.bench = True
        self.pipe.warm = self.time
        gimbal = m.Gimbal()
        for i in range(900):
            c = self.frame(0, 104, adopt=False)
            self.assertFalse(c.pulse)
            self.assertIn(c.state, ("SCAN_WARMUP", "PROBE"))
            for j in range(2+i%2):
                angles = gimbal.step(c, .02)
                if angles[:2] != gimbal.sent[:2]:
                    m.rt.view = (*angles[:2], self.time+.02*j)
                m.rt.pose = gimbal.sent = angles
            if self.pipe.probe.done:
                break
        self.assertTrue(self.pipe.probe.done)
        self.assertEqual(m.rt.pose, m.HOME)
        self.assertEqual(list(self.pipe.probe.summary.values()), [104]*9)

    def test_repeated_glimpses_cannot_extend_scan_forever(self):
        self.scene()
        n = self.pipe.nav
        n.go("RIGHT", self.time, m.rt.sample, 0)
        for _ in range(68):
            self.frame(.59, 110)
            self.frame(.5, 110)
            self.assertFalse(m.rt.command.pulse)
            self.assertNotIn(m.rt.command.state, ("DRIVE", "TURN"))
        self.assertEqual(n.state, "HALT")

    def test_malformed_positive_slot_fails_closed(self):
        self.scene("DRIVE")
        for bad in (np.nan, np.inf, -1, 1.2):
            self.time += .05
            self.imx.get_outputs.return_value = [
                np.zeros((1,1,4)), np.array([[bad]]), np.array([[0]]), np.array([[1]])]
            self.pipe.update(self.time, self.imx, {"CnnOutputTensor":1},640,480,320,320)
            self.assertEqual(m.rt.command.state, "WAIT_AI")
            self.assertFalse(m.rt.command.pulse)

    def test_survey_all_empty_fails_target_requirement(self):
        self.scene()
        m.rt.check = m.rt.vision_only = m.rt.survey = m.rt.require_target = True
        full = (0,0,4056,3040)
        self.imx.config = {"roi":full}
        self.imx.set_inference_roi_abs.side_effect = lambda r:self.imx.config.update(roi=r)
        with patch.object(m, "run_frames", return_value=(0,0,False,0)) as frames:
            m.run_camera(MagicMock(),self.imx)
        self.assertEqual(frames.call_count, 4)
        self.assertIn("no sustained", m.rt.error)
        self.assertEqual(self.imx.config["roi"], full)

    def test_no_cross_phase_confirmation(self):
        self.scene()
        m.rt.vision_only = m.rt.check = m.rt.survey = m.rt.require_target = True
        full = (0,0,4056,3040)
        self.imx.config = {"roi":full}
        self.imx.set_inference_roi_abs.side_effect = lambda r:self.imx.config.update(roi=r)
        with patch.object(m, "run_frames", return_value=(.7,2,False,0)):
            m.run_camera(MagicMock(),self.imx)
        self.assertIn("no sustained", m.rt.error)

    def test_vision_survey_rejects_conflicting_args(self):
        with patch.object(m, "init_hardware") as hw, patch.object(m,"spawn") as spawn, \
                patch.object(sys, "argv", ["terminator.py","--vision-survey","--bench"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            m.main()
        hw.assert_not_called()
        spawn.assert_not_called()

    def test_no_motor_request_on_future_command(self):
        r = m.Range(7, 1, 40, 400, 0, 3, 11)
        self.assertFalse(any(m.plan_motion(m.Command(2,"DRIVE"),r,1,0,None,False)))

    def test_no_bypass_with_invalid_or_missing_range(self):
        # Regression matrix of boundary values and raw sensor error codes.
        for raw in (0, 1, 9, 16, 42, 95, 96, 105, 169, 170, 171, 200, 201, 280, 400, 2000, 2001, 8190):
            for status in (None, 4, 6, 9, 11, 15):
                for pan, tilt in ((0,0), (23,0), (43,0), (0,2), (0,-8)):
                    view = (m.HOME[0]+pan, m.HOME[1]+tilt, 0)
                    f = m.RangeFilter()
                    for i in range(3):
                        now = 1 + i*.06
                        r = f.feed(raw,now-.04,now,view,view,status)
                        for state in ("DRIVE","TURN"):
                            c = m.Command(now,state,direction=1)
                            valid = status == 11 and i == 2 and not (pan or tilt) and raw <= 2000
                            expect = valid and raw > (170 if state == "DRIVE" else 95)
                            self.assertEqual(all(m.plan_motion(c,r,now,0,None,False)), expect)
                            self.assertFalse(any(m.plan_motion(c,r,now+.25,0,None,False)))

    def test_reversal(self):
        drive = m.Drive()
        self.assertTrue(all(drive.step((24, 24), 1, 0.02, False)))
        self.assertEqual(drive.step((-21, 21), 1.02, 0.02, False), (0, 0))
        self.assertEqual(drive.step((-21, 21), 1.06, 0.02, False), (0, 0))
        self.assertLess(drive.step((-21, 21), 1.12, 0.02, False)[0], 0)


    def test_recover_24cm_was_stuck_in_halt(self):
        self.scene("HALT")
        self.pipe.nav.halt(self.time, m.Range(), 0, "BLOCKED")
        states = [self.frame(0, 240).state for _ in range(30)]
        self.assertIn("CENTER", states)
        self.assertEqual(states[-1], "DRIVE")
        self.assertGreaterEqual(states.index("CENTER"), 14)
        self.assertGreater(states.index("DRIVE"), states.index("CENTER") + 2)

    def test_near_boundary_stays_stopped(self):
        self.scene("HALT")
        self.pipe.nav.halt(self.time, m.Range(), 0, "NO EXIT")
        for mm in [201]*9 + [200] + [245]*6 + [8190] + [244]*7 + [95]*24:
            self.assertEqual(self.frame(0, mm).state, "HALT")

    def test_cannot_resume_from_repeated_or_sparse_samples(self):
        nav = m.Navigation()
        nav.halt(2, m.Range(), 0, "BLOCKED")
        for i in range(20):
            now = 3+i*.5
            sample = m.Range(i+1, now, 25, 250, 0, 3, 11)
            for j in range(6):
                nav.step(now+.01*j, sample, 0)
        self.assertEqual(nav.state, "HALT")

    def test_interrupted_right_resumes_and_acquire_stops(self):
        self.scene()
        nav = self.pipe.nav
        nav.go("RIGHT", self.time, m.rt.sample, 0)
        for score in (.56, .53, .59, .50, .56, .50):
            c = self.frame(score, 268)
            self.assertEqual(c.state, "ACQUIRE" if score >= .56 else "RIGHT")
            self.assertFalse(any(m.plan_motion(c, m.rt.sample, self.time, 0, None, False)))
            self.assertEqual(nav.state, "RIGHT")
            self.assertFalse(c.pulse)
        for _ in range(15):
            c = self.frame(0, 260)
            if c.state == "VERIFY":
                break
        self.assertEqual(c.state, "VERIFY")
        self.assertEqual(nav.options[-1], 26.0)

    def test_verify_single_95mm_is_not_latched(self):
        self.scene()
        nav = self.pipe.nav
        nav.go("VERIFY", self.time, m.rt.sample, 0)
        for mm in [95, 400, 400]:
            c = self.frame(0, mm)
            self.assertEqual(c.state, "VERIFY")
            self.assertFalse(any(m.plan_motion(c, m.rt.sample, self.time, 0, None, False)))
        for _ in range(8):
            c = self.frame(0, 400)
        self.assertEqual(c.state, "DRIVE")

    def test_verify_persistent_emergency_halts(self):
        self.scene()
        nav = self.pipe.nav
        nav.go("VERIFY", self.time, m.rt.sample, 0)
        for _ in range(150):
            c = self.frame(0, 95)
            self.assertIn(c.state, ("VERIFY", "HALT"))
        self.assertEqual(c.state, "HALT")

    def test_expired_side_cannot_turn(self):
        self.scene()
        nav = self.pipe.nav
        nav.go("VERIFY", self.time, m.rt.sample, 0)
        nav.options = {1: 60, -1: 18}
        nav.measured_at = {1: self.time - 4, -1: self.time - .5}
        nav.direction = 1
        for _ in range(15):
            c = self.frame(0, 120)
            self.assertNotEqual(c.state, "TURN")
        self.assertEqual((c.state, nav.direction), ("HALT", 0))

    def test_blocked_scene_from_log_one_retry_only(self):
        # Representative samples, not an invented 662-row CSV.
        self.scene()
        nav = self.pipe.nav
        nav.since = self.time
        sweeps = []
        for _ in range(380):
            angle = nav.angle(self.time)
            mm = {0: 105, 43: 16, -43: 270, 23: 105, -23: 232}[angle]
            c = self.frame(0, mm)
            self.assertFalse(any(m.plan_motion(c, m.rt.sample, self.time, 0, None, False)))
            self.assertFalse(c.pulse)
            if c.state in ("LEFT", "RIGHT") and (not sweeps or sweeps[-1] != nav.angle(self.time)):
                sweeps.append(nav.angle(self.time))
        self.assertEqual(sweeps, [43, -43, 23, -23])
        self.assertEqual(c.state, "HALT")

    def test_second_sweep_finds_open_side_and_short_turn(self):
        self.scene("HALT")
        nav = self.pipe.nav
        nav.halt(self.time, m.Range(), 0, "BLOCKED")
        output = []
        for _ in range(145):
            sign = nav.angle(self.time)
            c = self.frame(0, 400 if sign == -23 else 115)
            cmd = m.plan_motion(c, m.rt.sample, self.time, 0, None, False)
            if any(cmd):
                self.assertEqual(c.state, "TURN")
                self.assertEqual(c.direction, -1)
                self.assertTrue(cmd[0] > 0 > cmd[1])
                output.append(self.time)
        self.assertTrue(output)
        self.assertLessEqual(output[-1]-output[0], .56)

    def test_turn_budget_blocks_rescan(self):
        self.scene("HALT")
        n = self.pipe.nav
        n.halt(self.time, m.Range(), 0, "BLOCKED")
        n.attempts = 2
        for _ in range(150):
            self.assertEqual(self.frame(0, 140).state, "HALT")

    def test_probe_ignores_moving_samples_and_times_out(self):
        self.scene()
        m.rt.bench = m.rt.probe = True
        p = self.pipe.probe
        for i in range(60):
            now = 10 + i*.05
            p.step(now, m.Range(i+1, now-.04, 40, 400, 0, 3, 11), self.pipe.nav)
        self.assertIn("LEVEL", p.summary)
        self.assertIsNone(p.summary["LEVEL"])
        self.assertEqual(p.phase, "UP")
        m.rt.tof_fault = "BUS"
        p.step(now, m.Range(), self.pipe.nav)
        self.assertTrue(p.done)
        self.assertFalse(m.running)

    def test_never_reinterpret_malformed_detections_as_clear(self):
        self.scene("DRIVE")
        for value in (np.nan, np.inf, -1, 1.2):
            c = self.frame(value, 400)
            if value > 0:
                self.assertEqual(c.state, "WAIT_AI")
                self.assertFalse(c.pulse)
            else:
                self.assertEqual(self.pipe.vision.raw_count, 0)

    def test_advisory_small_box_does_not_enter_control(self):
        imx = MagicMock()
        for score in (.531, .91):
            imx.get_outputs.return_value = [
                np.array([[[140, 160, 150, 201]]]), np.array([[score]]), np.array([[0]]), np.array([[1]])]
            diag = m.Vision()
            boxes = m.parse_detections(imx, {"CnnOutputTensor": 1}, 640, 480, 320, 320, .56, None, diag)
            self.assertFalse(boxes)
            self.assertEqual(diag.note, "TOO SMALL")
            self.assertEqual(diag.box_wh, "20x62")
            self.assertIsNotNone(diag.small)
            self.assertIsNone(diag.preview)
            self.assertEqual(diag.status, "LOW SCORE" if score < .56 else "BOX FILTER")

    def test_other_class_and_empty_padding_do_not_override_detector(self):
        imx = MagicMock()
        imx.get_outputs.return_value = [
            np.array([[[.1,.1,.3,.4],[.2,.3,.4,.7]]]), np.array([[.99,.72]]),
            np.array([[1,0]]), np.array([[2]])]
        diag = m.Vision()
        boxes = m.parse_detections(imx, {"CnnOutputTensor":1}, 640, 480, 320, 320, .56, None, diag)
        self.assertEqual((len(boxes), diag.target_peak, diag.cls), (1, .72, 1))
        imx.get_outputs.return_value[3] = np.array([[0]])
        diag = m.Vision()
        boxes = m.parse_detections(imx, {"CnnOutputTensor":1}, 640, 480, 320, 320, .56, None, diag)
        self.assertEqual((len(boxes), diag.note), (0, "COUNT ZERO / PADDED"))

    def test_two_figures_score_crossover_does_not_break_check(self):
        self.scene()
        m.rt.check = True
        for i in range(6):
            self.time += .05
            self.imx.get_outputs.return_value = [
                np.array([[[.10,.15,.20,.44],[.66,.2,.78,.52]]]),
                np.array([[.8,.75] if i%2 == 0 else [.7,.85]]), np.zeros((1,2)), np.array([[2]])]
            self.pipe.update(self.time,self.imx,{"CnnOutputTensor": 1},640,480,320,320)
            self.assertLess(self.pipe.track.bbox[4], 200)
            self.assertEqual(m.rt.command.state, "CHECK")
            self.assertFalse(self.pipe.track.locked)

    def test_survey_only_changes_roi_in_check(self):
        self.scene()
        with self.assertRaises(RuntimeError):
            m.set_survey_roi(self.imx, (0,0,1,1))
        self.imx.set_inference_roi_abs.assert_not_called()
        m.rt.check = m.rt.survey = m.rt.vision_only = True
        full = (0,0,4056,3040)
        self.imx.config = {"roi":full}
        with self.assertRaisesRegex(RuntimeError, "not applied"):
            m.set_survey_roi(self.imx, (100,100,100,100))
        self.imx.set_inference_roi_abs.side_effect = lambda r:self.imx.config.update(roi=r)
        with patch.object(m, "run_frames", side_effect=[(.4,0,False,0), RuntimeError("failure")]):
            with self.assertRaisesRegex(RuntimeError, "failure"):
                m.run_camera(MagicMock(), self.imx)
        self.assertEqual(self.imx.config["roi"], full)

    def test_camera_survey_all_phases_and_cleanup(self):
        self.scene()
        self.frame(.9)
        m.rt.check = m.rt.survey = m.rt.vision_only = True
        m.rt.require_target = True
        full = (0,0,4056,3040)
        self.imx.config = {"roi":full}
        self.imx.set_inference_roi_abs.side_effect = lambda r:self.imx.config.update(roi=r)
        self.imx.get_input_size.return_value = (320,320)
        cam = MagicMock()
        req = cam.capture_request.return_value
        req.get_metadata.side_effect = lambda: {"CnnOutputTensor":1, "ScalerCrop": (2,0,4052,3040),
                                                 "SensorTimestamp":m.optics.sensor_clock_ns()}
        with patch.object(m.Pipeline,"publish"), patch.object(m,"shared_jpeg_bytes",b"jpg"), \
                patch.object(m.cv2,"cvtColor",return_value=self.pattern()):
            m.run_camera(cam,self.imx)
        self.assertEqual(req.release.call_count, 4*(12+60))
        self.assertEqual(self.imx.config["roi"], full)
        self.assertFalse(m.rt.error)
        self.assertEqual(m.rt.command.state, "CHECK")
        self.assertFalse(m.rt.command.pulse)
        self.assertEqual(m.rt.motors, (0,0))

    def test_zoom_maps_boxes_to_full_field(self):
        full = (0,0,4056,3040)
        rect = dict(m.survey_rects(full))["ZOOM"]
        roi = m.hud_roi(rect,(2,0,4052,3040),640,480)
        imx = MagicMock()
        imx.get_outputs.return_value = [
            np.array([[[.4,.25,.6,.75]]]), np.array([[.9]]), np.array([[0]]), np.array([[1]])]
        boxes = m.parse_detections(imx,{"CnnOutputTensor":1},640,480,320,320,.56,None,m.Vision(),roi)
        self.assertEqual(boxes[0][1][:4], (296,180,48,120))

    def test_shape_overlay_cannot_change_command(self):
        self.scene()
        m.rt.check = True
        self.frame(0, 105)
        current = m.rt.command
        with patch.object(m,"light_shapes",return_value=((30,70,20,50),)), \
                patch.object(m,"draw_hud"), patch.object(m.cv2,"imencode",return_value=(False,None)):
            self.pipe.publish(self.time,np.zeros((480,640,3),np.uint8),"EMPTY")
        self.assertEqual(len(m.telemetry["shapes"]),1)
        self.assertFalse(m.telemetry["locked"] or m.telemetry["preview"] or m.telemetry["target"])
        self.assertIs(m.rt.command,current)
        self.assertFalse(current.pulse)
        self.assertFalse(m.light_shapes(np.full((480,640,3),233,np.uint8)))
        self.assertFalse(m.light_shapes(np.zeros((480,640,3),np.uint8)))

    def test_vision_survey_no_hat_or_bus(self):
        m.rt.power.available = False
        with patch.object(m,"init_hardware") as hw, patch.object(m,"spawn") as spawn, \
                patch.object(m,"run_camera") as camera, patch.object(m,"signal"), patch.object(m,"socket"), \
                patch.object(m,"stage"), patch.object(sys,"argv",["terminator.py","--vision-survey"]):
            m.main()
            hw.assert_not_called()
            spawn.assert_not_called()
            camera.assert_called_once()
            self.assertTrue(m.rt.check and m.rt.vision_only and m.rt.survey and m.DRY_RUN)


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()):
        unittest.main(verbosity=2)
