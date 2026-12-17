from io import BytesIO
from pathlib import Path
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np

from aerovision import native_camera as native
from aerovision.config import CameraOptions
from aerovision.domain import AeroVisionError


DSHOW = r'''
[dshow @ 0001] "USB Video" (video)
[dshow @ 0001]   Alternative name "@device_pnp_\\?\usb#vid_534d&pid_0021"
[dshow @ 0001] "Microphone" (audio)
[dshow @ 0001]   Alternative name "@device_cm_audio"
'''
AVF = '''
[AVFoundation indev @ 0x123] AVFoundation video devices:
[AVFoundation indev @ 0x123] [0] USB camera
[AVFoundation indev @ 0x123] [1] FaceTime HD Camera
[AVFoundation indev @ 0x123] [2] Capture screen 0
[AVFoundation indev @ 0x123] AVFoundation audio devices:
[AVFoundation indev @ 0x123] [0] Microphone
'''


class NativeCameraTests(unittest.TestCase):
    def test_inventory_only_exposes_opaque_camera_ids(self):
        for backend, source, names in (
            ("dshow", DSHOW, ["USB Video"]),
            ("avfoundation", AVF, ["USB camera", "FaceTime HD Camera"]),
        ):
            with self.subTest(backend=backend), patch.object(native, "_list", return_value=source):
                rows = native.inventory(backend)
                self.assertEqual([row["label"] for row in rows], names)
                for row in rows:
                    self.assertRegex(row["path"], rf"^{backend}-[a-f0-9]{{16}}$")
                    self.assertNotIn("selector", row)
                    self.assertTrue(row["streamable"])
                if backend == "dshow":
                    self.assertEqual(rows[0]["usb_id"], "534d:0021")

    def test_ambiguous_macos_labels_are_not_selectable(self):
        scan = AVF.replace("FaceTime HD Camera", "USB camera extended")
        with patch.object(native, "_list", return_value=scan):
            self.assertEqual([row["label"] for row in native.inventory("avfoundation")],
                             ["USB camera extended"])

    def test_invalid_or_unlisted_selector_never_launches_capture(self):
        for backend, path in (("avfoundation", "2:none"),
                              ("avfoundation", "avfoundation-0000000000000000"),
                              ("dshow", "https://example.com/cam")):
            with (self.subTest(backend=backend), patch.object(native, "_list", return_value=AVF),
                  patch.object(native, "_ffmpeg", return_value=Path("/bin/ffmpeg")),
                  patch.object(native.subprocess, "Popen") as start):
                with self.assertRaises(AeroVisionError):
                    with native.NativeDeviceSource(path, CameraOptions(), backend).open():
                        self.fail("unvalidated input opened")
                start.assert_not_called()

    def test_frame_and_cleanup(self):
        camera = CameraOptions(width=16, height=8, fourcc="YUY2")
        process = Mock(stdout=BytesIO(bytes([20]) * 16 * 8 * 3), stderr=BytesIO())
        process.poll.return_value = None
        with (patch.object(native, "_list", return_value=DSHOW),
              patch.object(native, "_ffmpeg", return_value=Path("/bin/ffmpeg")),
              patch.object(native.subprocess, "Popen", return_value=process) as start):
            path = native.inventory("dshow")[0]["path"]
            with native.NativeDeviceSource(path, camera, "dshow").open() as source:
                image = source.read(Event()).image
                self.assertEqual(image.shape, (8, 16, 3))
                self.assertTrue(np.all(image == 20))
                self.assertIsNone(source.settings["fps"])
                self.assertIsNone(source.settings["format"])
            cmd = start.call_args.args[0]
            self.assertEqual(cmd[cmd.index("-f") + 1], "dshow")
            self.assertTrue(cmd[cmd.index("-i") + 1].startswith("video=@device_pnp_"))
            self.assertIn("-an", cmd)
            process.terminate.assert_called_once()
            self.assertTrue(process.stdout.closed and process.stderr.closed)

    def test_permission_hint_is_not_a_permission_claim(self):
        self.assertIn("Камера", native._failure("avfoundation", ""))
        self.assertIn("доступ", native._failure("dshow", "Access is denied"))

    def test_auto_retries_only_an_advertised_camera_mode(self):
        process = Mock(stdout=BytesIO(), stderr=BytesIO(
            b'[avfoundation @ 0x123] Selected framerate not supported\n'
            b'[avfoundation @ 0x123] 640x480@[15.000000 30.000000]fps\n'))
        good = Mock(stdout=BytesIO(bytes(16 * 8 * 3)), stderr=BytesIO())
        process.poll.return_value = good.poll.return_value = None
        with (patch.object(native, "_list", return_value=AVF),
              patch.object(native, "_ffmpeg", return_value=Path("/bin/ffmpeg")),
              patch.object(native.subprocess, "Popen", side_effect=[process, good]) as start):
            path = native.inventory("avfoundation")[0]["path"]
            camera = CameraOptions(width=16, height=8, fourcc="AUTO")
            with native.NativeDeviceSource(path, camera, "avfoundation").open() as source:
                self.assertIsNotNone(source.read(Event()))
                first, second = [call.args[0] for call in start.call_args_list]
                self.assertNotIn("-framerate", first)
                self.assertEqual(second[second.index("-framerate") + 1], "30.0")
                self.assertEqual(second[second.index("-video_size") + 1], "640x480")
                self.assertEqual(second[second.index("-i") + 1], "USB camera:none")

    def test_numeric_and_reserved_prefixes_cannot_be_camera_selectors(self):
        for label in ("2 UVC", "+2 Camera", "defaultCam", "noneCam", "Capture screen 9"):
            with patch.object(native, "_list", return_value=AVF.replace("USB camera", label)):
                self.assertEqual([row["label"] for row in native.inventory("avfoundation")],
                                 ["FaceTime HD Camera"])
