from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
from fastapi.testclient import TestClient

from aerovision.capabilities import studio_capabilities
from aerovision.config import Settings
from aerovision.studio import create_app
from aerovision.video_files import open_local_video, synthetic_avi_writer


class PlatformCapabilitiesTests(unittest.TestCase):
    def test_explicit_matrix(self):
        for name, machine, available, backend, live in (
            ("linux", "x86_64", False, "v4l2", True),
            ("win32", "AMD64", True, "dshow", True),
            ("win32", "AMD64", False, "files-only", False),
            ("darwin", "x86_64", True, "avfoundation", True),
            ("darwin", "x86_64", False, "files-only", False),
            ("darwin", "arm64", True, "files-only", False),
            ("other", "x86_64", True, "files-only", False),
        ):
            with (self.subTest(name=name, machine=machine, available=available),
                  patch("aerovision.capabilities.backend_available", return_value=available)):
                support = studio_capabilities(name, machine=machine)
                self.assertEqual((support.capture_backend, support.live_preview, support.live_recognition),
                                 (backend, live, live))
                self.assertTrue(support.photo_upload and support.video_upload and support.file_replay)
                self.assertFalse(support.remote_processing)

    def test_files_only_does_not_query_or_start_capture(self):
        with (TemporaryDirectory() as temporary,
              patch("aerovision.studio.studio_capabilities", return_value=studio_capabilities("darwin", machine="arm64")),
              patch("aerovision.studio.camera_inventory") as list_ocr,
              patch("aerovision.studio_additions.camera_inventory") as list_fpv,
              patch("aerovision.studio_additions.camera_source") as source,
              TestClient(create_app(Settings(data_dir=Path(temporary)))) as client):
            settings = client.get("/api/settings").json()
            fpv = client.get("/api/fpv/devices").json()
            self.assertEqual(settings["capture_backend"], "files-only")
            self.assertEqual(fpv["capabilities"], settings["capabilities"])
            self.assertEqual(fpv["devices"], [])
            self.assertTrue(fpv["scenarios"])
            self.assertEqual(client.get("/api/devices").json(), [])
            self.assertEqual(client.post("/api/camera/0").status_code, 501)
            self.assertEqual(client.post("/api/fpv/device").status_code, 501)
            self.assertEqual(client.post("/api/fpv/replay", content=b"").status_code, 422)
            list_ocr.assert_not_called()
            list_fpv.assert_not_called()
            source.assert_not_called()


class LocalFileVideoTests(unittest.TestCase):
    def test_macos_avi_prefers_mjpeg_and_fallback_stays_bounded(self):
        path = Path("test.AVI")
        first, fallback = Mock(), Mock()
        first.isOpened.return_value = False
        with (patch("aerovision.video_files.sys", platform="darwin"),
              patch("aerovision.video_files.cv2.VideoCapture", side_effect=[first, fallback]) as capture):
            self.assertIs(open_local_video(path), fallback)
        first.release.assert_called_once_with()
        self.assertEqual(capture.call_args_list[0].args, (str(path), cv2.CAP_OPENCV_MJPEG))
        self.assertEqual(capture.call_args_list[1].args,
                         (str(path), cv2.CAP_FFMPEG,
                          [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000]))

    def test_macos_synthetic_writer_selects_mjpeg(self):
        with (patch("aerovision.video_files.sys", platform="darwin"),
              patch("aerovision.video_files.cv2.VideoWriter") as writer):
            synthetic_avi_writer(Path("file.avi"), 25, (480, 320))
        writer.assert_called_once_with("file.avi", cv2.CAP_OPENCV_MJPEG,
                                       cv2.VideoWriter_fourcc(*"MJPG"), 25, (480, 320))
