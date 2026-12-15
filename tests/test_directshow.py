from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from aerovision import directshow as ds
from aerovision.config import CameraOptions
from aerovision.domain import AeroVisionError
from aerovision.fpv import Measurements


def receiver(index=0, path="usb-test"):
    return SimpleNamespace(index=index, path=path, name="MS210x", vid=0x534D, pid=0x21)


@patch.object(ds, "enumerate_devices", return_value=[receiver()])
class DirectShowTests(unittest.TestCase):
    def source(self):
        row, = ds.inventory()
        self.assertEqual(row["usb_id"], "534d:0021")
        self.assertIsNone(row["driver"])
        self.assertFalse(row["formats"])
        return ds.DeviceSource(row["path"], CameraOptions(fourcc="YUY2"))

    def test_disconnect_and_new_index(self, devices):
        source = self.source()
        devices.return_value = [receiver(path="another")]
        with self.assertRaises(AeroVisionError), source.open():
            self.fail()
        devices.return_value.append(receiver(2))
        capture = Mock()
        capture.read.side_effect = [(True, np.zeros((48, 64, 3), np.uint8)), (False, None)]
        with patch.object(cv2, "VideoCapture", return_value=capture) as open_camera:
            with self.assertRaisesRegex(AeroVisionError, "Нет кадров"), source.open() as stream:
                open_camera.assert_called_once_with(2, cv2.CAP_DSHOW)
                packet = stream.read(Event())
                self.assertEqual(stream.settings["width"], 64)
                self.assertIsNone(stream.settings["fps"])
                self.assertIsNone(packet.sequence)
                metrics = Measurements()
                metrics.observe(packet)
                self.assertIsNone(metrics.snapshot()["sequence_gaps"])
                stream.read(Event())
        capture.release.assert_called_once()

    def test_failed_open_releases_device(self, devices):
        source = self.source()
        camera = Mock()
        camera.isOpened.return_value = False
        with patch.object(cv2, "VideoCapture", return_value=camera):
            for _ in range(2):
                with self.assertRaisesRegex(AeroVisionError, "DirectShow"), source.open():
                    self.fail()
        self.assertEqual(camera.release.call_count, 2)
