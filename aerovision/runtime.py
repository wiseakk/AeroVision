from functools import cache
from pathlib import Path
import threading

import numpy as np
import onnxruntime as ort

from .config import Device
from .domain import AeroVisionError


ORT_FAILURES = (
    ort.capi.onnxruntime_pybind11_state.Fail,
    ort.capi.onnxruntime_pybind11_state.InvalidProtobuf,
    ort.capi.onnxruntime_pybind11_state.InvalidGraph,
    ort.capi.onnxruntime_pybind11_state.InvalidArgument,
    ort.capi.onnxruntime_pybind11_state.NoSuchFile,
    ort.capi.onnxruntime_pybind11_state.RuntimeException,
    ort.capi.onnxruntime_pybind11_state.EPFail,
)


@cache
def prepare_cuda() -> None:
    ort.preload_dlls(directory="")


class Inference:
    def __init__(self, path: Path, requested: Device):
        if not path.is_file():
            raise AeroVisionError(f"Модель {path.name} отсутствует. Запустите scripts/fetch_models.sh.")
        ort.disable_telemetry_events()
        self.path = path
        self.lock = threading.Lock()
        providers = ["CPUExecutionProvider"]
        self.note = None
        if requested != "cpu":
            if "CUDAExecutionProvider" in ort.get_available_providers():
                prepare_cuda()
                providers.insert(0, "CUDAExecutionProvider")
            else:
                self.note = "CUDA Execution Provider недоступен. Используется CPU."
        try:
            self.session = self._open(providers)
        except (RuntimeError, ValueError, *ORT_FAILURES) as error:
            if len(providers) == 1:
                raise AeroVisionError(f"Не удалось загрузить модель {path.name}: {error}") from error
            self.note = "Инициализация CUDA завершилась ошибкой. Используется CPU."
            self.session = self._open_cpu()
        if len(providers) > 1 and self.device == "cpu" and not self.note:
            self.note = "Библиотеки или устройство CUDA недоступны. Используется CPU."

    def _open(self, providers: list[str]):
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        return ort.InferenceSession(str(self.path), sess_options=options, providers=providers)

    def _open_cpu(self):
        try:
            return self._open(["CPUExecutionProvider"])
        except (RuntimeError, ValueError, *ORT_FAILURES) as error:
            raise AeroVisionError(f"Не удалось загрузить модель {self.path.name}: {error}") from error

    @property
    def device(self) -> str:
        return "cuda" if "CUDAExecutionProvider" in self.session.get_providers() else "cpu"

    def run(self, tensor: np.ndarray) -> np.ndarray:
        with self.lock:
            previous_device = self.device
            try:
                output = self.session.run(None, {self.session.get_inputs()[0].name: tensor})[0]
                if previous_device == "cuda" and self.device == "cpu":
                    self.note = "Во время вывода CUDA переключилась на CPU."
                return output
            except (RuntimeError, *ORT_FAILURES) as error:
                if previous_device != "cuda":
                    raise AeroVisionError(f"Ошибка вывода {self.path.name}: {error}") from error
                self.session = self._open_cpu()
                self.note = "Вывод на CUDA завершился ошибкой. Используется CPU."
                try:
                    return self.session.run(None, {self.session.get_inputs()[0].name: tensor})[0]
                except (RuntimeError, *ORT_FAILURES) as cpu_error:
                    raise AeroVisionError(f"Ошибка вывода {self.path.name}: {cpu_error}") from cpu_error
