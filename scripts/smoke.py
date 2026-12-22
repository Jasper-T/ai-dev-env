import argparse
import io
import platform
import subprocess
import sys
from ctypes import CDLL
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import tensorrt
import torch
import torchvision
from fastapi import FastAPI, Form
from fastapi.testclient import TestClient


CUDA_ABI = {
    "11.8": (8, {"libcudart.so.11.0", "libcublas.so.11", "libcudnn.so.8"}),
    "12.9": (9, {"libcudart.so.12", "libcublas.so.12", "libcudnn.so.9"}),
}


def model_bytes(cuda_version):
    model = io.BytesIO()
    # PyTorch 2.3 uses the TorchScript exporter and 2.10 defaults to Dynamo.
    exporter_options = {"dynamo": False} if cuda_version == "12.9" else {}
    torch.onnx.export(torch.nn.ReLU(), torch.ones(2), model, opset_version=17, **exporter_options)
    return model.getvalue()


def check_cpu(model, cuda_version):
    assert platform.machine() == "x86_64"
    assert sys.version_info[:2] == (3, 12)
    assert cv2.__version__ == "4.11.0"
    assert tensorrt.__version__.split(".")[0] == "10"
    assert {"CUDAExecutionProvider", "TensorrtExecutionProvider"} <= set(ort.get_available_providers())
    assert torch.version.cuda == cuda_version
    cudnn_major, cuda_libraries = CUDA_ABI[cuda_version]
    cudnn_version = torch.backends.cudnn.version()
    assert str(cudnn_version).startswith(str(cudnn_major)), cudnn_version
    assert torchvision.extension._has_ops()

    providers_dir = Path(ort.__file__).parent / "capi"
    tensorrt_libraries = {"libnvinfer.so.10", "libnvinfer_plugin.so.10", "libnvonnxparser.so.10"}
    for library in sorted(cuda_libraries | tensorrt_libraries):
        CDLL(library)
    for provider in ("cuda", "tensorrt"):
        library_path = providers_dir / f"libonnxruntime_providers_{provider}.so"
        dependencies = subprocess.check_output(["ldd", library_path], text=True)
        assert "not found" not in dependencies, dependencies

    values = np.array([-2, 3], dtype=np.float32)
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    result, = session.run(None, {session.get_inputs()[0].name: values})
    np.testing.assert_array_equal(result, [0, 3])

    app = FastAPI()

    @app.post("/echo")
    def echo(message: str = Form()):
        return {"message": message}

    with TestClient(app) as client:
        response = client.post("/echo", files={"message": (None, cuda_version)})
        response.raise_for_status()
        assert response.json() == {"message": cuda_version}

    print(f"CPU smoke passed: CUDA {cuda_version}/cuDNN {cudnn_major}, TensorRT, PyTorch export, ORT and FastAPI")


def check_gpu_provider(model, provider):
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(model, sess_options=options, providers=[provider])
    assert session.get_providers()[0] == provider, session.get_providers()
    session.disable_fallback()

    values = ort.OrtValue.ortvalue_from_numpy(np.array([-2, 3], dtype=np.float32), "cuda", 0)
    binding = session.io_binding()
    binding.bind_ortvalue_input(session.get_inputs()[0].name, values)
    binding.bind_output(session.get_outputs()[0].name, "cuda", 0)
    session.run_with_iobinding(binding)
    result, = binding.get_outputs()
    assert result.device_name() == "cuda"
    host_result, = binding.copy_outputs_to_cpu()
    np.testing.assert_array_equal(host_result, [0, 3])
    print(f"GPU smoke passed: ORT {provider} Relu")


def check_gpu(model):
    for provider in ("CUDAExecutionProvider", "TensorrtExecutionProvider"):
        check_gpu_provider(model, provider)
    assert torch.cuda.is_available()
    values = torch.tensor([-2.0, 3.0], device="cuda")
    assert values.square().cpu().tolist() == [4.0, 9.0]
    print("GPU smoke passed: PyTorch CUDA square")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the CUDA development image.")
    parser.add_argument("--cuda", required=True, choices=CUDA_ABI, help="expected CUDA toolkit version")
    parser.add_argument("--gpu", action="store_true", help="also run operators on GPU 0")
    args = parser.parse_args()
    model = model_bytes(args.cuda)
    check_cpu(model, args.cuda)
    if args.gpu:
        check_gpu(model)
