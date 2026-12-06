"""Container image checks. Need a running Docker daemon: run with ``--run-docker``."""

import subprocess
from pathlib import Path

import pytest

from qshield.aws import image
from qshield.aws.image import image_tag

pytestmark = pytest.mark.docker


def test_cpu_image_imports_ml_stack(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    ref = image.build_image("cpu", image_tag(allow_dirty=True))

    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            ref,
            "python",
            "-c",
            "import torch, transformers, onnxruntime, sklearn_crfsuite, seqeval; "
            "assert not torch.cuda.is_available()",
        ],
        check=True,
    )


def test_gpu_image_imports_cu126_stack(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    ref = image.build_image("gpu", image_tag(allow_dirty=True))

    # No GPU is needed: the cu126 wheel only has to import and report its CUDA build.
    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            ref,
            "python",
            "-c",
            "import torch, transformers, onnxruntime, sklearn_crfsuite; "
            "print(torch.__version__, torch.version.cuda)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "+cu126" in result.stdout, result.stdout
