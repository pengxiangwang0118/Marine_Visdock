"""基础运行环境、包导入与基准演示 XML 冒烟测试。"""

import importlib

import mujoco
import pytest
import torch

import marine_visdock


@pytest.mark.parametrize(
    "module_name",
    [
        "mujoco",
        "gymnasium",
        "torch",
        "numpy",
        "scipy",
        "matplotlib",
        "cv2",
        "tensorboard",
        "yaml",
        "pandas",
        "tqdm",
    ],
)
def test_required_packages_importable(module_name: str) -> None:
    mod = importlib.import_module(module_name)
    assert mod is not None


def test_project_paths_exist() -> None:
    assert marine_visdock.PROJECT_ROOT.is_dir()
    assert marine_visdock.ASSETS_DIR.is_dir()
    assert marine_visdock.CONFIGS_DIR.is_dir()


def test_demo_xml_loads_and_steps() -> None:
    demo_xml = marine_visdock.PROJECT_ROOT / "demo_usv_berthing.xml"
    assert demo_xml.is_file(), f"Missing demo XML: {demo_xml}"

    model = mujoco.MjModel.from_xml_path(str(demo_xml))
    data = mujoco.MjData(model)
    assert model.nq == 3
    assert model.nv == 3
    assert model.nu == 3

    data.ctrl[0] = 20.0
    data.ctrl[1] = 20.0
    for _ in range(50):
        mujoco.mj_step(model, data)

    assert data.qpos[0] > 0.0


def test_torch_cuda_available_and_functional() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available in current runtime")
    x = torch.randn(32, 32, device="cuda")
    y = x @ x.T
    torch.cuda.synchronize()
    assert y.shape == (32, 32)
    assert y.device.type == "cuda"
