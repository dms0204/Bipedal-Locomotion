"""Check that this Python environment matches requirements-lock.txt and can run JAX/MJX.

Usage:
    python scripts/check_env.py                  # training machine: requires 2 GPUs
    python scripts/check_env.py --require-gpus 0 # CPU-only machine

Exits with a non-zero status if any check fails.
"""

import argparse
import platform
import sys
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement

LOCK_FILE = Path(__file__).resolve().parent.parent / "requirements-lock.txt"
G1_TASK = "G1JoystickFlatTerrain"


def check_lock() -> list:
    """Returns the locked packages that are missing or at a different version."""
    problems = []
    checked = 0
    for line in LOCK_FILE.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(("#", " ")):
            continue
        req = Requirement(line)
        if req.marker is not None and not req.marker.evaluate():
            continue
        checked += 1
        try:
            installed = metadata.version(req.name)
        except metadata.PackageNotFoundError:
            problems.append(f"{req.name}: not installed (locked {req.specifier})")
            continue
        if not req.specifier.contains(installed, prereleases=True):
            problems.append(f"{req.name}: installed {installed}, locked {req.specifier}")
    print(f"Lock file: {checked} packages apply to this platform, {len(problems)} mismatched")
    return problems


def check_stack() -> list:
    """Imports the RL stack, steps a tiny MJX model and looks up the G1 task."""
    import jax
    import mujoco
    from mujoco import mjx
    from brax.training.agents.ppo import train as _ppo_train  # noqa: F401
    from mujoco_playground import registry

    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body pos='0 0 1'><freejoint/>"
        "<geom type='sphere' size='0.1'/></body></worldbody></mujoco>"
    )
    mjx_model = mjx.put_model(model)
    data = jax.jit(mjx.step)(mjx_model, mjx.make_data(mjx_model))
    problems = []
    if not float(data.qvel[2]) < 0.0:
        problems.append("MJX step did not apply gravity")
    print(f"MJX jitted step: ok (vertical velocity {float(data.qvel[2]):.4f} m/s)")

    if G1_TASK in registry.ALL_ENVS:
        print(f"Playground task registered: {G1_TASK}")
    else:
        problems.append(f"{G1_TASK} is not registered in this Playground version")
    return problems


def check_devices(require_gpus: int) -> list:
    """Reports JAX devices and fails if fewer GPUs than required are visible."""
    import jax

    devices = jax.devices()
    gpus = [d for d in devices if d.platform == "gpu"]
    print(f"JAX {jax.__version__}, backend {jax.default_backend()}, devices:")
    for d in devices:
        print(f"  [{d.id}] {d.device_kind} (platform={d.platform})")
    if len(gpus) < require_gpus:
        return [f"{require_gpus} GPU(s) required, JAX sees {len(gpus)}"]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the pinned project environment")
    parser.add_argument("--require-gpus", type=int, default=2, help="Minimum GPUs JAX must see")
    args = parser.parse_args()

    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    problems = check_lock()
    for check in (check_stack, lambda: check_devices(args.require_gpus)):
        try:
            problems += check()
        except Exception as exc:  # report every failing check, not only the first
            problems.append(f"{type(exc).__name__}: {exc}")

    if problems:
        print("\nFAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nOK: environment checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
