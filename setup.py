"""Julietta build: drives CMake (CPU or CPU+CUDA) and places the compiled
extension module into the julietta package directory."""

import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Optional

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _vsdevcmd() -> Optional[str]:
    """Locate vcvars64.bat on Windows so Ninja/nvcc can find cl.exe."""
    if shutil.which("cl"):
        return None
    vswhere = os.path.join(
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        "Microsoft Visual Studio",
        "Installer",
        "vswhere.exe",
    )
    if not os.path.exists(vswhere):
        return None
    try:
        root = subprocess.run(
            [
                vswhere,
                "-utf8",
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            capture_output=True,
            encoding="utf-8",
            check=True,
        ).stdout.strip()
    except subprocess.CalledProcessError:
        return None
    if not root:
        return None
    for candidate in (
        os.path.join(root, "VC", "Auxiliary", "Build", "vcvars64.bat"),
        os.path.join(root, "Common7", "Tools", "VsDevCmd.bat"),
    ):
        if os.path.exists(candidate):
            return candidate
    return None


def _build_env() -> Optional[dict[str, str]]:
    """Keep user paths out of batch syntax, including non-ASCII checkouts."""
    vsdev = _vsdevcmd() if os.name == "nt" else None
    if not vsdev:
        return None
    output = subprocess.check_output(
        ["cmd.exe", "/d", "/u", "/c", "call", vsdev, ">nul", "&&", "set"],
        encoding="utf-16le",
    )
    env = {}
    for line in output.splitlines():
        key, sep, value = line.partition("=")
        if key and sep:
            env[key.upper()] = value
    if "PATH" not in env:
        raise RuntimeError("Could not initialize the Visual Studio environment")
    return env


class CMakeExtension(Extension):
    def __init__(self, name: str) -> None:
        super().__init__(name, sources=[])


class CMakeBuild(build_ext):
    def build_extension(self, ext: Extension) -> None:
        import pybind11

        target = Path(self.get_ext_fullpath(ext.name)).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        build_temp = Path(self.build_temp).resolve()
        env = _build_env()
        ncpu = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or str(os.cpu_count() or 4)
        cmake_args = [
            "-G",
            "Ninja",
            "-DPython3_EXECUTABLE={}".format(sys.executable),
            "-Dpybind11_DIR={}".format(pybind11.get_cmake_dir()),
            f"-DJULIETTA_VERSION={self.distribution.get_version()}",
            "-DJULIETTA_REQUIRE_CUDA=" + os.environ.get("JULIETTA_REQUIRE_CUDA", "OFF"),
            "-DCMAKE_BUILD_TYPE=Release",
        ]
        subprocess.run(
            [
                "cmake",
                "-S",
                Path(__file__).resolve().parent,
                "-B",
                build_temp,
                *cmake_args,
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", build_temp, "--parallel", ncpu], env=env, check=True
        )
        # Only take the extension for the active interpreter and build.
        module = "_core" + sysconfig.get_config_var("EXT_SUFFIX")
        shutil.copy2(build_temp / "julietta" / module, target)


setup(
    ext_modules=[CMakeExtension("julietta._core")],
    cmdclass={"build_ext": CMakeBuild},
)
