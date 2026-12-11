"""Julietta build: drives CMake (CPU or CPU+CUDA) and places the compiled
extension module into the julietta package directory."""

import os
import platform
import shutil
import subprocess
import sys
import sysconfig

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _vsdevcmd():
    """Locate vcvars64.bat on Windows so Ninja/nvcc can find cl.exe."""
    if shutil.which("cl"):
        return None
    vswhere = os.path.join(
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        "Microsoft Visual Studio", "Installer", "vswhere.exe",
    )
    if not os.path.exists(vswhere):
        return None
    try:
        root = subprocess.run(
            [vswhere, "-latest", "-products", "*",
             "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
             "-property", "installationPath"],
            capture_output=True, text=True, check=True).stdout.strip()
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


def _run(cmd, **kw):
    if platform.system() == "Windows":
        vsdev = _vsdevcmd()
        if vsdev:
            # cmd.exe does not understand Python's \" escaping, so route the
            # command through a temporary batch file instead of cmd /c "...",
            # which mangles embedded quotes around the vcvars path.
            script = 'call "{}" && {}'.format(vsdev, subprocess.list2cmdline(cmd))
            bat = os.path.join(kw.get("cwd") or os.getcwd(), "_julietta_run.bat")
            with open(bat, "w", encoding="utf-8") as f:
                f.write("@echo off\r\n" + script + "\r\n")
            try:
                return subprocess.run(["cmd", "/c", bat], check=True, **kw)
            finally:
                try:
                    os.remove(bat)
                except OSError:
                    pass
    return subprocess.run(cmd, check=True, **kw)


class CMakeExtension(Extension):
    def __init__(self, name):
        super().__init__(name, sources=[])


class CMakeBuild(build_ext):
    def build_extension(self, ext):
        import pybind11

        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
        os.makedirs(extdir, exist_ok=True)

        build_temp = os.path.abspath(self.build_temp)
        os.makedirs(build_temp, exist_ok=True)

        ncpu = os.cpu_count() or 4
        cmake_args = [
            "-G", "Ninja",
            "-DPython3_EXECUTABLE={}".format(sys.executable),
            "-Dpybind11_DIR={}".format(pybind11.get_cmake_dir()),
            "-DCMAKE_BUILD_TYPE=Release",
        ]

        self.announce("configuring Julietta (CMake)", level=3)
        _run(["cmake", "-S", os.path.abspath(os.path.dirname(__file__)),
              "-B", build_temp] + cmake_args, cwd=build_temp)

        self.announce("building Julietta (CMake, {} jobs)".format(ncpu), level=3)
        _run(["cmake", "--build", build_temp, "--parallel", str(ncpu)], cwd=build_temp)

        # locate the compiled module and copy it into the package dir
        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        copied = False
        for root, _dirs, files in os.walk(build_temp):
            for f in files:
                if f.startswith("_core") and (f.endswith(ext_suffix) or
                                              f.endswith(".pyd") or f.endswith(".so")):
                    target = os.path.join(extdir, os.path.basename(f))
                    shutil.copy2(os.path.join(root, f), target)
                    copied = True
        if not copied:
            raise RuntimeError("Julietta build did not produce a compiled _core module")


setup(
    ext_modules=[CMakeExtension("julietta._core")],
    cmdclass={"build_ext": CMakeBuild},
)
