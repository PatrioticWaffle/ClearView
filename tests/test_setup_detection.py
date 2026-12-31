"""Checks scripts/setup.sh picks the right builds and presets on each kind of machine.

Each case fakes the OS (/etc/os-release), the amdgpu KFD topology in sysfs, and the
nvidia-smi / lspci commands, then runs the installer with --dry-run (which changes nothing).
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / "scripts" / "setup.sh"
ANSI = re.compile(r"\x1b\[[0-9;]*m")

DEBIAN = 'PRETTY_NAME="Debian GNU/Linux 13 (trixie)"\nID=debian\n'
FEDORA = 'PRETTY_NAME="Fedora Linux 43 (Workstation Edition)"\nID=fedora\n'
NOBARA = 'PRETTY_NAME="Nobara Linux 44 (KDE Plasma Desktop Edition)"\nID=nobara\nID_LIKE="rhel centos fedora"\n'

LSPCI_AMD = "03:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI] [1002:15bf]"
LSPCI_NVIDIA = "01:00.0 VGA compatible controller [0300]: NVIDIA Corporation [10de:2d05]"
LSPCI_IRIS_XE = (
    "00:02.0 VGA compatible controller [0300]: Intel Corporation TigerLake-LP GT2 [Iris Xe Graphics] [8086:9a49] (rev 01)"
)
MEM_8GB_LAPTOP = 7_759_000  # kB, as /proc/meminfo reports 7.4 GiB usable of 8 GB
MEM_16GB = 15_900_000


def _nvidia_smi_script(name: str, mem_mib: int, cuda: str) -> str:
    return f"""#!/usr/bin/env bash
case "$*" in
  -L) echo "GPU 0: {name} (UUID: GPU-0000)";;
  *query-gpu=name*) echo "{name}";;
  *query-gpu=memory.total*) echo "{mem_mib}";;
  *) echo "| NVIDIA-SMI 580.00   Driver Version: 580.00   CUDA Version: {cuda}     |";;
esac
"""


@unittest.skipUnless(shutil.which("bash"), "bash not available")
class TestSetupDetection(unittest.TestCase):
    def _run(
        self,
        os_release: str,
        amd_nodes=(),
        lspci: str = "",
        nvidia_smi: str | None = None,
        extra_args=(),
        mem_kb: int = MEM_16GB,
    ):
        """amd_nodes: iterable of (gfx_target_version, render_minor, vram_mib). Returns (rc, output)."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "os-release").write_text(os_release)
            (t / "meminfo").write_text(f"MemTotal:       {mem_kb} kB\nMemFree:        1000000 kB\n")

            kfd = t / "kfd"
            drm = t / "drm"
            cpu_node = kfd / "0"
            cpu_node.mkdir(parents=True)
            (cpu_node / "properties").write_text("cpu_cores_count 16\ngfx_target_version 0\n")
            for i, (ver, minor, vram_mib) in enumerate(amd_nodes, start=1):
                node = kfd / str(i)
                node.mkdir()
                (node / "properties").write_text(f"gfx_target_version {ver}\ndrm_render_minor {minor}\n")
                dev = drm / f"renderD{minor}" / "device"
                dev.mkdir(parents=True)
                (dev / "mem_info_vram_total").write_text(str(vram_mib * 1024 * 1024))

            bin_dir = t / "bin"
            bin_dir.mkdir()
            stubs = {"lspci": f"#!/usr/bin/env bash\necho '{lspci}'\n"}
            if nvidia_smi is not None:
                stubs["nvidia-smi"] = nvidia_smi
            for name, body in stubs.items():
                f = bin_dir / name
                f.write_text(body)
                f.chmod(f.stat().st_mode | stat.S_IEXEC)

            # Hide any real nvidia-smi so the stub (or its absence) decides.
            path = [str(bin_dir)] + [
                d for d in os.environ.get("PATH", "").split(os.pathsep) if not (Path(d) / "nvidia-smi").exists()
            ]
            env = dict(
                os.environ,
                PATH=os.pathsep.join(path),
                CLEARVIEW_OS_RELEASE=str(t / "os-release"),
                CLEARVIEW_KFD_NODES=str(kfd),
                CLEARVIEW_DRM_CLASS=str(drm),
                CLEARVIEW_MEMINFO=str(t / "meminfo"),
            )
            proc = subprocess.run(
                ["bash", str(SETUP), "--dry-run", "--no-system", *extra_args],
                env=env, capture_output=True, text=True, timeout=120, check=False,
            )
        return proc.returncode, ANSI.sub("", proc.stdout + proc.stderr)

    def test_radeon_780m_laptop_debian_uses_cpu(self) -> None:
        # ROCm hangs the 780M on real models, so auto-detection falls back to CPU PyTorch.
        rc, out = self._run(DEBIAN, amd_nodes=[(110003, 128, 512)], lspci=LSPCI_AMD)
        self.assertEqual(rc, 0, out)
        self.assertIn("CPU only (AMD gfx1103 present but not used)", out)
        self.assertIn("PyTorch build: cpu", out)
        self.assertIn("Force ROCm with --gpu amd", out)
        self.assertIn("configs/ryzen_780m_laptop.yaml", out)
        self.assertNotIn("HSA_OVERRIDE_GFX_VERSION", out)
        self.assertNotIn("PyTorch build: rocm", out)
        self.assertIn("setup_onnxruntime.sh --cpu", out)

    def test_radeon_780m_forced_rocm(self) -> None:
        rc, out = self._run(DEBIAN, amd_nodes=[(110003, 128, 512)], lspci=LSPCI_AMD, extra_args=["--gpu", "amd"])
        self.assertEqual(rc, 0, out)
        self.assertIn("AMD gfx1103", out)
        self.assertIn("PyTorch build: rocm7.2", out)
        self.assertIn("configs/ryzen_780m_laptop.yaml", out)
        self.assertIn("export HSA_OVERRIDE_GFX_VERSION=11.0.0", out)
        self.assertIn("export MIOPEN_FIND_MODE=FAST", out)  # MIOpen benchmarking aborts on iGPUs
        self.assertNotIn("ROCR_VISIBLE_DEVICES", out)
        self.assertIn("setup_onnxruntime.sh --rocm", out)

    def test_main_pc_radeon_16gb_with_ryzen_igpu_debian(self) -> None:
        # Ryzen 7000 desktop iGPU (gfx1036, small carve-out) listed before a 16 GB RX 7800 XT (gfx1101).
        rc, out = self._run(DEBIAN, amd_nodes=[(100306, 128, 512), (110001, 129, 16368)], lspci=LSPCI_AMD)
        self.assertEqual(rc, 0, out)
        self.assertIn("AMD gfx1101 (16368 MiB VRAM", out)
        self.assertIn("configs/default.yaml", out)
        self.assertIn("export ROCR_VISIBLE_DEVICES=1", out)   # hide the iGPU
        self.assertNotIn("HSA_OVERRIDE_GFX_VERSION", out)     # RX 7800 XT is natively supported
        self.assertIn("export MIOPEN_FIND_MODE=FAST", out)     # tuning costs 40-70 s per tile shape

    def test_rtx_5060_fedora(self) -> None:
        rc, out = self._run(
            FEDORA, lspci=LSPCI_NVIDIA, nvidia_smi=_nvidia_smi_script("NVIDIA GeForce RTX 5060", 8151, "13.0")
        )
        self.assertEqual(rc, 0, out)
        self.assertIn("(fedora)", out)
        self.assertIn("NVIDIA GeForce RTX 5060 (8151 MiB, driver CUDA 13.0)", out)
        self.assertIn("PyTorch build: cu130", out)
        self.assertIn("configs/fedora_rtx5060.yaml", out)
        self.assertIn("codec hevc_nvenc", out)
        self.assertIn("--fp16", out)
        self.assertIn("setup_onnxruntime.sh --cuda", out)
        self.assertNotIn("HSA_OVERRIDE", out)

    def test_newer_nvidia_driver_picks_newest_cuda_build(self) -> None:
        rc, out = self._run(
            FEDORA, lspci=LSPCI_NVIDIA, nvidia_smi=_nvidia_smi_script("NVIDIA GeForce RTX 5060", 8151, "13.4")
        )
        self.assertEqual(rc, 0, out)
        self.assertIn("PyTorch build: cu132", out)

    def test_nvidia_without_driver_on_fedora_stops_with_instructions(self) -> None:
        rc, out = self._run(FEDORA, lspci=LSPCI_NVIDIA)
        self.assertNotEqual(rc, 0)
        self.assertIn("akmod-nvidia", out)

    def test_nobara_thinkpad_iris_xe_8gb(self) -> None:
        # ThinkPad L13 Yoga Gen 2: i5-1135G7, Iris Xe, 8 GB RAM, Nobara 44.
        rc, out = self._run(NOBARA, lspci=LSPCI_IRIS_XE, mem_kb=MEM_8GB_LAPTOP)
        self.assertEqual(rc, 0, out)
        self.assertIn("Nobara Linux 44 (KDE Plasma Desktop Edition) (fedora)", out)
        self.assertIn("CPU only (Intel TigerLake-LP GT2 [Iris Xe Graphics] used for video decode/encode)", out)
        self.assertIn("Memory:        7577 MiB", out)
        self.assertIn("PyTorch build: cpu", out)
        self.assertIn("configs/intel_iris_xe_laptop.yaml", out)
        self.assertIn("upscaler -> Real-ESRGAN anime video (compact", out)
        self.assertIn("setup_onnxruntime.sh --cpu", out)
        self.assertNotIn("HSA_OVERRIDE", out)
        self.assertNotIn("MIOPEN_FIND_MODE", out)
        self.assertNotIn("--fp16", out)

    def test_cpu_only_low_ram_gets_the_small_preset(self) -> None:
        rc, out = self._run(DEBIAN, mem_kb=MEM_8GB_LAPTOP)
        self.assertEqual(rc, 0, out)
        self.assertIn("GPU:           none (CPU only)", out)
        self.assertIn("configs/intel_iris_xe_laptop.yaml", out)

    def test_intel_plus_nvidia_laptop_uses_nvidia(self) -> None:
        # Optimus laptops list the Intel iGPU too; the NVIDIA card must still win.
        rc, out = self._run(
            FEDORA,
            lspci=f"{LSPCI_IRIS_XE}\n{LSPCI_NVIDIA}",
            nvidia_smi=_nvidia_smi_script("NVIDIA GeForce RTX 5060", 8151, "13.0"),
        )
        self.assertEqual(rc, 0, out)
        self.assertIn("PyTorch build: cu130", out)
        self.assertIn("configs/fedora_rtx5060.yaml", out)
        self.assertNotIn("intel_iris_xe_laptop", out)

    def test_nvidia_driver_too_old_stops(self) -> None:
        rc, out = self._run(
            FEDORA, lspci=LSPCI_NVIDIA, nvidia_smi=_nvidia_smi_script("NVIDIA GeForce RTX 5060", 8151, "12.4")
        )
        self.assertNotEqual(rc, 0)
        self.assertIn("needs 12.8+", out)


if __name__ == "__main__":
    unittest.main()
