"""Hardware discovery, live telemetry and the roofline model.

The roofline is the point of this file. Single-stream LLM decoding is not
compute bound: every generated token requires reading the entire weight matrix
plus the whole KV cache out of VRAM. So the ceiling is

    tokens/s_max = memory_bandwidth / bytes_read_per_token

Measuring achieved tokens/s against that ceiling tells you how much of the GPU
you are actually using, which is a far more useful number than tokens/s alone.
"""
from __future__ import annotations

import platform
from dataclasses import asdict, dataclass

import torch

try:  # optional, gives utilisation / power / temperature
    import pynvml  # type: ignore
    pynvml.nvmlInit()
    _NVML = True
except Exception:  # pragma: no cover - absent on CPU-only boxes
    _NVML = False

try:
    import psutil  # type: ignore
except Exception:  # pragma: no cover
    psutil = None

GB = 1024 ** 3

# Peak theoretical memory bandwidth in bytes/second. Values are from the
# vendor spec sheets: bus_width_bits / 8 * effective_clock.
BANDWIDTH_TABLE: dict[str, float] = {
    "rtx 3050 laptop": 192e9,     # 128-bit GDDR6 @ 12 Gbps
    "rtx 3050 ti laptop": 192e9,
    "rtx 3050": 224e9,            # desktop 8 GB, 128-bit @ 14 Gbps
    "rtx 3060 laptop": 336e9,
    "rtx 3060": 360e9,
    "rtx 4060 laptop": 272e9,
    "rtx 4070": 504e9,
    "rtx 4090": 1008e9,
    "rtx 2060": 336e9,
    "gtx 1650": 192e9,
    "a100": 1555e9,
    "t4": 320e9,
}


@dataclass
class HardwareSpec:
    device: str
    name: str
    total_vram: int
    bandwidth: float
    bandwidth_estimated: bool
    capability: str
    cpu: str
    ram: int

    def as_dict(self) -> dict:
        d = asdict(self)
        d["total_vram_gb"] = round(self.total_vram / GB, 2)
        d["bandwidth_gbs"] = round(self.bandwidth / 1e9, 1)
        d["ram_gb"] = round(self.ram / GB, 1)
        return d


def _lookup_bandwidth(name: str) -> tuple[float, bool]:
    key = name.lower().replace("nvidia", "").replace("geforce", "").strip()
    for cand, bw in sorted(BANDWIDTH_TABLE.items(), key=lambda kv: -len(kv[0])):
        if cand in key:
            return bw, False
    return 200e9, True


_SPEC: HardwareSpec | None = None


def hardware() -> HardwareSpec:
    global _SPEC
    if _SPEC is not None:
        return _SPEC
    cpu = platform.processor() or platform.machine()
    ram = int(psutil.virtual_memory().total) if psutil else 0
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        bw, est = _lookup_bandwidth(props.name)
        _SPEC = HardwareSpec(
            device="cuda", name=props.name, total_vram=props.total_memory,
            bandwidth=bw, bandwidth_estimated=est,
            capability=f"sm_{props.major}{props.minor}", cpu=cpu, ram=ram)
    else:
        _SPEC = HardwareSpec(device="cpu", name="CPU only", total_vram=0,
                             bandwidth=50e9, bandwidth_estimated=True,
                             capability="n/a", cpu=cpu, ram=ram)
    return _SPEC


def gpu_snapshot() -> dict:
    """Cheap enough to poll at 2 Hz."""
    spec = hardware()
    snap: dict = {"device": spec.device, "name": spec.name}
    if spec.device == "cuda":
        free, total = torch.cuda.mem_get_info()
        snap.update(
            vram_total_mb=total // 2**20,
            vram_used_mb=(total - free) // 2**20,
            vram_free_mb=free // 2**20,
            vram_pct=round((total - free) / total * 100, 1),
            torch_allocated_mb=torch.cuda.memory_allocated() // 2**20,
            torch_reserved_mb=torch.cuda.memory_reserved() // 2**20,
            peak_allocated_mb=torch.cuda.max_memory_allocated() // 2**20,
        )
        if _NVML:
            try:
                h = pynvml.nvmlDeviceGetHandleByIndex(0)
                snap["gpu_util_pct"] = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
                snap["temp_c"] = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
                snap["power_w"] = round(pynvml.nvmlDeviceGetPowerUsage(h) / 1000, 1)
                snap["power_limit_w"] = round(
                    pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000, 1)
            except Exception:
                pass
    if psutil:
        snap["cpu_pct"] = psutil.cpu_percent(interval=None)
        vm = psutil.virtual_memory()
        snap["ram_used_mb"] = (vm.total - vm.available) // 2**20
        snap["ram_total_mb"] = vm.total // 2**20
    return snap


def roofline(weight_bytes: int, kv_bytes_per_token: int, seq_len: int,
             achieved_tps: float) -> dict:
    """Bytes that must cross the memory bus to produce one more token."""
    spec = hardware()
    avg_kv = kv_bytes_per_token * max(seq_len, 1)
    per_token = weight_bytes + avg_kv
    ceiling = spec.bandwidth / max(per_token, 1)
    return {
        "bytes_per_token": int(per_token),
        "weight_bytes": int(weight_bytes),
        "kv_bytes": int(avg_kv),
        "bandwidth_gbs": round(spec.bandwidth / 1e9, 1),
        "bandwidth_estimated": spec.bandwidth_estimated,
        "ceiling_tps": round(ceiling, 2),
        "achieved_tps": round(achieved_tps, 2),
        "saturation_pct": round(min(achieved_tps / ceiling * 100, 100), 1) if ceiling else 0.0,
    }
