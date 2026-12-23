"""Optional read-only Intel GPU frequency trace for the Windows layout benchmark."""

import ctypes as ct
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

# Level Zero Sysman zes_api.h. Load only the system copy of the driver API.
api = ct.WinDLL("ze_loader.dll", winmode=0x800)
u32, ptr = ct.c_uint32, ct.c_void_p


class Properties(ct.Structure):
    _fields_ = [
        ("stype", u32),
        ("next", ptr),
        ("domain", u32),
        ("subdevice", ct.c_uint8),
        ("id", u32),
        ("control", ct.c_uint8),
        ("throttle", ct.c_uint8),
        ("minimum", ct.c_double),
        ("maximum", ct.c_double),
    ]


class State(ct.Structure):
    _fields_ = [
        ("stype", u32),
        ("next", ptr),
        ("voltage", ct.c_double),
        ("request", ct.c_double),
        ("tdp", ct.c_double),
        ("efficient", ct.c_double),
        ("actual", ct.c_double),
        ("flags", u32),
    ]


def check(result):
    if result:
        raise RuntimeError(f"Level Zero Sysman status {result:#x}")


def handles(fn, *args):
    count = u32()
    check(fn(*args, ct.byref(count), None))
    array = (ptr * count.value)()
    check(fn(*args, ct.byref(count), array))
    return [ptr(x) for x in array[: count.value]]


def gpu_clock():
    check(api.zesInit(0))
    clocks = []
    for driver in handles(api.zesDriverGet):
        for device in handles(api.zesDeviceGet, driver):
            for clock in handles(api.zesDeviceEnumFrequencyDomains, device):
                props = Properties(0x9)
                check(api.zesFrequencyGetProperties(clock, ct.byref(props)))
                if props.domain == 0:
                    clocks.append(clock)
    if len(clocks) != 1:
        raise RuntimeError("Expected a single Intel GPU core frequency domain")
    return clocks[0]


mode = sys.argv[1] if len(sys.argv) > 1 else "tuned"
if mode not in ("tuned", "stock"):
    raise SystemExit("Expected tuned or stock")
clock = gpu_clock()
samples = []
with subprocess.Popen(
    ["node", "tests/layout-profile/run.mjs", mode],
    env=dict(os.environ, LAYOUT_CLOCKS="1"),
) as process:
    while process.poll() is None:
        state = State(0x1B)
        check(api.zesFrequencyGetState(clock, ct.byref(state)))
        samples.append(
            (time.time_ns() // 1000000, state.actual, state.request, state.flags)
        )
        time.sleep(0.1)
    if process.returncode:
        raise SystemExit(process.returncode)
Path(f"target/p2-{mode}-freq.json").write_text(json.dumps(samples))
print("round page run_ms mean_MHz PL1_percent current_limit_percent")
for r in range(2):
    trace = Path(f"target/p2-{mode}{r}.clock").read_text()
    for page, line in enumerate(trace.splitlines(), 1):
        end, ms = map(int, line.split()[1:])
        rows = [row for row in samples if end - ms <= row[0] <= end and row[1] >= 0]
        if rows:
            print(
                r,
                page,
                ms,
                round(mean(v[1] for v in rows)),
                *(
                    round(100 * mean(bool(v[3] & flag) for v in rows))
                    for flag in (1, 4)
                ),
            )
