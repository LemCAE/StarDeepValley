"""Controlled real-game benchmark comparing draw vs zero-render SuppressDraw modes."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stardeep.client import StarDeepBridgeClient
from stardeep.protocol import ActionLevel, AdminCommand, AgentAction, ObservationScope, RunMode


def gpu() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
        ).strip()
        a, b = [x.strip() for x in out.split(",")]
        return f"VRAM={a}MiB GPU={b}%"
    except Exception:
        return ""


def minimize_game() -> None:
    enum_windows = ctypes.windll.user32.EnumWindows
    get_text = ctypes.windll.user32.GetWindowTextW
    get_len = ctypes.windll.user32.GetWindowTextLengthW
    show_window = ctypes.windll.user32.ShowWindow
    proc_t = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def cb(hwnd: int, _lp: int) -> bool:
        n = get_len(hwnd)
        if n > 0:
            buf = ctypes.create_unicode_buffer(n + 1)
            get_text(hwnd, buf, n + 1)
            if "Stardew Valley" in buf.value or "SMAPI" in buf.value:
                show_window(hwnd, 6)
        return True

    enum_windows(proc_t(cb), 0)
    time.sleep(0.5)


def measure(c: StarDeepBridgeClient, label: str, mode: RunMode, mult: int, skip: int, dur: float = 2.0) -> None:
    c.set_mode(mode, mult, skip)
    time.sleep(0.25)
    m0 = c.metrics()
    t0 = time.perf_counter()
    time.sleep(dur)
    m1 = c.metrics()
    dt = time.perf_counter() - t0
    ticks = m1["logic_ticks_total"] - m0["logic_ticks_total"]
    drawn = m1["drawn_frames_total"] - m0["drawn_frames_total"]
    skipped = m1["skipped_frames_total"] - m0["skipped_frames_total"]
    active = m1["is_window_active"]
    tps = ticks / dt
    print(
        f"{label:24s} | {tps:9.1f} TPS ({tps/60:6.1f}x) | drawn={drawn:4d} skipped={skipped:5d} | active={str(active):5s} | {gpu()}",
        flush=True,
    )


def main() -> None:
    with StarDeepBridgeClient(host="127.0.0.1", port=17890, timeout=15.0) as c:
        c.send_admin(AdminCommand(command_type="new_game", params={"farmer_name": "ZeroR", "farm_name": "ZeroLab"}))
        for _ in range(40):
            if c.get_state(ObservationScope.MINIMAL).metadata.get("world_ready"):
                break
            time.sleep(0.5)
        for _ in range(4):
            if c.get_state(ObservationScope.MINIMAL).menu.active_menu:
                c.submit_action(AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="close_menu"))
            time.sleep(0.2)

        print("=== Foreground (normal window) ===", flush=True)
        for args in (
            ("realtime_1x_draw", RunMode.REALTIME, 1, 0),
            ("turbo_16x_skip10", RunMode.TURBO, 16, 10),
            ("turbo_16x_zero_render", RunMode.TURBO, 16, -1),
            ("turbo_64x_zero_render", RunMode.TURBO, 64, -1),
            ("turbo_128x_zero_render", RunMode.TURBO, 128, -1),
            ("turbo_256x_zero_render", RunMode.TURBO, 256, -1),
            ("turbo_512x_zero_render", RunMode.TURBO, 512, -1),
        ):
            measure(c, *args)

        print("\n=== Minimized / Unfocused (background) ===", flush=True)
        minimize_game()
        for args in (
            ("min_turbo_64x_zero", RunMode.TURBO, 64, -1),
            ("min_turbo_256x_zero", RunMode.TURBO, 256, -1),
            ("min_turbo_512x_zero", RunMode.TURBO, 512, -1),
        ):
            measure(c, *args)


if __name__ == "__main__":
    main()
