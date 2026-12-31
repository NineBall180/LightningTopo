# SPDX-License-Identifier: GPL-3.0-or-later
"""How many voxels this computer has room for"""
import subprocess, threading, time

from .lookup import role_objects


SAFE = 4_000_000                                         # voxels that always fit


def free_memory():
    """Free bytes: (normal memory, memory Windows can still promise, graphics card), None if unknown."""
    ram = promise = card = None
    try:
        import ctypes
        class Status(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in "total ram total_page page total_virtual virtual extra".split()]
        now = Status(size=ctypes.sizeof(Status))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(now)):
            ram, promise = now.ram, now.page
    except Exception:
        pass
    try:                                                  # comes with the NVIDIA driver; without it, a safe limit is used
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], timeout=5,
                             capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        card = int(out.stdout.split()[0]) * 2 ** 20
    except Exception:
        pass
    return ram, promise, card


def memory_now(fresh=False):
    """free_memory, looked up in the background at most every 10 seconds, so the panel never waits."""
    m = memory_now
    if fresh:
        m.last, m.at = free_memory(), time.time()
    elif time.time() - m.at > 10:
        m.at = time.time()
        threading.Thread(target=lambda: setattr(m, "last", free_memory()), daemon=True).start()
    return m.last

memory_now.last, memory_now.at = (None, None, None), 0


def voxel_limit(s, fresh=False, voxels=0):
    """As many voxels as fit in the memory that is free, keeping some for everything else.
    Measured: 300 bytes of normal memory and 270 on the card for each voxel."""
    if s.goal == 'AIR':                                   # the tunnel around it is several times bigger
        return 500_000
    if not s.use_gpu:
        return 1_000_000
    if voxels and voxels <= SAFE:                         # no need to look: that takes 0.1 s
        return SAFE
    ram, promise, card = memory_now(fresh)
    if None in (ram, promise, card):
        return SAFE
    cases = len(role_objects('LOAD')) if s.separate and s.goal == 'STIFF' else 1
    more = 60 * max(0, cases - 1)
    room = min((ram - 1.2e9) / (380 + more), (promise - 2e9) / (750 + 2 * more), (card - 0.6e9) / (270 + more))
    return int(min(max(room, SAFE), 30_000_000))


def check_size(s, voxels):
    limit = getattr(s, "limit", 0) or voxel_limit(s)
    if voxels > limit:
        raise ValueError(f"{voxels:,} voxels is too many for the free memory (limit {limit:,}). Use a larger voxel "
                         "size, press Max voxels, or close other programs")
