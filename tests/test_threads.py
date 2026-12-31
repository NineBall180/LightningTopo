# SPDX-License-Identifier: GPL-3.0-or-later
"""The background thread must never touch Blender's data or the graphics card itself."""
import sys, threading, time
import bpy, gpu
from helpers import addon, example, part_of


class Guard:
    """Stands in for bpy or gpu, and refuses any thread but the main one."""
    def __init__(self, module, wrong):
        self.__dict__.update(module=module, wrong=wrong)

    def __getattr__(self, name):
        if threading.current_thread() is not threading.main_thread() and name != "app":
            self.wrong.append(f"{self.module.__name__}.{name} in {threading.current_thread().name}")
        return getattr(self.module, name)


def test_only_the_main_thread_uses_blender():
    jobs, run = part_of("jobs"), part_of("run")
    for kind in ('BRIDGE', 'HOOK', 'CHIP', 'BALL'):
        wrong, changed = [], []
        s = example(kind)
        s.iterations = 12 if kind != 'BALL' else 3
        for name, module in list(sys.modules.items()):
            for used in (bpy, gpu):
                if name.startswith(addon.__name__ + ".") and vars(module).get(used.__name__) is used:
                    setattr(module, used.__name__, Guard(used, wrong))
                    changed.append((module, used))
        try:
            job = jobs.Running.job = jobs.Job(bpy.context.scene, run.run(bpy.context.scene))
            jobs.Running.busy = True
            job.start()
            end = time.time() + 40
            while job.is_alive() and time.time() < end:
                job.serve(0.02)
            assert not job.is_alive() and not job.error, job.error or "too slow"
        finally:
            jobs.Running.busy, jobs.Running.job = False, None
            for module, used in changed:
                setattr(module, used.__name__, used)
        assert not wrong, f"{kind}: {sorted(set(wrong))}"
        assert s.status.startswith("Done"), s.status
