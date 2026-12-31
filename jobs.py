# SPDX-License-Identifier: GPL-3.0-or-later
"""The background thread that keeps Blender responsive while a part grows.

The job runs in a background thread. Only Blender's main thread may touch Blender's data
or the graphics card, so functions marked @on_main are handed over to it in short pieces.
"""
import functools, queue, threading, time, traceback
import bpy


# The job runs in a background thread. Only Blender's main thread may touch Blender's data
# or the graphics card, so functions marked @on_main are handed over to it in short pieces.
class Abandoned(Exception):
    """The job must end at once: its window or file was closed."""


class StopNow(Exception):
    """Esc was pressed: leave the current step unfinished."""


def on_main(f):
    @functools.wraps(f)
    def call(*args, **kwargs):
        job = threading.current_thread()
        if not isinstance(job, Job):
            return f(*args, **kwargs)
        done, box = threading.Event(), {}
        job.tasks.put((functools.partial(f, *args, **kwargs), box, done))
        while not done.wait(0.5):
            if job.dead:
                raise Abandoned
        if "error" in box:
            raise box["error"]
        return box["value"]
    return call


def check_stop():
    job = threading.current_thread()
    if isinstance(job, Job):
        if job.dead:
            raise Abandoned
        if job.stop and not job.finishing:
            raise StopNow


class Running:
    """What is running now, if anything."""
    busy, job = False, None


class Job(threading.Thread):
    def __init__(self, scene, work):
        super().__init__(daemon=True)
        self.work, self.tasks = work, queue.SimpleQueue()
        self.stop = self.dead = self.finishing = False
        self.error, self.latest, self.scene = "", None, scene
        self.progress = 0.0                               # 0 to 1, for the bar in the panel

    def run(self):
        try:
            for _ in self.work:
                pass
        except Abandoned:
            pass
        except StopNow:                                   # before there was anything to show
            self.error = "Stopped before the first step finished"
        except ValueError as e:
            self.error = str(e)
        except Exception as e:
            traceback.print_exc()
            self.error = f"Something went wrong: {e}"

    def serve(self, seconds):
        """Main thread: do what the job asks for, but only for a moment."""
        with self.at_home():
            self.serve_tasks(time.time() + seconds)

    def at_home(self):
        """You may look at another scene meanwhile: the job keeps working on its own."""
        return bpy.context.temp_override(scene=self.scene, view_layer=self.scene.view_layers[0])

    def serve_tasks(self, end):
        while (rest := end - time.time()) > 0 and self.is_alive():
            try:
                task, box, done = self.tasks.get(timeout=min(rest, 0.015))
            except queue.Empty:
                return
            try:
                box["value"] = task()
            except Exception as e:
                box["error"] = e
            done.set()


def progress(part):
    """How far the job is, from 0 to 1."""
    job = threading.current_thread()
    if isinstance(job, Job):
        job.progress = min(1.0, max(job.progress, part))


@on_main
def say(text):
    bpy.context.scene.topo.status = text
