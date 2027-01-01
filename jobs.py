# SPDX-License-Identifier: GPL-3.0-or-later
"""The background thread that keeps Blender responsive while a part grows.

The job's thread only does sums with numpy. It never touches Blender's data or the graphics
card: functions marked @on_main are handed over to the main thread, which runs them in short
pieces from a modal operator's timer (Job.serve). tests/test_threads.py checks this.
"""
import functools, queue, sys, threading, time, traceback
from concurrent.futures import Future, ThreadPoolExecutor
import bpy


# Seconds between pictures of the growing part. A Mac draws with the same chip that solves, so each one holds up the run.
PAUSE = 0.15 if sys.platform == "darwin" else 0


class Abandoned(Exception):
    """The job must end at once: its window or file was closed."""


class StopNow(Exception):
    """Esc was pressed: leave the current step unfinished."""


def this_job():
    """The job that the current thread works for, or None."""
    me = threading.current_thread()
    return me if isinstance(me, Job) else getattr(me, "job", None)


def helping(job):
    """A way to call functions on another thread as part of this job, so that they may use @on_main."""
    def call(f, *args):
        threading.current_thread().job = job
        try:
            return f(*args)
        finally:
            threading.current_thread().job = None
    return call


def on_main(f):
    @functools.wraps(f)
    def call(*args, **kwargs):
        job = this_job()
        if not job:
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
    job = this_job()
    if job:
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
        self.artist = ThreadPoolExecutor(1)               # see draw()
        self.drawing = None

    def run(self):
        try:
            for _ in self.work:
                pass
            wait_for_drawing()
        except Abandoned:
            pass
        except StopNow:                                   # before there was anything to show
            self.error = "Stopped before the first step finished"
        except ValueError as e:
            self.error = str(e)
        except Exception as e:
            traceback.print_exc()
            self.error = f"Something went wrong: {e}"
        finally:
            self.artist.shutdown()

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


def draw(f, *args):
    """Do this on a second thread, while the job carries on with its next step. One at a time: it waits for the last."""
    job = this_job()
    if job:
        wait_for_drawing()
        job.drawing = job.artist.submit(helping(job), f, *args)
        return job.drawing
    done = Future()                                       # from a script: right now
    done.set_result(f(*args))
    return done


def wait_for_drawing():
    job = this_job()
    if job and job.drawing:
        last, job.drawing = job.drawing, None
        last.result()


def progress(part):
    """How far the job is, from 0 to 1."""
    job = this_job()
    if job:
        job.progress = min(1.0, max(job.progress, part))


@on_main
def say(text):
    bpy.context.scene.topo.status = text
