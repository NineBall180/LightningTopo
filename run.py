# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs an optimization from start to finished part"""
import time, types
from concurrent.futures import ThreadPoolExecutor
import bpy
import numpy as np

from .forecast import forecast_grid, learn_air, learn_pace, plan_levels
from .jobs import draw, helping, on_main, PAUSE, progress, say, StopNow, this_job, wait_for_drawing
from .result.history import keep_old_shape
from .result.saved import carry_over, finished_volume, recall, remember, result_object
from .result.surface import fresh_stress, show_result
from .scene.areas import read_areas
from .scene.build import build_problem
from .scene.lookup import cm3, grams, in_scene, role_objects
from .scene.memory import check_size, voxel_limit
from .scene.sizes import sizes
from .simulation.air import Trial, Wind
from .simulation.optimizer import optimize
from .simulation.problem import HELPER
from .words import RESULT


BUILDER = ThreadPoolExecutor(1)                          # prepares the small voxels meanwhile


def run(scene, more=0):
    """Generator that runs the whole job, yielding after each step.
    more = 0 starts from scratch; more = N continues the current part N steps;
    more = -1 only finishes it."""
    s = types.SimpleNamespace(**{k: getattr(scene.topo, k) for k in
        ("voxel", "amount", "min_radius", "iterations", "separate", "use_gpu", "density", "coarse", "goal", "heat", "heat_way",
         "conduct", "balance", "balance_loads", "balance_strength", "printable", "overhang")}, wind=tuple(scene.topo.wind))
    s.voxel, s.amount, s.min_radius = on_main(sizes)(scene.topo)
    voxels = 0 if more < 0 else forecast_grid(s)          # finishing uses the size saved on the part
    s.limit = on_main(voxel_limit)(s, True, voxels)       # once: the run itself uses memory
    return timed(work_air(s, more) if s.goal == 'AIR' else finish_saved(s) if more < 0 else work(s, more), more)


def timed(steps, more):
    """Run the job, and note on the part how long it took to make, improvements included."""
    began = time.time()
    before = on_main(lambda: (in_scene(RESULT) or {}).get("topo_seconds", 0))() if more else 0
    yield from steps
    total = before + time.time() - began
    on_main(lambda: result_object().__setitem__("topo_seconds", total))()


def shape_air(s, prob, start, tries, read):
    """Generator: (settings, densities or None if no better, drag, drag of the bare object).
    Tries nose length, tail curve and amount of material, and keeps whatever lowers the drag."""
    fine, h = Trial(s, prob, s.voxel), s.voxel
    test = fine
    if fine.fairing.radius >= Trial.WIDE:                 # tries are 16x quicker in big voxels
        big = types.SimpleNamespace(**{**vars(s), "voxel": 2 * h})
        test = Trial(big, build_problem(big, read)[0], 2 * h)
    say("Blowing air over the bare object...")
    bare = test.drag(test.fairing.solid.astype(np.float32), 1.5, 1.0)
    low, high = np.array([0.0, 1.0, 0.05]), np.array([3.0, 4.0, 1.0])
    v, step = np.array(start or (1.0, 1.8, 0.7)), np.array([0.6, 0.5, 0.3]) * (0.5 if start else 1)
    best, count, failed = test.drag(test.shape(v), 0.8, 0.8), 1, 0
    yield v, fine.shape(v), best, bare
    turn, sign = 0, 1
    while count < tries and step[0] > 0.1:
        new = np.clip(v + np.eye(3)[turn] * step * sign, low, high)
        better = False
        if np.abs(new - v).max() > 1e-6:
            drag = test.drag(test.shape(new), 0.8, 0.8)
            count, better = count + 1, drag < 0.995 * best
            if better:
                v, best = new, drag
            yield v, fine.shape(v) if better else None, best, bare
        if better:
            failed = 0
            continue                                      # keep going that way
        failed += 1
        sign = -sign
        if failed % 2 == 0:
            turn = (turn + 1) % 3
        if failed == 6:
            step, failed = step / 2, 0
    x = fine.shape(v)
    if test is not fine:                                  # the numbers you see: at full detail
        say("Measuring the drag at full detail...")
        bare = fine.drag(fine.fairing.solid.astype(np.float32), 1.0, 0.7)
        best = fine.drag(x, 0.8, 0.7)
    yield v, None, best, bare


def work_air(s, more):
    job = this_job()
    if not s.use_gpu:
        raise ValueError("Airflow needs the graphics card: turn on Use graphics card")
    if np.linalg.norm(s.wind) < 1e-6:
        raise ValueError("Set a wind direction")
    check_size(s, forecast_grid(s))
    say("Setting up")
    saved, read = recall() if more else None, read_areas(s)
    prob, origin, h, holes = build_problem(s, read)
    x, done = (carry_over(saved[0], saved[1], prob, origin, h), saved[2]) if more else (None, 0)
    drag, bare, stopped, first = None, None, False, True
    Wind.moved = Wind.spent = 0
    if more >= 0:
        start = on_main(lambda: list(result_object().get("topo_air", ())))() if more else None
        if not more:
            keep_old_shape()
        steps = shape_air(s, prob, start, more or s.iterations, read)
        while True:
            try:
                settings, new, drag, bare = next(steps)
            except StopIteration:
                break
            except StopNow:
                if drag is None:
                    raise
                stopped = True
                break
            done += 1
            if new is not None:
                x, prob.skin = new, prob.exact
                if job:
                    job.latest = prob, x, origin, h, holes
                if first or on_main(lambda: bpy.context.scene.topo.live)():
                    draw(show_result, prob, x, origin, h, holes, False)
                first = False
            progress(0.95 * done / (done + max(1, 12 - 0.5 * done)))   # it stops when nothing helps: usually 20 to 30
            say(f"Try {done}. Best so far: drag {drag / bare - 1:+.0%} against the bare object")
            yield
        wait_for_drawing()
        learn_air()
        done -= not stopped                               # the last one was only a measurement
        remember(prob, x, origin, h, done)
        on_main(lambda: result_object().__setitem__("topo_air", settings.tolist()))()
    word = f"{'Stopped' if stopped else 'Done'}, {done} tries"
    result = "" if drag is None else (f". Drag {drag / bare - 1:+.0%} against the bare object"
                                      f" (drag area {bare / 100:.3g} to {drag / 100:.3g} cm2)")
    if more < 0 or on_main(lambda: bpy.context.scene.topo.auto_finish)():
        if job:
            job.finishing = True
        show_result(prob, x, origin, h, holes, True)
        size = finished_volume()
        word += f". Finished part: {cm3(size)}, {grams(size * s.density)} with the object"
        short = f", drag {drag / bare - 1:+.0%}" if drag is not None else ""
        on_main(lambda: result_object().__setitem__("topo_note", grams(size * s.density) + short))()
    else:
        result += ". Not finished yet: run more tries or press Finish part"
    say(word + result)
    yield


def work(s, more):
    job = this_job()
    if more:
        grid, place, before = recall()
        plan = [(s.voxel, more, 0.0)]
    else:
        plan, before = plan_levels(s), 0
    end, it, stopped, x = before + sum(p[1] for p in plan), 0, False, None
    began, done, read, ahead, kept = time.time(), before, None, None, False
    saved, shown = began, 0
    if len(plan) > 1:                                     # prepare the small voxels meanwhile
        read = read_areas(types.SimpleNamespace(**{**vars(s), "voxel": plan[0][0]}))
        fine = types.SimpleNamespace(**{**vars(s), "voxel": plan[1][0]})
    for level, (h, count, extra) in enumerate(plan):
        final = level == len(plan) - 1
        size = "" if len(plan) == 1 else f", {h:.3g} mm voxels"
        say(f"Setting up{size}" if level == 0 else f"Step {done} of {end}. Refining the voxels")
        try:
            if ahead:
                new = ahead.result()
                if s.use_gpu and not new[0].gpu:
                    new[0].use_card()
            else:
                new = build_problem(types.SimpleNamespace(**{**vars(s), "voxel": h}), read)
        except ValueError:
            if final:
                raise
            end -= count                                  # too coarse for a small area: skip
            read = None
            continue
        except StopNow:
            if x is None:
                raise
            stopped = True
            break
        if not final:
            ahead = BUILDER.submit(helping(job), build_problem, fine, read, bool(job))   # only a job can use the card from there
        old = x is not None and (prob.shape, prob.active, x, [*origin, new_h])
        if old and prob.balance and new[0].balance:       # keep leaning the same way
            new[0].balance.kept, new[0].balance.lean = prob.balance.kept, prob.balance.lean
            new[0].balance.pull = prob.balance.pull
        prob, origin, new_h, holes = new
        lean = on_main(lambda: result_object().get("topo_lean"))() if more and prob.balance else None
        if lean:                                          # carry on leaning as before
            b, v = prob.balance, np.array(lean[:])
            b.kept, b.lean, b.pull = v[:2], v[2:4], v[4:]
        if final and s.use_gpu:                           # to measure the full block with, later
            prob.full_matrix = HELPER.submit(prob.prepared, np.ones(len(prob.solid)))
        if old:
            grid, place = np.zeros(old[0]), old[3]
            grid[old[1]] = old[2]
        start = carry_over(grid, place, prob, origin, h) if more or old else None
        steps = optimize(prob, s.amount * 1000 / h ** 3, max(1.01, s.min_radius / h), count, start, extra, 1.5 if old else 3.0)
        x = start
        while True:
            try:
                it, x, change = next(steps)
            except StopIteration:
                break
            except StopNow:
                if x is None:
                    raise
                stopped = True
                break
            done += 1
            if not more and not kept:                     # there is something new to put in its place
                keep_old_shape()
                kept = True
            if job:
                job.latest = prob, x, origin, h, holes
            if time.time() - shown >= PAUSE and on_main(lambda: bpy.context.scene.topo.live)():
                draw(show_result, prob, x, origin, h, holes, False, fresh_stress(prob, h))
                shown = time.time()
            if time.time() - saved > 2:
                draw(remember, prob, x, origin, h, done)
                saved = time.time()
            progress(0.95 * (done - before) / max(1, end - before))
            say(f"Step {done} of up to {end}{size}")
            yield
        if stopped:
            break
        end -= count - it                                 # settled early
    wait_for_drawing()
    h, it = new_h, done
    remember(prob, x, origin, h, done)
    if not stopped and not more and it >= 5:              # learn this computer's speed
        learn_pace(s, prob, (time.time() - began) / it)
    word = "Stopped" if stopped else "Done"
    if on_main(lambda: bpy.context.scene.topo.auto_finish)():
        finish(s, prob, x, origin, new_h, holes, f"{word}, {done} steps")
    else:
        show_result(prob, x, origin, new_h, holes, False, fresh_stress(prob, new_h))
        say(f"{word}, {done} steps. Not finished yet: run more steps or press Finish part")


def finish(s, prob, x, origin, h, holes, word):
    """Drop crumbs, cut the holes cleanly, and measure the part."""
    job = this_job()
    if job:
        job.finishing = True
    progress(0.97)
    say(f"{word}. Finishing the part...")
    note = ""
    if prob.printer:
        x, added, stuck = prob.printer.finish(x, prob.solid)
        note = (f". Prints without supports" + (f" ({added * h ** 3 / 1000:.1f} cm3 added to hold solid areas)" if added * h ** 3 >= 50 else "")
                if not stuck else ". STILL NEEDS SUPPORTS: some solid areas cannot be reached "
                f"at {prob.printer.degrees:.0f} degrees from the bed. "
                "Move them closer above the foot, or give more room below them")
    bend = prob.compliance(x, 0.03)
    drawing = draw(show_result, prob, x, origin, h, holes, True, fresh_stress(prob, h, True))
    full = prob.full_block(0.03)                    # meanwhile
    loose = drawing.result()
    size = finished_volume()
    text = f"{word}. Finished part: {cm3(size)}, {grams(size * s.density)} with solid areas"
    if prob.conduct:                                      # heat times temperature, over heat
        warm = bend / sum(f.sum() for f in prob.forces) / (prob.conduct * h)
        ends = (("The heat sources are" if len(on_main(role_objects)('LOAD')) else "The part is") + " on average {} degrees warmer than the cold side"
                if s.heat_way == 'DRAIN' else ("The cool spots are" if len(on_main(role_objects)('LOAD')) else "The part is")
                + " on average {} degrees cooler than the hot part")
        result = ends.format(f"{warm:.3g}") + f" (a solid block: {warm * full / bend:.3g})"
    else:
        result = f"{full / bend:.2%} as stiff as a solid block"
        if prob.balance:
            off = np.linalg.norm(prob.balance.outside((x >= 0.5).astype(np.float32))) * h
            result += (". Balanced: the center of mass is above the foot" if off < 0.01 else
                       f". NOT BALANCED: the center of mass is {off:.1f} mm outside the foot. Raise Balance strength "
                       "or Max steps, or give more room on the light side")
    short = f"{warm:.3g} degrees" if prob.conduct else f"{full / bend:.2%} stiff"
    on_main(lambda: result_object().__setitem__("topo_note", f"{grams(size * s.density)}, {short}"))()
    say(f"{text}. {result}{note}" + (
        f". NOT ATTACHED: {', '.join(loose)}. Raise Material, lower Strut radius, or remove what you do not need" if loose else ""))


def finish_saved(s):
    """Finish the shape kept on the part, as it is."""
    grid, place, steps = recall()
    say("Getting ready to finish the part")
    prob, origin, h, holes = build_problem(types.SimpleNamespace(**{**vars(s), "voxel": place[3]}))
    finish(s, prob, carry_over(grid, place, prob, origin, h), origin, h, holes, f"Done, {steps} steps")
    yield
