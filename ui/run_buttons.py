# SPDX-License-Identifier: GPL-3.0-or-later
"""Optimize, Stop, Update shape and Max voxels"""
import time
import bpy
import numpy as np
from bpy.props import IntProperty
from mathutils import Vector

from ..jobs import Job, PAUSE, Running
from ..result.surface import show_result
from ..run import run
from ..scene.lookup import role_objects, world
from ..scene.memory import voxel_limit


class TOPO_OT_run(bpy.types.Operator):
    """Optimize the part, redrawing after every step. Press Esc to stop early"""
    bl_idname, bl_label = "topo.run", "Optimize"
    more: IntProperty(default=0, min=-1, options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return not Running.busy

    def execute(self, context):                           # from scripts: all in one go
        try:
            for _ in run(context.scene, self.more):
                pass
        except ValueError as e:
            context.scene.topo.status = str(e)
            self.report({'ERROR'}, str(e))
            return {'FINISHED'}
        self.report({'INFO'}, context.scene.topo.status)
        return {'FINISHED'}

    def invoke(self, context, event):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        Running.job = self.mine = Job(context.scene, run(context.scene, self.more))
        Running.busy, self.said, self.drawn = True, "", 0
        self.timer = context.window_manager.event_timer_add(0.005, window=context.window)
        context.window_manager.modal_handler_add(self)
        self.mine.start()
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        job, s = self.mine, self.mine.scene.topo
        if event.type == 'ESC' and event.value == 'PRESS' and not job.finishing:
            job.stop = True
            s.status = "Stopping..."
        elif event.type != 'TIMER':
            return {'PASS_THROUGH'}                       # you can keep working while it runs
        job.serve(0.03)
        going = job.is_alive() or not job.tasks.empty()
        if not going:
            self.cancel(context)
            if job.error:
                s.status = job.error
            self.report({'ERROR'} if job.error and not job.stop else {'INFO'}, s.status)
        if s.status != self.said and (not going or time.time() - self.drawn >= PAUSE):
            self.said, self.drawn = s.status, time.time()
            self.redraw(context)
        return {'RUNNING_MODAL'} if going else {'FINISHED'}

    def cancel(self, context):
        self.mine.dead = True
        Running.busy, Running.job = False, None
        context.window_manager.event_timer_remove(self.timer)

    def redraw(self, context):
        for a in context.window.screen.areas:
            if a.type == 'VIEW_3D':
                a.tag_redraw()


class TOPO_OT_stop(bpy.types.Operator):
    """Stop here and finish the shape as it is now. The Esc key does the same"""
    bl_idname, bl_label = "topo.stop", "Stop"

    @classmethod
    def poll(cls, context):
        job = Running.job
        return bool(job and not job.stop and not job.finishing)

    def execute(self, context):
        Running.job.stop = True
        Running.job.scene.topo.status = "Stopping..."
        return {'FINISHED'}


class TOPO_OT_show(bpy.types.Operator):
    """Show the shape as it is after the latest finished step"""
    bl_idname, bl_label = "topo.show", "Update shape"

    @classmethod
    def poll(cls, context):
        job = Running.job
        return bool(job and job.latest and not job.finishing)

    def execute(self, context):
        with Running.job.at_home():
            prob, x, origin, h, holes = Running.job.latest
            show_result(prob, x, origin, h, holes, False)
        return {'FINISHED'}


class TOPO_OT_most(bpy.types.Operator):
    """Set the smallest voxel size that fits in the memory that is free right now. Finer detail, but slower"""
    bl_idname, bl_label = "topo.most_voxels", "Max voxels"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return bool(role_objects('DESIGN')) and not Running.busy

    def execute(self, context):
        s = context.scene.topo
        limit = voxel_limit(s, True)
        pts = np.array([world(o) @ Vector(c) for o in role_objects('DESIGN') for c in o.bound_box])
        size = pts.max(0) - pts.min(0)
        h = float(max((np.prod(np.maximum(size, 1e-6)) / limit) ** (1 / 3), size.max() / 2000, 1e-4))
        while np.maximum(1, np.round(size / h)).prod() > 0.98 * limit:
            h *= 1.002
        if s.auto:                                        # carries on from the other sizes
            s.auto = False
        s.voxel = h
        self.report({'INFO'}, f"{int(np.maximum(1, np.round(size / s.voxel)).prod()):,} voxels of {s.voxel:.3g} mm")
        return {'FINISHED'}
