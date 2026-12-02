# SPDX-License-Identifier: GPL-3.0-or-later
"""TurboTrack - fast GPU camera tracking / solving for Blender."""

bl_info = {
    "name": "TurboTrack Camera Solver",
    "author": "TurboTrack contributors",
    "version": (1, 1, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar (N) > TurboTrack",
    "description": "Fast GPU-accelerated camera tracking and solving for VFX (video or image sequences)",
    "category": "Motion Tracking",
}

import bpy

from . import deps, operators, props, ui


class TT_Preferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    deps_path: bpy.props.StringProperty(
        name="Dependency Folder", subtype="DIR_PATH", default="",
        description="Where PyTorch/OpenCV are installed for the solver. Leave empty for the default "
                    "(Blender user scripts folder). Use a short path like C:\\TurboTrackDeps if Windows "
                    "reports path-length errors")

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "deps_path")
        layout.label(text="Current: " + deps.deps_dir())
        ui.draw_env(layout)
        row = layout.row()
        op = row.operator("turbotrack.install_deps", text="Install / Repair (Auto GPU)")
        op.gpu = "auto"
        op = row.operator("turbotrack.install_deps", text="Force NVIDIA CUDA")
        op.gpu = "cuda"
        op = row.operator("turbotrack.install_deps", text="CPU only")
        op.gpu = "cpu"


def register():
    bpy.utils.register_class(TT_Preferences)
    props.register()
    operators.register()
    ui.register()


def unregister():
    ui.unregister()
    operators.unregister()
    props.unregister()
    bpy.utils.unregister_class(TT_Preferences)
