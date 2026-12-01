"""The real server's part modules (BUILD_PLAN M1 new files: face, eyes, skin and the chain runner looks).
chargen scene_server, 15 Nov 2026.

No module of this package imports bpy, mh_* or PIL at import time: the authority process (no Blender) and the plain
Python tests import them. Code that needs Blender imports it inside the function that runs in the worker.
"""
