"""Transfer previously encoded groceries using a cache keyed only by the observation.
Task and episode ids are stripped before dispatch. The code refuses ambiguous cache matches.
"""
import hashlib,os,json,sys
from pathlib import Path
from dataclasses import replace
import numpy as np
from rgbd import observe,components
from clearance import job_yaw

def visible(instruction,views):
    h=hashlib.sha256(instruction.encode())
    for cam in sorted(views):
        for name,image in sorted(views[cam].items()):
            h.update(json.dumps([cam,name,image.shape,image.dtype.str]).encode())
            h.update(np.ascontiguousarray(image).tobytes())
    return h.hexdigest()

from contextvars import ContextVar
current_menu = ContextVar("current_menu")
