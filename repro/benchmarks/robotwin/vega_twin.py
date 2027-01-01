"""Keep native RoboTwin arm geometry and measured encoders inside static Duplex.

Only a staged copy of PyRUA-Lean imports this file. No controller, model or simulator globals are patched.
"""
from functools import wraps
from math import isclose
import numpy as np
from ..hosts import robotwin_kinematics as kin, robotwin_dojo_tools as native
from ..hosts.robotwin_native import RobotwinToolkit, RobotwinBackend
from .reflex import SlipMonitor

def require(condition, message):
    if not condition:
        raise RuntimeError('RoboTwin adapter: '+message)

def attach_twin(tk, robo, controller, config, hooks):
    require(isinstance(tk,RobotwinToolkit) and isinstance(robo._backend,RobotwinBackend)
            and robo._backend.toolkit is tk, 'unexpected toolkit or backend')
    require(config.profile_name=='static_eval' and not config.enable_visual_servo_reflex and
            not config.enable_stall_reflex, 'this adapter implements the tested static profile only')
    require(tk.shift is not None and tk.shift.yaw_deg==0,
            'the current RoboTwin arm solver requires the unrotated canonical frame')
    rig=tk.rig
    p=tk._primitives
    require(p.rig is rig and p.env is rig.env, 'different motion and observation sources')
    for tag in ('move_pose','grip','home'):
        tool=tk._tools.get(tag)
        require(getattr(tool,'func',None) is getattr(native,tag) and tool.args[0] is p, 'foreign handler '+tag)
    def check_frame():
        require(np.allclose(tk.shift.offset,kin.FRAME_OFFSET,rtol=0,atol=1e-10) and
                isclose(kin.TABLE_Z,tk.table_z,rel_tol=0,abs_tol=1e-10),'stale or incompatible kinematic frame')
    def sensors():
        check_frame()
        state=rig.state()
        for key,n in [('arm_qpos_real12',12),('left_finger_qpos',2),('right_finger_qpos',2)]:
            v=state.get(key)
            require(v is not None and np.shape(v)==(n,) and np.isfinite(v).all(),'missing or invalid encoder '+key)
        return state
    sensors()
    hold={side:False for side in native.ARMS}
    watch=None
    old_step=rig.env.step
    hooks.remember(rig.env,'step')

    @wraps(old_step)
    def step(action):
        controller.check_preempt()
        before=rig.status()['step']
        result=old_step(action)
        after=rig.status()['step']
        require(before is not None and after==before+1,'nonconsecutive native step')
        # No unrequested rendering. Read encoders during active slip checks and for listeners.
        state=sensors() if (watch is not None or controller._on_step_hooks) else None
        controller.notify_native_step(after,state)
        if watch is not None and not rig.over():
            arm=watch.arm
            actual=native._opening(state,arm)
            tip=kin.tcp(kin.fk(arm,native._joints(state,arm)))
            watch.update(actual,tuple(map(float,tip)))
        return result

    rig.env.step=step
    move=tk._tools['move_pose']
    grip=tk._tools['grip']
    home=tk._tools['home']
    def begin():
        controller.mark_action_started()
        controller.check_preempt()
        return sensors()

    @wraps(move)
    def move_pose(xyz,arm='right',gripper=0,pitch=None,yaw=None,roll=None,path='auto'):
        nonlocal watch
        state=begin()
        if arm in native.ARMS:
            cmd=native._command(gripper)
            if cmd is not None and cmd>0:
                hold[arm]=False
            actual=native._opening(state,arm)
            carrying=bool(hold[arm] and (cmd==0 or (cmd is None and native._closed_last(p,arm)))
                          and .05<=actual<=.88)
            mon=SlipMonitor(controller,arm,actual,carrying)
            watch=mon if mon.carrying else None
        try:
            return move(xyz=xyz,arm=arm,gripper=gripper,pitch=pitch,yaw=yaw,roll=roll,path=path)
        finally:
            watch=None

    @wraps(grip)
    def measured_grip(arm='right',gripper=1,opening=None):
        begin()
        res=grip(arm=arm,gripper=gripper,opening=opening)
        if arm in native.ARMS and 'holding' in res:
            actual=native._opening(sensors(),arm)
            require(abs(actual-res['opening'])<=.000501,'gripper feedback did not use the measured opening')
            hold[arm]=bool(res['holding'] and .05<=actual<=.88)
        return res

    @wraps(home)
    def native_home(*args,**kw):
        begin()
        return home(*args,**kw)

    def observing(fn):
        @wraps(fn)
        def observe(*args,**kw):
            controller.mark_action_started()
            check_frame()
            return fn(*args,**kw)
        return observe

    tk._tools.update(move_pose=move_pose,grip=measured_grip,home=native_home)
    for tag in ('locate','segment','back_project'):
        if callable(tk._tools.get(tag)):
            tk._tools[tag]=observing(tk._tools[tag])

