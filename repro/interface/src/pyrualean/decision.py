# Modified for the anonymous study and offline replay. See NOTICE and SOURCES.json.
# SPDX-License-Identifier: Apache-2.0
"""Two-arm feedback boundary for public, ambiguous locate reports. No access to evaluator data."""
from copy import deepcopy
from .referent_choice import session_of, step_of

def reset(robot):
    host=session_of(robot)
    if host is not None:
        host._decision_waiting=[]
        host._decision_seq=0
    robot._choices={}
    robot._skipped_ops=[]
    robot._blocked_at=None

def queue(host, query, camera, options, warning=None):
    # Only what the ordinary public grounding report exposes. Do not branch on picture mode.
    if not hasattr(host,'_decision_waiting') or len(options)<2:
        return
    host._decision_seq+=1
    host._decision_waiting.append((host._decision_seq,str(query),str(camera),step_of(host),deepcopy(options),warning))

def waiting(robot):
    return bool(getattr(session_of(robot),'_decision_waiting',()))

def refuse(robot,role):
    if not hasattr(robot,'_skipped_ops'):
        return
    if role not in robot._skipped_ops:
        robot._skipped_ops.append(role)
    robot._blocked_at=robot._backend.env_steps()

def guard(robot):
    if waiting(robot):
        refuse(robot,'motion')
        raise ValueError('Motion paused. Read the candidate list in this reply and choose in the next cell.')

def candidate(robot, group, number):
    """One-based number in an already returned report. Never choose on behalf of the model."""
    if type(group) is not int or type(number) is not int or group not in robot._choices:
        raise ValueError('Use a group and number from a returned candidate list.')
    step,options=robot._choices[group]
    if step != step_of(session_of(robot)):
        raise ValueError('Scene changed after this report. Locate again first.')
    if not 1<=number<=len(options):
        raise ValueError('Candidate numbers start at 1 and must be in this group.')
    return deepcopy(options[number-1])

def feedback(robot,result):
    host=session_of(robot)
    pending=getattr(host,'_decision_waiting',[])
    skipped=getattr(robot,'_skipped_ops',[])
    if not (pending or skipped):
        return
    groups=[]
    for g,q,camera,step,options,warning in pending:
        robot._choices[g]=(step,options)
        rows=[]
        for i,o in enumerate(options,1):
            row={k:o[k] for k in ('center_xyz','score','width_m','length_m','height_m','top_z','demoted','outside_reach') if k in o}
            rows.append(dict(number=i,**row))
        groups.append(dict(group=g,query=q,camera=camera,candidates=rows))
        if warning:groups[-1]["warning"]=warning
    pending.clear()
    result['decision_required']=dict(
        instruction=getattr(robot,'_instruction',None),groups=groups,not_executed=list(skipped),
        next_step='No skipped action was performed. Choose by the instruction. In the next cell pass robo.candidate(group, number) directly to the action (both start at 1), or refine the description. Check all remaining parts before finishing.')
    skipped.clear()

def unfinished(robot):
    # Same single review as for unconfirmed placements, never inspect goal predicates or change scores.
    if getattr(robot,'_blocked_at',None) is None or robot._blocked_at!=robot._backend.env_steps():
        return None
    robot._blocked_at=None
    return dict(error='An action was refused at the current step. Check which requested actions still need execution. If complete, repeat finish.',attempts=1)
