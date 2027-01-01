"""Agent-side entrypoint. No simulator filesystem, evaluator, task key, seed catalogue or GPU."""
import sys,os
import json,hashlib,threading
from pathlib import Path
import numpy as np
from pyrualean import play,decision,arms,grounding,referent_choice
from pyrualean.hosts import xpolicylab_robotwin as host
from pyrualean.hosts.sam3_service import Remote
from pyrualean.hosts.sam3_local import Segmented
from pyrualean.harness import check_coder_robot
from pyrualean.robotwin_xpl import RobotwinXplRobot
from pyrualean.skydive.config import DuplexConfig
from program_client import Client
import program_tools as bridge
URL='http://127.0.0.1:30000/v1'
MODEL=dict(gemma='gemma-4-31B-it',qwen='Qwen3.8-27B')
def hash_json(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,default=lambda a:a.tolist()).encode()).hexdigest()
def prepare(policy,mode,seed):
    assert mode in ('text','show','view')
    if policy=='gemma':os.environ['P2_MODEL']='gemma4'
    if mode!='text':
        os.environ.pop('P2_CHOICE',None)
        os.environ['P2_CHOICE_MODE']=mode
    else:
        os.environ.pop('P2_CHOICE_MODE',None)
        os.environ['P2_CHOICE']='0'
    os.environ['P2_SAMPLE_SEED']=str(seed)

def born(connection,sam,out):
    tk=host.RobotwinToolkit(connection,sam,out,canonical=True)
    bridge.setup(tk,sam)
    return tk

def init(robot,language):
    bridge.install(robot,language)
    # ArmToolkit implements the shared one-time warning on refused motion.
    robot._finish_check=lambda:None

def instrument(out):
    from collections import Counter
    stats=Counter()
    moves=[]
    orig_selector=decision.candidate
    orig_feedback=decision.feedback
    orig_pictures=referent_choice.take_pictures
    def selected(robo,group,number):
        obj=orig_selector(robo,group,number)
        stats['selectors']+=1
        return obj
    selected.__doc__=orig_selector.__doc__
    def delivered(robo,result):
        orig_feedback(robo,result)
        notice=result.get('decision_required') or {}
        groups=notice.get('groups') or []
        stats['groups']+=len(groups)
        if groups:stats['reports']+=1
        if notice.get('not_executed'):stats['refusals']+=1
        if groups or notice:
            moves.append(dict(tick=robo._backend.env_steps(),groups=len(groups),digest=hash_json(notice)))
    def pictures(robo):
        images,lines=orig_pictures(robo)
        assert len(images)==2*len(lines)
        stats['marked' if lines and referent_choice.is_candidates(lines) else 'plain']+=len(images)
        return images,lines
    decision.candidate=selected
    decision.feedback=delivered
    referent_choice.take_pictures=pictures
    return dict(counts=stats,returns=moves)

def full(connection,mode,model,steps,out):
    feedback=instrument(out)
    sam=Remote('127.0.0.1:8455')
    assert sam.healthy()
    cell=host.Cell('test','anonymous',0,max_episode_steps=connection.get_status()['step_limit'])
    base=play.build_prompt
    old_arms=play.ArmToolkit
    def boot(cell,directory,**kw):
        assert kw['canonical']
        return born(connection,sam,directory),[]
    host.boot=boot
    def tools(robot,**kw):
        init(robot,connection.get_obs()['instruction'])
        return old_arms(robot,**kw)
    play.ArmToolkit=tools
    play.build_prompt=lambda *a,**k:base(*a,**k)+bridge.GUIDE
    opts=dict(play.EVAL_OPENAI_OPTIONS)
    if steps!=100:opts.update(max_replies=steps+2)
    if steps==100:
        assert opts==dict(thinking=False,temperature=.6,max_tokens=8192,max_replies=120,nudges=20,
                       request_timeout_s=3600,extra_body=dict(top_p=.95,top_k=20))
    cfg=DuplexConfig.from_profile('static_eval')
    value=play.play_episode(cell,out,model=MODEL[model],base_url=URL,robot='robotwin_xpl',
                        max_turns=steps,budget_s=43200,episode_end='finish',max_attempts=1,
                        openai_options=opts,duplex=True,duplex_config=cfg)
    (out/'exposure.json').write_text(json.dumps(feedback,allow_nan=False))
    if value['status'] in ('error','boot_error') or value.get('error'):
        raise RuntimeError('agent technical failure: '+str((value.get('error') or {}).get('type') if isinstance(value.get('error'),dict) else 'runtime'))
    assert value['host']['referent_choice']['attached']==(mode!='text')
    assert value['host']['referent_choice']['mode']==('off' if mode=='text' else mode)
    generation=value.get('generation') or {}
    faults=generation.get('errors') or []
    status=value['status']
    if status=='planner_error' or faults:
        log=(out/'openai_events.jsonl').read_text()
        if 'exceed_context_size_error' in log:status='context_budget'
        else:status='transport'
    return dict(status=status,prompt=value['prompt']['sha256'],arm=mode,model=MODEL[model],
                attempts=value.get('planner_attempts'),configured_calls=steps,invoked=bool(generation.get('requests')))
