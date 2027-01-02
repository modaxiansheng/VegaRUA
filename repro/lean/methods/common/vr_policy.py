"""Run only the published PyRUA-Lean controller on the policy side."""
from pathlib import Path
import sys,os,hashlib,json,re
from pyrualean import play,arms
from pyrualean.prompt import TaskCard
from pyrualean.openai_runtime import run_openai_agent
from vr_link import pack,data,sha
ENDPOINT='http://127.0.0.1:30000/v1'
MODEL='gemma-4-31B-it'
OPTIONS=dict(temperature=.6, max_tokens=8192, tool_choice='auto', retries=0,request_timeout_s=1500,
             extra_body=dict(top_p=.95,top_k=20,chat_template_kwargs=dict(enable_thinking=False)))
def prepare(backend,arm,seed,turns,root):
    assert arm in ('lean','vega') and turns in (2,40,100) and 0<=seed<2**32
    payload=backend.ask('card');info=payload['card']
    assert info['robot']in ('libero','robotwin','robocasa') and set(info['images'].values())==set(payload['files'])
    cards=root/'card';workspace=root/'workspace';cards.mkdir();workspace.mkdir()
    for k,fn in info['images'].items():
        assert re.fullmatch(r'[a-zA-Z0-9_]+\.png',fn)
        p=cards/fn
        with p.open('xb')as out:out.write(data(payload['files'][fn]))
        info['images'][k]=str(p)
    card=TaskCard(**info);adapter=play.get_adapter(card.robot)
    robo=adapter.robot_cls(backend,ledger=play.Ledger(),primitives='full')
    toolkit=arms.ArmToolkit(robo,arm='cells',workspace=workspace,max_programs=None,program_timeout_s=7200,
                            images='on-demand',feedback='pure',max_turns=turns)
    prompt=play.build_prompt('cells',card,budget_s=7200,max_programs=None,images='on-demand',
                             feedback='pure',guides=False,budget_mode='calls',adapter=adapter,primitives='full')
    images=[Path(p) for p in card.images.values()]
    inputs=dict(prompt=sha(prompt.encode()),camera_order=[p.name for p in images],cameras={p.name:sha(p.read_bytes())for p in images},
                model=MODEL,seed=seed,turns=turns,budget_s=7200,max_steps=card.max_env_steps,options=OPTIONS)
    with (root/'prompt.txt').open('x')as f:f.write(prompt)
    with (root/'plan.json').open('xb')as f:f.write(pack(inputs)+b'\n')
    review=None
    if arm=='vega':
        from action_review import Review
        review=Review(toolkit)
    assert backend.ask('plan',inputs=inputs)=='go'
    return prompt,images,robo,toolkit,review,workspace
def run(backend,arm,seed,turns,root,transport):
    prompt,images,robo,tools,review,workspace=prepare(backend,arm,seed,turns,root)
    def request(url,body,timeout):
        if review is not None:review.new_request()
        return transport(url,body,timeout)
    old=Path.cwd()
    try:
        os.chdir(workspace)
        gen=run_openai_agent(prompt,images,tools,model=MODEL,base_url=ENDPOINT,api_key=None,
            max_turns=turns,budget_s=7200.,out_dir=root,arm='cells',
            on_timeout=lambda:robo._stop_episode('timeout'),should_stop=None,transport=request,**OPTIONS)
    finally:os.chdir(old)
    out=dict(generation=gen,turns=tools.turns,finished=tools.finish,review=review.events if review else [])
    with (root/'planner.json').open('xb')as f:f.write(pack(out)+b'\n')
    if gen.get('errors') or not gen.get('requests') or gen.get('status')not in ('completed','timeout'):
        raise RuntimeError('planner transport incomplete')
    assert backend.ask('close')=='accepted'
    return dict(status=gen['status'],attempts=1,decision_calls=gen['requests'])

