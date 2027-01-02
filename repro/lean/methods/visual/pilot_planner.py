"""Drive upstream Lean with in-process OpenAI tools and an isolated, RGB-only robot."""
import hashlib
import json
import os
from pathlib import Path
from pyrualean import play, arms
from pyrualean.openai_runtime import run_openai_agent
from pyrualean.hosts import xpolicylab_robodojo_rgb as host
from pyrualean.hosts.robodojo_native import NativeToolkit, NativeBackend

ENDPOINT = 'http://127.0.0.1:30000/v1'
MODEL = 'gemma-4-31B-it'
OPTIONS = dict(temperature=.6, max_tokens=8192, tool_choice='auto', retries=0,
               request_timeout_s=1500, extra_body=dict(top_p=.95, top_k=20,
                   chat_template_kwargs=dict(enable_thinking=False)))
BUDGET = dict(seconds=5400, tokens=8192, turns=100)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def materials(domain, arm, channel, sam, folder):
    if domain != 'Dojo' or arm not in ('lean', 'vega'):
        raise ValueError('unsupported comparison')
    state = channel.get_status()
    if state['step'] != 0 or state['over']:
        raise ValueError('requires untouched initial state')
    work = folder / 'workspace'
    work.mkdir(exist_ok=False)
    native = NativeToolkit(channel, sam, folder, verdict=None, colour_only=True)
    cell = host.Cell('arx_x5', 'anonymous', 0, max_episode_steps=state['step_limit'])
    card = host.dump_card(native, cell, folder)
    adapter = play.get_adapter('robodojo_xpl_rgb')
    if card.object_names or card.robot != adapter.name or card.max_env_steps != state['step_limit']:
        raise ValueError('unexpected task card')
    robot = adapter.robot_cls(NativeBackend(native), ledger=play.Ledger(), primitives='no-vla')
    toolkit = arms.ArmToolkit(robot, arm='cells', workspace=work, max_programs=None,
        program_timeout_s=BUDGET['seconds'], images='on-demand', feedback='pure',
        max_turns=BUDGET['turns'])
    prompt = play.build_prompt('cells', card, budget_s=BUDGET['seconds'], max_programs=None,
        images='on-demand', feedback='pure', guides=False, budget_mode='calls',
        adapter=adapter, primitives='no-vla')
    paths = [Path(p) for p in card.images.values()]
    if len(paths) != 3 or any(not p.is_file() or p.parent != folder/'card' for p in paths):
        raise ValueError('three native RGB cameras required')
    review = None
    if arm == 'vega':
        from vega_review import Review
        review = Review(toolkit, native, channel, sam)
    return robot, toolkit, review, prompt, paths

def run(domain, arm, seed, channel, sam, folder, *, transport):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('invalid seed')
    if not __debug__ or any(k.startswith(('P2_CHOICE','P2_DOUBT')) for k in os.environ):
        raise RuntimeError('unexpected execution settings')
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    robot, toolkit, review, prompt, paths = materials(domain, arm, channel, sam, folder)
    payload = prompt.encode('utf8')
    with (folder/'prompt.txt').open('xb') as f:
        f.write(payload)
    inputs = dict(prompt=sha(payload), camera_order=[p.name for p in paths],
                  cameras={p.name:sha(p.read_bytes()) for p in paths}, model=MODEL, sampling_seed=seed,
                  limits=dict(BUDGET, steps=channel.get_status()['step_limit']), options=OPTIONS)
    with (folder/'plan.json').open('x') as f:
        json.dump(inputs, f, sort_keys=True, allow_nan=False)
    channel.prepare_plan(arm, inputs)
    def request(url, body, timeout):
        if review is not None:
            review.new_request()
        return transport(url, body, timeout)
    original = Path.cwd()
    try:
        os.chdir(folder/'workspace')
        gen = run_openai_agent(prompt, paths, toolkit, model=MODEL, base_url=ENDPOINT, api_key=None,
            max_turns=BUDGET['turns'], budget_s=float(BUDGET['seconds']), out_dir=folder, arm='cells',
            on_timeout=lambda:robot._stop_episode('timeout'), should_stop=channel.episode_over,
            transport=request, **OPTIONS)
    finally:
        os.chdir(original)
    with (folder/'planner.json').open('x') as f:
        json.dump(dict(generation=gen, turns=toolkit.turns, finished=toolkit.finish,
            shown=[] if review is None else review.events), f, sort_keys=True, allow_nan=False)
    if gen.get('errors') or not gen.get('requests') or gen['status'] not in ('completed','timeout'):
        raise RuntimeError('planner transport did not complete')
    return dict(registry=sha((folder/'plan.json').read_bytes()), status=gen['status'],
                arm=arm, invoked=True, model=MODEL, attempts=1)

