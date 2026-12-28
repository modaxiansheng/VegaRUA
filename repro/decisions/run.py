"""Run the forced-choice interface with a scripted policy or a user-specified local VLM.

The model receives only the request dictionary. The driver never opens labels
or past responses. Expect five samples per available condition.
"""
import argparse
import fcntl
import http.client
import ipaddress
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from inputs import Bank, SAMPLES, SAMPLING, require, seed_of, sha


class LocalChat:
    """Minimal loopback chat completion client. Does not follow redirects or retry."""
    def __init__(self, address, timeout):
        addr = urlsplit(address)
        require(addr.scheme == "http" and addr.hostname and addr.username is None and
                addr.password is None and not addr.query and not addr.fragment and
                addr.path.rstrip("/") in ("", "/v1"), "specify the local server root or /v1")
        require(addr.hostname == "localhost" or ipaddress.ip_address(addr.hostname).is_loopback,
                "this example client accepts loopback endpoints")
        self.host = addr.hostname
        self.port = addr.port or 80
        self.timeout = timeout

    def __call__(self, payload):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            conn.request("POST","/v1/chat/completions",json.dumps(payload,allow_nan=False).encode(),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError("local inference returned HTTP " + str(response.status))
            choice = json.loads(response.read())["choices"][0]
            return choice["message"].get("content"), choice["finish_reason"]
        finally:
            conn.close()


def fixed_first(request):
    """Transport fixture. Uses the first displayed entry under every condition."""
    require([x["role"] for x in request["messages"]] == ["user","assistant","user"], "missing turns")
    return "pose.grounding['candidates'][0]", "stop"


def completed_keys(path, valid):
    done = set()
    if path.exists():
        with path.open("rb") as stream:
            for line in stream:
                require(line.endswith(b"\n"), "incomplete answer at end of file")
                r = json.loads(line)
                k = r["id"], r["condition"], r["sample"]
                require(type(k[2]) is int and k in valid and k not in done, "unexpected or duplicate sample")
                require(r["seed"] == seed_of(k[0],k[2]), "sampling seed changed")
                require((r["text"] is None or isinstance(r["text"],str)) and isinstance(r["finish"],str),
                        "invalid response structure")
                done.add(k)
    return done


def evaluate(bank, out, model, template, respond, *, revision, method="adapter"):
    """respond(payload) returns (answer_text, finish_reason). Supply a stable revision identifier."""
    require(isinstance(model,str) and model.strip() and isinstance(revision,str) and revision.strip(),
            "record model and revision")
    require(isinstance(template,dict), "template must be a JSON object")
    meta = dict(bank=bank.name, inventory=sha((bank.directory/"inventory.json").read_bytes()),
                method=method, model=model, revision=revision, chat_template_kwargs=template,
                samples=SAMPLES, sampling=SAMPLING, keys=len(bank.data),
                messages_sha256=bank.meta["messages_sha256"])
    expected = set(bank.keys())
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = out/"run.json"
        answers = out/"answers.jsonl"
        if settings.exists():
            require(json.loads(settings.read_bytes()) == meta, "cannot mix model revisions, settings or banks")
        else:
            require(not answers.exists(),"unidentified previous results")
            with settings.open("x",encoding="utf-8") as f:
                json.dump(meta, f, indent=2, sort_keys=True, allow_nan=False)
                f.write("\n")
        done=completed_keys(answers, expected)
        start_count=len(done)
        bank.verify_pictures()
        with answers.open("a", encoding="utf-8") as dest:
            for key in bank.keys():
                if key in done:
                    continue
                payload = bank.request(key, model, template)
                ident, condition, sample = key
                text, finish = respond(payload)
                require((text is None or isinstance(text,str)) and isinstance(finish,str),
                        "invalid response structure")
                response = dict(id=ident,condition=condition,sample=sample,
                                seed=seed_of(ident,sample),text=text,finish=finish)
                dest.write(json.dumps(response,ensure_ascii=False,allow_nan=False)+"\n")
                dest.flush()
                done.add(key)
                if len(done)%500==0:
                    print(len(done),"of",len(expected),file=sys.stderr,flush=True)
        require(completed_keys(answers,expected)==expected, "incomplete run")
    return {"total":len(done),"already_present":start_count,"new":len(done)-start_count}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=HERE/"example")
    cli.add_argument("--out",type=Path,required=True)
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("--first",action="store_true",help="scripted first-entry test without inference")
    choice.add_argument("--url",help="a local OpenAI-compatible server, e.g. http://127.0.0.1:8000/v1")
    cli.add_argument("--model",help="model name expected by the local endpoint")
    cli.add_argument("--revision",help="identify the weights, quantization and template for this run")
    cli.add_argument("--template",type=json.loads,default={"enable_thinking":False})
    cli.add_argument("--timeout",type=float,default=900)
    args = cli.parse_args()
    bank=Bank(args.data)
    if args.first:
        if args.model or args.revision:
            cli.error("the scripted fixture has a fixed model name and revision")
        result=evaluate(bank,args.out,"first-entry",{},fixed_first,revision="fixture-1",method="scripted")
    else:
        if not args.model or not args.revision:
            cli.error("--url needs a model and a revision")
        result=evaluate(bank,args.out,args.model,args.template,LocalChat(args.url,args.timeout),
                        revision=args.revision,method="local-chat")
    print(json.dumps(result))


if __name__=="__main__":
    main()
