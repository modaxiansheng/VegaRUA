"""Integration tests using only supplied data and scripted responses."""
from pathlib import Path
import json
import shutil
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import inputs
import run
import score


class DecisionInterface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b=inputs.Bank(HERE/"example")

    def test_inputs_and_sampling(self):
        self.assertEqual((len(self.b.data),self.b.meta["variants"],self.b.verify_pictures()), (4,18,20))
        self.assertEqual(len(set(self.b.keys())),90)
        for ident,q in self.b.data.items():
            self.assertEqual(len({inputs.seed_of(ident,i) for i in range(5)}), 5)
            initial = None
            for c in q["conditions"]:
                p=self.b.request((ident,c,0),"local",{})
                self.assertEqual(set(p),{"model","messages","seed","chat_template_kwargs", *inputs.SAMPLING})
                self.assertEqual(p["seed"],inputs.seed_of(ident,0))
                if initial is None:
                    initial=p["messages"][0]
                self.assertEqual(p["messages"][0],initial)
                self.assertIsInstance(p["messages"][1]["content"],str)
                last=p["messages"][-1]["content"]
                self.assertEqual(sum(z["type"]=="image_url" for z in last),
                                 2 if c in ("show","show_moved","text_plain") else 0)
                self.assertEqual(last[-1]["type"],"text")
                self.assertIn("pose.grounding['candidates'][i]",last[-1]["text"])

    def test_first_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            out=Path(root)/"run"
            def execute(handler):
                return run.evaluate(self.b,out,"first",{},handler,revision="1")
            self.assertEqual(execute(run.fixed_first)["new"],90)
            original=(out/"answers.jsonl").read_bytes()
            self.assertEqual(execute(lambda _:self.fail("unexpected request"))["new"],0)
            self.assertEqual(original,(out/"answers.jsonl").read_bytes())
            with self.assertRaises(ValueError):
                run.evaluate(self.b,out,"first",{},run.fixed_first,revision="2")
            meta,rows=score.completed(out)
            results=score.summarize(score.material(meta["bank"]),rows,tests=False)
            for source in results.values():
                self.assertEqual(source["tests"]["text_effect"]["diff"],1)
                self.assertEqual(source["tests"]["show_effect"]["diff"],1)
                self.assertEqual(source["tests"]["gap"]["diff"],0)
            (out/"answers.jsonl").write_bytes(original+original.splitlines(keepends=True)[0])
            with self.assertRaises(ValueError):
                score.completed(out)
            with self.assertRaises(ValueError):
                execute(run.fixed_first)

    def test_score_metadata_and_partial_answer(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            run.evaluate(self.b,out,"first",{},run.fixed_first,revision="1")
            meta=out/"run.json"
            original=meta.read_bytes()
            settings=json.loads(original)
            settings["messages_sha256"]="0"*64
            meta.write_text(json.dumps(settings))
            with self.assertRaisesRegex(ValueError,"logical inputs"):
                score.completed(out)
            meta.write_bytes(original)
            answers=out/"answers.jsonl"
            rows=answers.read_bytes()
            answers.write_bytes(rows[:-1])
            with self.assertRaisesRegex(ValueError,"incomplete answer"):
                score.completed(out)
            rows=rows.splitlines(keepends=True)
            first=json.loads(rows[0])
            first["text"]=0
            answers.write_bytes((json.dumps(first)+"\n").encode()+b"".join(rows[1:]))
            with self.assertRaisesRegex(ValueError,"response structure"):
                score.completed(out)

    def test_interruption_and_recovery(self):
        with tempfile.TemporaryDirectory() as out:
            seen=[]
            def stub(request):
                if len(seen)==3:
                    raise RuntimeError("stop after three")
                seen.append(request["seed"])
                return "unparsed", "stop"
            with self.assertRaisesRegex(RuntimeError,"stop after three"):
                run.evaluate(self.b,out,"local",{},stub,revision="fixture")
            with self.assertRaisesRegex(ValueError,"missing 87"):
                score.completed(Path(out))
            result=run.evaluate(self.b,out,"local",{},run.fixed_first,revision="fixture")
            self.assertEqual(result,dict(new=87,total=90,already_present=3))
            _,parsed=score.completed(Path(out))
            self.assertEqual(sum(r[3] is None for r in parsed),3)

    def test_invalid_and_swap(self):
        self.assertIsNone(score.grammar.parse("more pose.grounding['candidates'][1]",2))
        self.assertIsNone(score.grammar.parse("pose.grounding['candidates'][1]",2,"length"))
        self.assertIsNone(score.grammar.parse("pose.grounding['candidates'][2]",2))
        self.assertEqual(score.grammar.named("pose.grounding['candidates'][2]"),2)
        self.assertEqual(score.grammar.parse('pose.grounding["candidates"][0]',2),0)
        records=[(*key,0,0)for key in self.b.keys()]
        mapped=score.history.responses(score.material("example"),records)
        for i,variants in mapped.items():
            for condition,answers in variants.items():
                self.assertEqual({r[0] for r in answers},{int(condition.endswith("_moved"))})

    def test_detect_changed_data(self):
        with tempfile.TemporaryDirectory() as root:
            copy=Path(root)/"copied"
            shutil.copytree(HERE/"example",copy)
            one=next((copy/"pictures").glob("*.png"))
            one.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"image changed"):
                inputs.Bank(copy).verify_pictures()
            with (copy/"prompts.jsonl.gz").open("ab") as stream:
                stream.write(b"x")
            with self.assertRaisesRegex(ValueError,"prompt file changed"):
                inputs.Bank(copy)

    def test_adapter_transport(self):
        from unittest.mock import patch
        q=next(self.b.keys())
        body=self.b.request(q,"toy",{"enable_thinking":False})
        def response():
            return json.dumps({"choices":[{"message":{"content":"answer"},"finish_reason":"stop"}]}).encode()
        with patch("http.client.HTTPConnection") as connection:
            res=connection.return_value.getresponse.return_value
            res.status=200
            res.read.side_effect=response
            client=run.LocalChat("http://127.0.0.1:8000/v1",30)
            self.assertEqual(client(body),("answer","stop"))
            request=connection.return_value.request.call_args.args
            self.assertEqual(request[:2],("POST","/v1/chat/completions"))
            self.assertEqual(json.loads(request[2]),body)
        with self.assertRaises(ValueError):
            run.LocalChat("http://192.0.2.2/v1",1)


if __name__=="__main__":
    unittest.main(verbosity=2)
