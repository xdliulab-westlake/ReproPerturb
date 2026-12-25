import contextlib
import io
import json
import unittest
from agent import Cache, LocalPlanner, uniform_profile, play, parse, missing_pairs
from replay import Session, SEEDS


class Stub:
    model = "unit-test"
    url = "local-stub"

    def __init__(self, malformed=False):
        self.prompts = []
        self.schemas = []
        self.malformed = malformed

    def __call__(self,prompt,seed,schema):
        self.prompts.append(prompt)
        self.schemas.append(schema)
        if self.malformed:
            return "invalid",{}
        props = schema["properties"]
        requested = props["ids"]["minItems"]
        old = props["evidence"].get("items",{}).get("enum",[])
        return json.dumps({"ids":props["ids"]["items"]["enum"][:requested],
                           "reason":"test","evidence":old[:1]}),{"total_tokens":1}


class AgentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = Cache()
        cls.profile = uniform_profile()

    def run_policy(self,mode,planner):
        with contextlib.redirect_stdout(io.StringIO()):
            return play(self.cache,planner,mode,0,16,self.profile)

    def test_shared_prior(self):
        self.assertEqual(len(self.profile),17)
        self.assertEqual(self.profile["wnt"]["flow"],"+++")
        self.assertEqual(sum(len(v[d]["factors"]) for v in self.profile.values() for d in "+-"),24)
        self.assertNotAlmostEqual(self.profile["wnt"]["-"]["mean"],3.35074,places=3)

    def test_history_isolation_and_budget(self):
        model=Stub()
        a=self.run_policy("adaptive",model)
        self.assertEqual([r["result"]["seed_evals"] for r in a["rounds"]],[12,24,36,48])
        self.assertEqual(len(model.prompts),4)
        seen=set()
        for t,(r,prompt,schema) in enumerate(zip(a["rounds"],model.prompts,model.schemas)):
            allowed=set(schema["properties"]["ids"]["items"]["enum"])
            self.assertEqual(len(allowed),323-4*t)
            self.assertFalse(allowed & seen)
            self.assertEqual(set(r["visible_before"].get("per_id",{})),seen)
            seen.update(r["decision"]["ids"])
            for key in ("recipe_id","C140","H163","H164","true_proportion","ensemble_rank","ground_truth","signed_hits"):
                self.assertNotIn(key,prompt)
        self.assertEqual(len(seen),16)

    def test_matched_feedback(self):
        a,b=Stub(),Stub()
        true=self.run_policy("adaptive",a)
        shuffled=self.run_policy("shuffled",b)
        self.assertEqual(a.prompts[0],b.prompts[0])
        self.assertNotEqual(a.prompts[1],b.prompts[1])
        # Same stub choices, so unshuffled final evaluations must agree.
        self.assertEqual(true["metrics"],shuffled["metrics"])
        for rnd in range(3):
            old=shuffled["rounds"][rnd]
            shown=shuffled["rounds"][rnd+1]["visible_before"]["per_id"]
            for k,source in old["feedback_source"].items():
                raw=old["evaluation"]["feedback"][source]
                self.assertEqual(shown[k]["by_seed"],[[round(raw[s][m],6) for m in
                                 ("proportion","cosine")] for s in SEEDS])

    def test_static_budgets(self):
        for method,n in [("random",0),("one_shot",1)]:
            model=Stub()
            result=self.run_policy(method,model)
            self.assertEqual(len(model.prompts),n)
            self.assertEqual(result["metrics"][-1]["budget"],16)
            if n:
                self.assertEqual(result["plan"],sum([r["decision"]["ids"] for r in result["rounds"]],[]))

    def test_reject_and_no_fallback(self):
        model=Stub(malformed=True)
        with self.assertRaises(RuntimeError):
            self.run_policy("adaptive",model)
        self.assertEqual(len(model.prompts),3)
        for ids,ev in [(["x","x"],["old"]),(["x","y"],[]),(["x","y"],["future"]),(["old","y"],["old"])]:
            with self.assertRaises(ValueError):
                parse(json.dumps(dict(ids=ids,evidence=ev,reason="test")),["x","y"],{"old":1},2)

    def test_pair_coverage(self):
        s=Session(self.cache,4,0)
        self.assertEqual({a[0] for a in missing_pairs(s.catalog,dict.fromkeys(
            [k for k,v in s.catalog.items() if len(v)==1 and v[0] in ("BMP4","XAV939")]),self.profile)},{"wnt","bmp"})

    def test_duplicate_repair_does_not_query_until_complete(self):
        class Repeat(Stub):
            def __call__(self,prompt,seed,schema):
                answer,usage = super().__call__(prompt,seed,schema)
                data = json.loads(answer)
                data["ids"] = [data["ids"][0]] * len(data["ids"])
                return json.dumps(data),usage
        model=Repeat()
        with contextlib.redirect_stdout(io.StringIO()):
            result=play(self.cache,model,"adaptive",0,8,self.profile)
        self.assertEqual(len(model.prompts),8)
        for i,schema in enumerate(model.schemas):
            self.assertEqual(schema["properties"]["ids"]["minItems"],4-i%4)
            self.assertEqual(len(schema["properties"]["ids"]["items"]["enum"]),323-i)
            self.assertEqual(len(schema["properties"]["evidence"].get("items",{}).get("enum",[])),4*(i//4))
        self.assertEqual(result["rounds"][1]["result"]["seed_evals"],24)

    def test_model_sees_factors_instead_of_row_numbers(self):
        model=Stub()
        a=self.run_policy("adaptive",model)
        codes={v:k for k,v in a["inputs"]["factor_codes"].items()}
        for i,call in enumerate(model.schemas):
            self.assertFalse(any(f"q{j:03}" in model.prompts[i] for j in range(323)))
            options=call["properties"]["ids"]["items"]["enum"]
            self.assertEqual(len(set(options)),323-4*i)
            ids=a["rounds"][i]["decision"]["ids"]
            self.assertEqual(options[:4],["".join(codes[d] for d in a["rounds"][i]["evaluation"]["candidates"][k]) for k in ids])


    def test_local_only(self):
        for url in ["https://example.com:123/v1","http://127.0.0.1:8117@other:80/v1"]:
            self.assertRaises(ValueError,LocalPlanner,url,"model")

