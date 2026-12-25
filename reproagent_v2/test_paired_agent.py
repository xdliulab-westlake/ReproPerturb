import json
import unittest
from copy import deepcopy

from paired_agent import (Cache, Session, axes, menu, play,
                          uniform_profile, verify, weights, SEEDS, METRICS)


def stub(prompt, seed, schema):
    state = json.loads(prompt.splitlines()[0])
    action = next(iter(state["actions"]))
    return json.dumps(dict(action=action, evidence=list(state["pairs"])[:1],
                           reason="paired test")), dict(total_tokens=4)


class PairedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = Cache()
        cls.profile = uniform_profile()
        cls.catalog = Session(cls.cache,16,0).catalog
        cls.index = axes(cls.catalog,cls.profile)
        cls.mass = {k:weights(spec,cls.profile,set().union(*cls.catalog.values()))
                    for k,spec in cls.index.items()}

    def test_prior_reweights_without_exclusion(self):
        self.assertEqual(len(self.index),2)
        for k,axis in self.index.items():
            mass = self.mass[k]
            self.assertEqual(len(mass),25)
            self.assertAlmostEqual(sum(mass.values()),1.)
            self.assertGreater(min(mass.values()),0)
            factor = next(iter(mass))[0]
            profile = deepcopy(self.profile)
            for row in profile.values():
                for sign in "-+":
                    if factor in row[sign]["factors"]:
                        row[sign]["mean"] -= 10
            new = weights(axis,profile,set().union(*self.catalog.values()))
            self.assertEqual(set(mass),set(new))
            self.assertLess(sum(new[b] for b in new if factor in b),
                            sum(mass[b] for b in mass if factor in b))

    def test_every_batch_is_two_complete_pairs(self):
        for seed in (0,1,2):
            d = play(self.cache,self.profile,stub,seed,"paired")
            queried = set()
            for i,r in enumerate(d["rounds"]):
                self.assertEqual(set(r["state"]["history"].get("per_id",{})),queried)
                self.assertFalse(queried.intersection(r["ids"]))
                self.assertEqual(r["result"]["seed_evals"],12*(i+1))
                action = r["state"]["actions"][r["decision"]["action"]]
                for j,bg in enumerate(r["contexts"]):
                    self.assertEqual(len(bg),2)
                    for idx,sign in enumerate(["minus","plus"]):
                        ds = r["evaluation"]["candidates"][r["ids"][2*j+idx]]
                        self.assertEqual(set(ds),set(bg)|{action[sign]})
                queried.update(r["ids"])
            self.assertEqual(len(queried),16)

    def test_shuffle_changes_only_visible_evidence(self):
        a,b = [play(self.cache,self.profile,stub,0,m) for m in ("paired","shuffled")]
        self.assertEqual(a["rounds"][0]["state"],b["rounds"][0]["state"])
        self.assertNotEqual(a["rounds"][1]["state"]["pairs"],b["rounds"][1]["state"]["pairs"])
        self.assertEqual([r["result"] for r in a["rounds"]],[r["result"] for r in b["rounds"]])
        before,after = b["rounds"][:2]
        for k,src in before["feedback_source"].items():
            raw = before["evaluation"]["feedback"][src]
            self.assertEqual(after["state"]["history"]["per_id"][k]["by_seed"],
                             [[round(raw[s][m],6) for m in METRICS] for s in SEEDS])

    def test_cross_needs_reversal_and_legal_unseen_contexts(self):
        axis = next(iter(self.index))
        pairs = self.index[axis]["pairs"]
        a,b = next((a,b) for a in self.mass[axis] for b in self.mass[axis]
                   if len(set(a+b))==4 and all(tuple(sorted(x)) in pairs for x in
                   [(a[0],b[0]),(a[1],b[1])]))
        prior = {"P1":(axis,a,pairs[a]),"P2":(axis,b,pairs[b])}
        def choices(values):
            visible = {k:{s:dict.fromkeys(METRICS,x) for s in SEEDS}
                       for k,x in zip(pairs[a]+pairs[b],values)}
            opts,_ = menu(self.index,self.mass,prior,visible,0,1)
            return [v for k,v in opts.items() if k.startswith("cross/")]
        self.assertFalse(choices([1,0,1,0]))
        cross = choices([1,0,0,1])
        self.assertTrue(cross)
        for _,contexts,parents in cross:
            self.assertEqual(parents,["P1","P2"])
            self.assertEqual(set().union(*contexts),set(a+b))
            self.assertTrue(set(contexts).isdisjoint({a,b}))

    def test_static_reuses_first_and_replay_detects_tamper(self):
        start = play(self.cache,self.profile,stub,0,"paired",8)["rounds"][0]
        def forbidden(*args):
            raise AssertionError("unexpected model call")
        d = play(self.cache,self.profile,forbidden,0,"static",8,(start["decision"],start["calls"]))
        saved = json.loads(json.dumps(d))
        verify(saved,self.cache,self.profile)
        saved["rounds"][-1]["result"]["proportion"] += 0.1
        with self.assertRaises(ValueError):
            verify(saved,self.cache,self.profile)

    def test_invalid_choices_cannot_spend_budget(self):
        def invalid(*args):
            return '{"action":"outside","reason":"x","evidence":[]}',{}
        with self.assertRaises(RuntimeError):
            play(self.cache,self.profile,invalid,1,"paired")

    def test_guidance_only_labels_visible_reversals(self):
        from paired_guidance import annotate
        state = dict(actions={"sample":dict(parents=[])},
                     pairs={"P1":dict(delta=[-.1,.04]),"P2":dict(delta=[.2,.03])})
        initial = json.dumps(state)+"\n/no_think"
        self.assertEqual(initial,annotate(initial))
        state["actions"]["cross"] = dict(parents=["P1","P2"])
        msg = json.loads(annotate(json.dumps(state)+"\n/no_think").splitlines()[0])
        self.assertEqual(msg["reversal_evidence"],{"cross":{"proportion":[-.1,.2]}})
        self.assertEqual(msg["actions"],state["actions"])
