import contextlib
import io
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run
import audit_upstream
from test_agent import Stub
from test_paired_agent import stub


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache=run.Cache()
        cls.profile=run.agent.uniform_profile()

    def test_upstream_against_all_66_protocol_scores(self):
        rows,details=audit_upstream.audit()
        self.assertEqual([r['signed_hits6'] for r in rows],[6,6,6])
        with (run.HERE/'expected/Hypo17_panel11.csv').open(encoding='utf-8-sig') as f:
            records={(r['mode'],r['seed'],r['sample']):r for r in csv.DictReader(f)}
        self.assertEqual(len(records),66)
        for r in details:
            ref=records.pop((r['mode'],str(r['seed']),r['sample']))
            for k,v in r.items():
                self.assertEqual(str(v),ref[k])
        self.assertFalse(records)

    def test_offline_no_socket(self):
        with patch('socket.socket',side_effect=AssertionError('No network permitted')):
            rows=run.replay_all(self.cache,self.profile)
            self.assertEqual(len(rows),144)
            run.check_means(run.summary(rows))

    def test_input_change_rejected(self):
        with patch.object(run.agent,'fingerprint',return_value='changed'):
            with self.assertRaises(ValueError):
                run.check_files({'inputs'})

    def test_local_modes_with_fake_planners(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run.agent,'LocalPlanner',return_value=Stub()), \
             patch.object(run.pa,'PairedPlanner',return_value=stub),contextlib.redirect_stdout(io.StringIO()):
            for method in ['direct','paired','guided']:
                args=SimpleNamespace(policy=method,url='',model='stub',out=Path(tmp))
                result=run.local(self.cache,self.profile,args)
                self.assertEqual(len(result),12)
                self.assertEqual([r['budget'] for r in result],[4,8,12,16]*3)
