import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from demo_app.benchmarks import collect, number, summarize_run


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.work=self.root/'work';self.work.mkdir()
        (self.work/'runtime-summary.json').write_text(json.dumps({'total_elapsed_seconds':12,
            'stages':[{'stage':'asr','elapsed_seconds':4,'compute_device':'cpu','model':'/private/models/tiny.en'}]}))
        (self.work/'evaluation-report.json').write_text(json.dumps({'device':'cpu','metrics':{
            'duration_seconds':30,'accepted_ad_events':2,'speech_overlap_seconds':0,'tts_fit_rate':0.5}}))

    def test_missing_accuracy_is_not_zero_and_paths_are_removed(self):
        result=summarize_run(self.root,'id','clip')
        self.assertIsNone(result['quality']['llm_ad_eval'])
        self.assertEqual(result['quality']['detected_speech_overlap_seconds'],0)
        self.assertEqual(result['models']['asr'],'tiny.en')
        self.assertNotIn('/private/',json.dumps(result))

    def test_split_worker_time_includes_upstream_asr(self):
        result=summarize_run(self.root,'id','clip',dialogue_runtime={
            'total_elapsed_seconds':3,'stages':[{'stage':'asr','elapsed_seconds':2}]})
        self.assertEqual(result['total_seconds'],15)
        self.assertEqual(len(result['stages']),2)

    def test_unfinished_job_is_excluded_from_measured_plots(self):
        server=SimpleNamespace(repository=self.root,data=self.root,job_store=None,
                               jobs={'pending':{'state':'running'}})
        self.assertEqual(collect(server)['jobs'],[])

    def test_nonfinite_and_boolean_values_are_not_scores(self):
        for value in [math.nan,math.inf,True,'100']:
            self.assertIsNone(number(value))

    def test_catalog_and_live_copy_of_job_are_not_plotted_twice(self):
        catalog=self.root/'docs'/'benchmarks';catalog.mkdir(parents=True)
        (catalog/'results.json').write_text(json.dumps({'jobs':[{
            'id':self.root.name,'label':'Published name','total_seconds':12}]}))
        server=SimpleNamespace(repository=self.root,data=self.root.parent,job_store=None,
                               jobs={self.root.name:{'state':'finished','title':'Live copy'}})
        rows=collect(server)['jobs']
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['label'],'Published name')


if __name__=='__main__':unittest.main()
