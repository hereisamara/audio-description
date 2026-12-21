import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('khayab_eval', SCRIPTS / 'run_khayab_eval.py')
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class ReportTests(unittest.TestCase):
    def fixture(self, root):
        folder = root / 'episode'
        folder.mkdir()
        segments = [{'start': i, 'end': i+1, 'speaker': 'SPEAKER_00', 'text': text}
                    for i, text in enumerate(['ผู้บรรยาย', 'สวัสดีครับ', 'ผสม', 'ไม่แน่ใจ', ''])]
        (folder/'asr-typhoon.json').write_text(json.dumps({'segments':segments}))
        (folder/'summary.json').write_text(json.dumps({'runtime_seconds':{'asr':1,'diarization':2,'yamnet':1}}))
        return [{'youtube_id':'episode','title':'ทดสอบ','video_seconds':60,'audio_seconds':60}]

    def test_mixed_and_uncertain_are_not_counted_as_dialogue_or_ad(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); items=self.fixture(root)
            labels=root/'labels.tsv'
            evaluation.write_tsv(labels,[
                {'youtube_id':'episode','cue':1,'role':'ad','text':'ผู้บรรยาย'},
                {'youtube_id':'episode','cue':2,'role':'dialogue','text':'สวัสดีครับ'},
                {'youtube_id':'episode','cue':3,'role':'mixed','text':'ผสม'},
            ],['youtube_id','cue','role','text'])
            evaluation.report(items,root,labels)
            totals=json.loads((root/'report.json').read_text())['totals']
            self.assertEqual([totals[x] for x in ['dialogue_segments','estimated_ad_segments',
                                                'mixed_segments','uncertain_segments']], [1,1,1,1])
            self.assertEqual(totals['transcript_cues'],4)

    def test_changed_asr_text_rejects_old_annotation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); items=self.fixture(root)
            labels=root/'labels.tsv'
            evaluation.write_tsv(labels,[{'youtube_id':'episode','cue':1,'role':'ad','text':'stale text'}],
                                 ['youtube_id','cue','role','text'])
            with self.assertRaisesRegex(ValueError,'no longer matches'):
                evaluation.report(items,root,labels)

    def test_duplicate_annotations_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'labels.tsv'
            row={'youtube_id':'episode','cue':1,'role':'ad','text':'text'}
            evaluation.write_tsv(path,[row,row],list(row))
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                evaluation.annotations(path)


if __name__=='__main__':
    unittest.main()
