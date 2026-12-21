"""Offline orchestration tests: no network access or heavyweight models."""
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/youtube_thai_pipeline.py'
spec = importlib.util.spec_from_file_location('youtube_pipeline', SCRIPT)
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


class YouTubePipelineTests(unittest.TestCase):
    def test_accepts_only_youtube_https(self):
        self.assertEqual(pipeline.validate_url('https://youtu.be/abc'), 'https://youtu.be/abc')
        for url in ['file:///etc/passwd', 'https://youtube.com.evil.test/watch?v=x', 'http://youtu.be/x']:
            with self.assertRaises(ValueError):
                pipeline.validate_url(url)

    def test_export_omits_empty_chunks_and_keeps_neutral_speakers(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / 'asr-typhoon.json').write_text(json.dumps({'segments': [
                {'start': 1.234, 'end': 2.5, 'speaker': 'SPEAKER_09', 'text': 'สวัสดี'},
                {'start': 3, 'end': 4, 'speaker': 'SPEAKER_10', 'text': ''},
            ]}), encoding='utf-8')
            pipeline.export_subtitles(folder)
            content = (folder / 'thai.srt').read_text(encoding='utf-8')
            self.assertIn('00:00:01,234 --> 00:00:02,500', content)
            self.assertIn('[SPEAKER_09] สวัสดี', content)
            self.assertEqual(content.count('-->'), 1)

    def test_download_uses_argument_list_and_records_actual_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            video = folder / 'source.webm'
            video.touch()
            item = {'url': 'https://youtu.be/test?x=1&y=2'}
            result = subprocess.CompletedProcess([], 0, str(video)+'\n', '')
            with patch.object(pipeline.subprocess, 'run', return_value=result) as run:
                pipeline.download(item, folder, SimpleNamespace(max_height=720), '/path with spaces/ffmpeg')
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[-1], item['url'])
            self.assertIn('--no-playlist', cmd)
            self.assertEqual(item['video'], str(video.resolve()))

    def test_subtitle_export_sorts_overlapping_split_turns(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary)
            (folder/'asr-typhoon.json').write_text(json.dumps({'segments':[
                {'start':0,'end':29.5,'speaker':'SPEAKER_00','text':'first'},
                {'start':29.5,'end':50,'speaker':'SPEAKER_00','text':'later'},
                {'start':18,'end':19,'speaker':'SPEAKER_01','text':'overlap'},
            ]}))
            pipeline.export_subtitles(folder)
            text=(folder/'thai.srt').read_text()
            self.assertLess(text.index('overlap'),text.index('later'))

    def test_failed_batch_item_does_not_block_next_and_resume_skips_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / 'manifest.json'
            items = []
            for key in ['bad', 'good']:
                folder = root / key
                folder.mkdir()
                video = folder / 'source.mp4'
                video.touch()
                items.append({'key': key, 'folder': str(folder), 'video': str(video), 'status': 'downloaded'})
            pipeline.write_json(manifest, {'items': items})
            args = SimpleNamespace(manifest=manifest, output_dir=root, models_dir=root,
                                   ffmpeg='/ffmpeg', threads=4, max_height=720, stage='analyze', force=False)
            def analyze(item, folder, *_):
                if item['key'] == 'bad':
                    raise RuntimeError('bad media')
                (folder / 'thai.srt').touch()
            with patch.object(pipeline, 'arguments', return_value=args), \
                 patch.object(pipeline, 'ffmpeg_executable', return_value='/ffmpeg'), \
                 patch.object(pipeline, 'analyze', side_effect=analyze) as run:
                self.assertEqual(pipeline.main(), 1)
                self.assertEqual(run.call_count, 2)
                run.reset_mock()
                self.assertEqual(pipeline.main(), 1)
                self.assertEqual(run.call_count, 1)
            saved = json.loads(manifest.read_text())
            self.assertEqual([x['status'] for x in saved['items']], ['failed', 'complete'])


if __name__ == '__main__':
    unittest.main()
