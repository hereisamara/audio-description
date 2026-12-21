"""The review additions must coexist with main's HTTP speech service."""
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from demo_app.server import Demo, Handler
from offline_ad_poc.tts_client import TtsError


class StudioCompatibilityTests(unittest.TestCase):
    def setUp(self):
        temporary=TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.server=Demo(('127.0.0.1',0),Path(temporary.name),None,
                         Path(__file__).resolve().parents[1],None,tts_url='http://tts:7861')
        self.addCleanup(self.server.server_close)
        self.log=patch.object(Handler,'log_message')
        self.log.start()
        self.addCleanup(self.log.stop)
        thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        thread.start()
        self.addCleanup(thread.join,2)
        self.addCleanup(self.server.shutdown)

    def get(self,path):
        connection=HTTPConnection('127.0.0.1',self.server.server_port,timeout=5)
        try:
            connection.request('GET',path)
            response=connection.getresponse()
            self.assertEqual(response.status,200)
            return json.loads(response.read())
        finally:
            connection.close()

    def test_tts_capabilities_native_history_and_comparisons_coexist(self):
        with patch('demo_app.server.available_voices',return_value={'en':'mms-tts-eng','th':'mms-tts-tha'}):
            caps=self.get('/api/capabilities')
        self.assertTrue(caps['job_history'])
        self.assertTrue(caps['tts_service'])
        self.assertEqual(caps['thai_voice'],'mms-tts-tha')
        identity='a'*32
        self.server.jobs[identity]={'state':'running','title':'Live CPU job','stage':'pipeline'}
        self.assertEqual(self.get('/api/jobs')['jobs'][0]['id'],identity)
        comparisons=self.get('/api/benchmarks')['jobs']
        self.assertNotIn(identity,{row['id'] for row in comparisons})
        self.assertTrue(any(row['quality']['llm_ad_eval'] is None for row in comparisons))

    def test_speech_service_outage_keeps_review_results_available(self):
        with patch('demo_app.server.available_voices',side_effect=TtsError('TTS service is unreachable')):
            caps=self.get('/api/capabilities')
        self.assertFalse(caps['worker'])
        self.assertIn('unreachable',caps['tts_detail'])
        self.assertTrue(self.get('/api/benchmarks')['jobs'])


if __name__=='__main__':unittest.main()
