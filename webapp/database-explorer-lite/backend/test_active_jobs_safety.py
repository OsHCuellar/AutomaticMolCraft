"""Stage 6 safety: active-job discovery and cancellation must remain available after navigation."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from plugin_jobs import router as plugin_router


class TestActiveJobsSafety(unittest.TestCase):
    def test_plugin_active_list_excludes_completed_and_can_cancel(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / 'jobs'
            folder.mkdir()
            active_id = 'a' * 32
            complete_id = 'b' * 32
            for job_id, state in [(active_id, 'queued'), (complete_id, 'completed')]:
                target = folder / job_id
                target.mkdir()
                (target / 'status.json').write_text(json.dumps({
                    'jobId': job_id, 'status': state, 'toolName': 'Example',
                }), encoding='utf-8')
            # Queued recovery requires payload; test the live manager directly
            # after injecting an active status once initialization finishes.
            with patch.dict(os.environ, {'MOLCRAFT_PLUGIN_JOBS_DIR': str(folder)}):
                from plugin_jobs import get_plugin_job_manager
                manager = get_plugin_job_manager()
                manager._write_status(active_id, status='queued')
                app = FastAPI()
                app.include_router(plugin_router)
                client = TestClient(app)
                listed = client.get('/tools/jobs/active')
                self.assertEqual(listed.status_code, 200, listed.text)
                self.assertEqual([job['jobId'] for job in listed.json()['jobs']], [active_id])
                self.assertEqual(client.delete('/tools/jobs/' + active_id).status_code, 200)
                self.assertEqual(client.get('/tools/jobs/active').json()['jobs'], [])

    def test_analysis_active_list_excludes_completed_and_can_cancel(self):
        import main
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            active_id = 'a1b2c3d4e5f6'
            completed_id = 'b1c2d3e4f5a6'
            for job_id, status in [(active_id, 'queued'), (completed_id, 'completed')]:
                path = folder / job_id
                path.mkdir()
                (path / 'status.json').write_text(json.dumps({
                    'status': status, 'tool_id': 'example',
                }), encoding='utf-8')
            with patch.object(main, 'ANALYSIS_WORK_DIR', folder):
                client = TestClient(main.app)
                listed = client.get('/analysis-tools/jobs/active')
                self.assertEqual(listed.status_code, 200, listed.text)
                self.assertEqual([job['jobId'] for job in listed.json()['jobs']], [active_id])
                self.assertEqual(client.delete('/analysis-tools/jobs/' + active_id).status_code, 200)
                self.assertEqual(client.get('/analysis-tools/jobs/active').json()['jobs'], [])


if __name__ == '__main__':
    unittest.main()
