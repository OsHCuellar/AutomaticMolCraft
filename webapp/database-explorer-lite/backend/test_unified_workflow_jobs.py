"""Backend contract test for sequential plug-in jobs with applied descriptor output.

The workflow controller is in the browser. This test verifies the worker APIs
used by its dependency chain; browser-specific behavior needs manual testing.
"""
from __future__ import annotations

import os
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from plugin_jobs import router as plugin_job_router


class TestUnifiedWorkflowJobs(unittest.TestCase):
    def test_descriptor_created_by_one_job_is_used_by_next_job(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.dict(os.environ, {
                'MOLCRAFT_PLUGIN_JOBS_DIR': os.path.join(temp, 'jobs'),
                'MOLCRAFT_ANALYSIS_RESULTS_DIR': os.path.join(temp, 'analysis'),
            }):
                app = FastAPI()
                app.include_router(plugin_job_router)
                client = TestClient(app)
                data = {
                    'ids': ['a', 'b', 'c', 'd'],
                    'columns': {
                        'a_0': [1.0, 2.0, 4.0, 8.0],
                        'a_1': [8.0, 6.0, 3.0, 1.0],
                        'energy': [0.1, 0.3, 0.7, 0.8],
                    },
                    'meta': {'numericColumns': ['a_0', 'a_1', 'energy']},
                    'descriptors': {},
                }

                def submit_and_wait(tool_id, params):
                    response = client.post(f'/tools/{tool_id}/jobs', json={'dataset': data, 'params': params})
                    self.assertEqual(response.status_code, 202, response.text)
                    job_id = response.json()['jobId']
                    for _ in range(150):
                        status = client.get(f'/tools/jobs/{job_id}').json()
                        if status['status'] in {'completed', 'failed', 'interrupted', 'cancelled'}:
                            break
                        time.sleep(.04)
                    self.assertEqual(status['status'], 'completed', status)
                    result = client.get(f'/tools/jobs/{job_id}/result')
                    self.assertEqual(result.status_code, 200, result.text)
                    return result.json()

                descriptor_result = submit_and_wait('descriptor_from_columns', {
                    'descriptor_name': 'CUSTOM', 'columns': ['a_0', 'a_1'], 'keep_columns': True,
                })
                descriptor = descriptor_result['addDescriptor']
                self.assertEqual(descriptor['name'], 'CUSTOM')
                # This models the frontend workflow's Apply results operation.
                data['descriptors'][descriptor['name']] = descriptor
                pca_result = submit_and_wait('pca_descriptor', {
                    'descriptor_name': 'CUSTOM', 'pc1_name': 'pc1', 'pc2_name': 'pc2',
                })
                self.assertEqual([v['name'] for v in pca_result['addColumns']], ['pc1', 'pc2'])
                self.assertEqual(len(pca_result['addColumns'][0]['values']), 4)


if __name__ == '__main__':
    unittest.main()
