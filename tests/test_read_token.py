"""DASHBOARD_READ_TOKEN opens the DB table routes and nothing else."""
import os
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))

from health_server import create_app  # noqa: E402

TOKEN = 't' * 40
ALLOWED = {'/api/db/tables', '/api/db/table/<path:name>'}


class TestReadToken(unittest.TestCase):

    def setUp(self):
        self.storage = Mock()
        self.storage.db_browse_enabled.return_value = True
        self.storage.db_list_tables.return_value = ['orders']
        self.storage.db_fetch_table.return_value = {'rows': []}
        self.app = create_app(storage_backend=self.storage)
        self.client = self.app.test_client()

    def _env(self, token=TOKEN):
        return patch.dict(os.environ, {
            'DASHBOARD_READ_TOKEN': token, 'DASHBOARD_PASSWORD': 'pw'})  # pragma: allowlist secret

    def _status(self, path, sent=TOKEN, method='GET'):
        return self.client.open(path, method=method, headers={
            'Authorization': f'Bearer {sent}'}).status_code

    def test_token_reads_tables(self):
        with self._env():
            self.assertEqual(self._status('/api/db/tables'), 200)
            self.assertEqual(self._status('/api/db/table/orders'), 200)

    def test_wrong_unset_or_short_token_is_rejected(self):
        with self._env():
            self.assertEqual(self._status('/api/db/tables', 'nope'), 401)
        for token in ('', 'short'):
            with self._env(token):
                self.assertEqual(self._status('/api/db/tables', token), 401)

    def test_token_opens_no_other_route(self):
        with self._env():
            for rule in self.app.url_map.iter_rules():
                if rule.rule in ALLOWED | {'/health'}:
                    continue
                path = rule.rule.replace('<path:filename>', 'style.css') \
                    .replace('<timestamp>', 'x').replace('<job_id>', 'x')
                for method in rule.methods - {'HEAD', 'OPTIONS'}:
                    with self.subTest(path=path, method=method):
                        self.assertEqual(
                            self._status(path, method=method), 401)

    def test_table_routes_are_get_only(self):
        with self._env():
            self.assertEqual(self._status('/api/db/tables', method='POST'), 405)

    def test_password_login_still_works(self):
        with self._env():
            self.assertEqual(self.client.get(
                '/api/db/tables', auth=('admin', 'pw')).status_code, 200)


if __name__ == '__main__':
    unittest.main()
