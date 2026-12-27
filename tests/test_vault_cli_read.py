"""HTTP-level regressions for direct note reads and legacy fallback."""
import io
import json
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from tests.test_vault_cli_capture_status import _load_vault


@pytest.mark.parametrize('status', [None, 404, 405, 401, 403, 500])
def test_read_direct_endpoint_and_legacy_fallback(monkeypatch, capsys, status):
    vault = _load_vault()
    monkeypatch.setattr(vault, 'MAX_RETRIES', 0)
    note = dict(id='custom/id', title='Found', category='novel-kind', body='Body', tags='[]')
    requests = []

    def urlopen(req, **kwargs):
        requests.append(req)
        if len(requests) == 1:
            assert req.full_url == 'https://example.invalid/notes/custom%2Fid'
            assert req.get_header('Authorization') == 'Bearer test-token'
            assert req.method == 'GET'
            if status:
                raise HTTPError(req.full_url, status, 'error', {}, io.BytesIO(b'error'))
            return io.BytesIO(json.dumps(note).encode())
        assert '/memory/notes-by-category?' in req.full_url
        return io.BytesIO(json.dumps({'total': 1, 'notes': [note]}).encode())

    monkeypatch.setattr(vault.urllib.request, 'urlopen', urlopen)
    args = SimpleNamespace(note_id=note['id'], category='novel-kind')
    cfg = dict(base_url='https://example.invalid', token='test-token')
    if status in (401, 403, 500):
        with pytest.raises(vault.VaultError):
            vault.cmd_read(args, cfg)
        assert len(requests) == 1
    else:
        vault.cmd_read(args, cfg)
        assert 'Body' in capsys.readouterr().out
        assert len(requests) == (1 if status is None else 3)


def test_read_not_found_describes_legacy_fallback(monkeypatch):
    vault = _load_vault()
    def get(cfg, path, params=None):
        if path.startswith('/notes/'):
            raise vault.VaultError('missing', status_code=404)
        return {'total': 0}
    monkeypatch.setattr(vault, 'api_get', get)
    with pytest.raises(vault.VaultError, match='older servers, pass --category') as exc:
        vault.cmd_read(SimpleNamespace(note_id='missing', category=None), {})
    assert 'no GET' not in str(exc.value)
