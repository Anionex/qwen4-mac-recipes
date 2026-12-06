"""Exercise partial recovery using a loopback HTTP server and tiny fixture shards."""
import hashlib
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import restore


class RestoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.source = self.root/'edited'
        self.source.mkdir()
        self.out = self.root/'standard'
        self.data = {'a.safetensors': b'original a', 'b.safetensors': b'original b', 'config.json': b'{}'}
        self.files = {n: {'sha256': hashlib.sha256(v).hexdigest(), 'size': len(v)} for n,v in self.data.items()}
        for n,v in self.data.items():
            (self.source/n).write_bytes(v)
        self.requests = []
        outer = self
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                n = self.path[1:]
                outer.requests.append(n)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(outer.data[n])
            def log_message(self, *_):
                pass
        http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=http.serve_forever, daemon=True).start()
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        self.urls = [f'http://127.0.0.1:{http.server_port}']

    def test_complete_original_no_network_or_copy(self):
        self.assertEqual(restore.restore(self.files,[self.source],self.out,self.urls,offline=True),self.source)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.requests, [])

    def test_edited_and_missing(self):
        (self.source/'a.safetensors').write_bytes(b'modified a')
        (self.source/'config.json').unlink()
        restore.restore(self.files,[self.source],self.out,self.urls,plan=True)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.requests, [])
        restore.restore(self.files,[self.source],self.out,self.urls)
        self.assertEqual(self.requests,['a.safetensors','config.json'])
        self.assertEqual({f.name:f.read_bytes() for f in self.out.iterdir()},self.data)
        self.assertEqual((self.source/'a.safetensors').read_bytes(),b'modified a')
        self.assertNotEqual((self.source/'b.safetensors').stat().st_ino,(self.out/'b.safetensors').stat().st_ino)
        self.assertEqual(restore.restore(self.files,[self.source],self.out,self.urls,offline=True),self.out)
        self.assertEqual(len(self.requests),2)

    def test_multiple_partial_sources_work_offline(self):
        second = self.root/'spare'
        second.mkdir()
        (self.source/'a.safetensors').rename(second/'a.safetensors')
        restore.restore(self.files,[self.source,second],self.out,self.urls,offline=True)
        self.assertEqual(self.requests, [])
        self.assertEqual((self.out/'a.safetensors').read_bytes(),b'original a')

    def test_failed_download_is_not_published_and_retry_reuses_verified_files(self):
        for n in ('a.safetensors','b.safetensors'):
            (self.source/n).write_bytes(b'bad')
        self.data['b.safetensors']=b'corrupted!'
        with self.assertRaisesRegex(RuntimeError,'SHA-256 mismatch'):
            restore.restore(self.files,[self.source],self.out,self.urls)
        self.assertFalse(self.out.exists())
        self.data['b.safetensors']=b'original b'
        restore.restore(self.files,[self.source],self.out,self.urls)
        self.assertEqual(self.requests,['a.safetensors','b.safetensors','b.safetensors'])

    def test_no_download_if_no_weights_or_output_conflict(self):
        with self.assertRaises(ValueError):
            restore.restore(self.files,[],self.out,self.urls)
        (self.source/'b.safetensors').unlink()
        with self.assertRaisesRegex(ValueError,'offline'):
            restore.restore(self.files,[self.source],self.out,self.urls,offline=True)
        self.out.mkdir()
        (self.out/'keep').touch()
        with self.assertRaisesRegex(ValueError,'already exists'):
            restore.restore(self.files,[self.source],self.out,self.urls)
        self.assertTrue((self.out/'keep').is_file())
        self.assertEqual(self.requests, [])


if __name__ == '__main__':
    unittest.main()
