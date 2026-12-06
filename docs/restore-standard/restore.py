#!/usr/bin/env python3
"""Find or reconstruct the published standard Hybrid Q4 checkpoint."""
import argparse
import ctypes
import errno
import fcntl
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.error import URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = 'Qwen4-35B-A3B-Hybrid-Q4-MLX'
HUBS = {
    'modelscope': f'https://modelscope.cn/models/Anionex/{MODEL}/resolve/4656eb7e1979ccd7e06b6842774ce9c7b5998c42',
    'hf': f'https://huggingface.co/anionex/{MODEL}/resolve/e1896eceeed265c73aeeb311832ea45db7dfb6d0',
}
MARKER = '.restore-standard-v1'
BUF = 4 << 20


def valid(path, record, memo):
    try:
        st = path.stat()
    except FileNotFoundError:
        return False
    if not path.is_file() or st.st_size != record['size']:
        return False
    key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    if key not in memo:
        with path.open('rb') as f:
            if sys.platform == 'darwin':
                fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
            memo[key] = hashlib.file_digest(f, 'sha256').hexdigest()
    return memo[key] == record['sha256']


def local_copy(src, dst):
    if sys.platform == 'darwin':
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.clonefile(os.fsencode(src.resolve()), os.fsencode(dst), 0) == 0:
            return
        err = ctypes.get_errno()
        if err not in (errno.EXDEV, errno.ENOTSUP, errno.ENOSYS):
            raise OSError(err, os.strerror(err), dst)
    shutil.copyfile(src, dst)


def download(name, dst, record, mirrors):
    errors = []
    for mirror in mirrors:
        try:
            req = Request(mirror + '/' + name, headers={'Accept-Encoding': 'identity'})
            with urlopen(req, timeout=120) as res, dst.open('wb') as f:
                if res.status != 200:
                    raise ValueError(f'unexpected HTTP status {res.status}')
                h = hashlib.sha256()
                written = 0
                while chunk := res.read(BUF):
                    written += len(chunk)
                    if written > record['size']:
                        raise ValueError('unexpected file size')
                    f.write(chunk)
                    h.update(chunk)
            if written != record['size'] or h.hexdigest() != record['sha256']:
                raise ValueError('size or SHA-256 mismatch')
            return
        except (URLError, TimeoutError, ConnectionError, ValueError, IncompleteRead) as exc:
            errors.append(f'{mirror.split("/")[2]}: {exc}')
    raise RuntimeError(f'Could not verify {name}: ' + ', '.join(errors))


def restore(files, candidates, output, mirrors, *, plan=False, offline=False):
    output = output.parent.resolve() / output.name
    memo = {}
    stage = output.with_name('.' + output.name + '.restore-partial')
    dirs = list(dict.fromkeys(p.resolve() for p in [*candidates, output] if p.is_dir()))
    # Check the complete original first; do not copy it or touch the network.
    for d in dirs:
        if all(valid(d / n, rec, memo) for n, rec in files.items()):
            print(f'Using verified local weights: {d}', file=sys.stderr)
            return d
    if os.path.lexists(output):
        raise ValueError(f'Output already exists and is not a complete standard copy: {output}. Choose another --output.')
    if any(output.is_relative_to(d) for d in dirs):
        raise ValueError('Choose --output outside the input model directories.')
    if os.path.lexists(stage):
        if stage.is_symlink() or not stage.is_dir() or not (stage / MARKER).is_file():
            raise ValueError(f'Unrecognized staging directory: {stage}')
        dirs.insert(0, stage)
    if not any((d/n).is_file() for d in dirs for n in files if n.endswith('.safetensors')):
        raise ValueError('No existing weight shards found. Specify --source; no download started.')
    found = {n: next((d/n for d in dirs if valid(d/n, rec, memo)), None)
             for n, rec in files.items()}
    missing = [n for n, src in found.items() if src is None]
    print(f'Local: {len(files)-len(missing)} files. Download: {len(missing)} files, '
          f'{sum(files[n]["size"] for n in missing)/2**30:.2f} GiB.', file=sys.stderr)
    for n in missing:
        print(f'  {n} ({files[n]["size"]:,} bytes)', file=sys.stderr)
    if plan:
        return None
    if missing and offline:
        raise ValueError('Missing verified files; --offline forbids downloads.')
    output.parent.mkdir(parents=True, exist_ok=True)
    if not stage.exists():
        stage.mkdir()
        (stage / MARKER).touch()
    fd = os.open(stage, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for n, rec in files.items():
            target = stage/n
            if found[n] == target:
                continue
            with tempfile.TemporaryDirectory(dir=output.parent, prefix='.restore-file-') as tmp:
                part = Path(tmp)/n
                if found[n] is None:
                    download(n, part, rec, mirrors)
                else:
                    local_copy(found[n], part)
                    if not valid(part, rec, memo):
                        raise ValueError(f'Local file changed while copying: {n}')
                os.replace(part, target)
        if {p.name for p in stage.iterdir()} != set(files) | {MARKER}:
            raise ValueError(f'Unexpected files in the staging directory: {stage}')
        if os.path.lexists(output):
            raise ValueError(f'Output appeared during recovery: {output}')
        stage.rename(output)
        (output / MARKER).unlink()
    finally:
        os.close(fd)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, help='try this local ordinary checkpoint first')
    parser.add_argument('--source', type=Path, action='append', default=[], help='additional edited or partial directory (repeatable)')
    parser.add_argument('--output', type=Path, default=ROOT/'weights-restored')
    parser.add_argument('--hub', choices=HUBS, default='modelscope', help='preferred public mirror')
    parser.add_argument('--plan', action='store_true', help='check files and show downloads without writing')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--serve', type=Path, metavar='DRAFT', help='start the repository server using the verified weights')
    a = parser.parse_args()
    if a.plan and a.serve:
        parser.error('--plan and --serve cannot be combined')
    files = json.loads((HERE/'files.json').read_text())
    original = json.loads((ROOT/'sources/merged-sha256.json').read_text())
    if {n:r['sha256'] for n,r in files.items() if n.endswith('.safetensors')} != original:
        parser.error('inconsistent standard shard manifest')
    dirs = [a.original, ROOT/'weights', Path.home()/'.local/share/qwen4-hybrid-api/weights',
            *a.source, os.environ.get('QWEN4_MODEL'), ROOT/'weights-openuncensored']
    out = a.output.expanduser().absolute()
    try:
        path = restore(files, [Path(d).expanduser() for d in dirs if d], out,
                       [HUBS[a.hub], *(u for k,u in HUBS.items() if k != a.hub)],
                       plan=a.plan, offline=a.offline)
        if path and a.serve:
            os.environ['QWEN4_MODEL'] = str(path)
            os.execv(str(ROOT/'serve_splash.sh'), ['serve_splash.sh', str(a.serve.expanduser().resolve())])
        if path:
            print(path)
    except (OSError, RuntimeError, ValueError) as e:
        parser.exit(1, f'Restore failed: {e}\n')


if __name__ == '__main__':
    main()
