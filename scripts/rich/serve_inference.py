"""Serve saved inference artifacts with byte ranges for browser video seeking."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import argparse
import os
from pathlib import Path
import re


class InferenceHandler(SimpleHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def end_headers(self):
        self.send_header('Accept-Ranges', 'bytes')
        super().end_headers()

    def send_head(self):
        self._range_remaining = None
        value = self.headers.get('Range')
        path = Path(self.translate_path(self.path))
        if not value or not path.is_file(): return super().send_head()
        stream = path.open('rb'); stat = os.fstat(stream.fileno()); size = stat.st_size
        match = re.fullmatch(r'bytes=(\d*)-(\d*)', value)
        start = end = None
        if match and any(match.groups()):
            first, last = match.groups()
            if first:
                start = int(first); end = min(int(last), size-1) if last else size-1
            elif int(last) > 0:
                start = max(0, size-int(last)); end = size-1
        if start is None or end is None or not 0 <= start <= end < size:
            stream.close(); self.send_response(416); self.send_header('Content-Range', f'bytes */{size}')
            self.send_header('Content-Length', '0'); self.end_headers(); return None
        self.send_response(206); self.send_header('Content-Type', self.guess_type(str(path)))
        self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.send_header('Content-Length', str(end-start+1)); self.send_header('Last-Modified', self.date_time_string(stat.st_mtime))
        self.end_headers(); stream.seek(start); self._range_remaining = end-start+1
        return stream

    def copyfile(self, source, outputfile):
        if self._range_remaining is None: return super().copyfile(source, outputfile)
        remaining = self._range_remaining
        while remaining:
            data = source.read(min(128*1024, remaining))
            if not data: break
            outputfile.write(data); remaining -= len(data)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);p.add_argument('--port',type=int,default=4177)
    args=p.parse_args();root=args.directory.resolve(strict=True)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),partial(InferenceHandler,directory=str(root)))
    print(f'Serving {root} at http://127.0.0.1:{args.port}/',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
