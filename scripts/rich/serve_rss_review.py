"""Serve a staged blinded review on localhost and persist validated annotations."""
from pathlib import Path
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import threading
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.rss_review import validate_annotation
from lewam.rich_supervision.provenance import atomic_json


def make_handler(directory, annotation_file, *, port):
    manifest=json.loads((directory/'review.json').read_text())
    lock=threading.Lock()
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(directory),**kwargs)
        def reply(self,status,data):
            body=json.dumps(data).encode();self.send_response(status)
            self.send_header('Content-Type','application/json');self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def read_annotations(self):
            rows=json.loads(annotation_file.read_text()) if annotation_file.exists() else []
            return [validate_annotation(row,manifest) for row in rows]
        def do_GET(self):
            if self.path=='/annotations':
                with lock:self.reply(200,self.read_annotations())
            else:super().do_GET()
        def do_POST(self):
            if self.path!='/annotations':self.reply(404,{'error':'Unknown endpoint'});return
            if self.headers.get('Origin') not in (None,f'http://127.0.0.1:{port}',f'http://localhost:{port}'):
                self.reply(403,{'error':'Local review origin required'});return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=16384:raise ValueError('Invalid body size')
                row=validate_annotation(json.loads(self.rfile.read(length)),manifest)
                with lock:
                    rows={r['case_id']:r for r in self.read_annotations()};rows[row['case_id']]=row
                    atomic_json(annotation_file,list(rows.values()))
                self.reply(200,{'saved':row['case_id'],'count':len(rows)})
            except (ValueError,KeyError,TypeError) as exc:self.reply(400,{'error':str(exc)})
    return Handler


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--annotations',type=Path,required=True);p.add_argument('--port',type=int,default=4193)
    a=p.parse_args();directory=a.directory.resolve();annotations=a.annotations.resolve()
    if directory==annotations or directory in annotations.parents:raise ValueError('Annotations must be outside served root')
    # Only a curated public manifest, HTML, and opaque media names belong here.
    allowed={'index.html','review.json','media'}
    if any(path.name not in allowed or path.is_symlink() for path in directory.iterdir()):
        raise ValueError('Unexpected files could expose assignment key')
    annotations.parent.mkdir(parents=True,exist_ok=True)
    server=ThreadingHTTPServer(('127.0.0.1',a.port),make_handler(directory,annotations,port=a.port))
    print(f'http://127.0.0.1:{a.port}/',flush=True);server.serve_forever()


if __name__=='__main__':main()
