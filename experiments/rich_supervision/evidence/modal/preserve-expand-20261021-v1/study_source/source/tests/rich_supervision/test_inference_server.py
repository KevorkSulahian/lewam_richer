from functools import partial
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import pytest
from scripts.rich.serve_inference import InferenceHandler


def test_video_byte_ranges_are_exact_and_seekable(tmp_path):
    content=bytes(range(256))*4
    (tmp_path/'sample.mp4').write_bytes(content)
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(InferenceHandler,directory=str(tmp_path)))
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    url=f'http://127.0.0.1:{server.server_port}/sample.mp4'
    try:
        for interval,expected in [('bytes=100-199',content[100:200]),('bytes=1000-',content[1000:]),('bytes=-11',content[-11:])]:
            with urlopen(Request(url,headers={'Range':interval})) as response:
                assert response.status==206 and response.headers['Accept-Ranges']=='bytes'
                assert response.read()==expected and int(response.headers['Content-Length'])==len(expected)
        with urlopen(Request(url,method='HEAD',headers={'Range':'bytes=0-9'})) as response:
            assert response.status==206 and response.headers['Content-Range']=='bytes 0-9/1024' and response.read()==b''
        with pytest.raises(HTTPError) as error:urlopen(Request(url,headers={'Range':'bytes=1024-'}))
        assert error.value.code==416
        with urlopen(url) as response:assert response.status==200 and response.read()==content
    finally:
        server.shutdown();thread.join();server.server_close()
