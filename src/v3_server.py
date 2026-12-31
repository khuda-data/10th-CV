"""Loopback only. Each launch and browser tab has an isolated capture token."""
import http.server as http, json,secrets,sys,threading,traceback,time,webbrowser,os
from pathlib import Path
from base64 import b64encode
try:
    from src.v3_engine import Engine,Session,create_models,encode_preview,ROOT,cv2,np
except ImportError:
    from v3_engine import Engine,Session,create_models,encode_preview,ROOT,cv2,np
from http.cookies import SimpleCookie
assets=ROOT/'web_v3'
angle_sheet = b'data:image/webp;base64,' + b64encode((assets/'angles.webp').read_bytes())
guard=threading.Lock()
compute=threading.Lock()
engine=det=mesh=current=None
token=secrets.token_urlsafe(24)
def work(s):
    global engine
    with compute:
        if s.closed.is_set():return
        try:
            if engine is None:engine=Engine()
            s.work(engine)
        except Exception:
            traceback.print_exc()
            s.error='모델을 불러오거나 분석하지 못했어요. 실행 창의 오류와 모델 파일을 확인하세요.'
def dispose():
    global current
    if current is not None:current.closed.set()
    current=None
def call(key,action,body):
    global current,det,mesh
    if action=='start':
        dispose()
        if det is None:det,mesh=create_models()
        current=Session()
        current.key=key
        threading.Thread(target=work,args=(current,),daemon=True).start()
        return {}
    s=current
    if s is None or s.key!=key:raise ValueError('세션이 종료됐어요. 처음부터 다시 시작해 주세요.')
    s.last=time.monotonic()
    if action=='clear':
        dispose()
        return {}
    if s.error:raise ValueError(s.error)
    if action in ('preview','frame'):
        rgb=cv2.imdecode(np.frombuffer(body,np.uint8),cv2.IMREAD_COLOR)
        if rgb is None:raise ValueError('프레임을 읽지 못했어요.')
        return s.frame(det,mesh,cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB),action=='frame')
    if action=='photos':
        if len(s.frames)!=17:raise ValueError('촬영이 끝나지 않았어요.')
        return {t:encode_preview(f.image) for t,f in s.frames.items()}
    if action=='preferences':
        p=json.loads(body)
        f,d,w=p['favorite'],p['direction'],p['weight']
        if (f is not None and f not in s.frames) or d not in (-1,0,1) or not 0<=w<=100:
            raise ValueError('선호 설정을 확인하세요.')
        s.prefs=(f,d,w/100)
    if action in ('preferences','status'):return s.status()
    if action=='save':return {'path':s.save()}
    raise ValueError('잘못된 요청입니다.')
class Handler(http.BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def reply(self,body,content='application/json',status=200):
        if not isinstance(body,bytes):body=json.dumps(body,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',content+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        try:self.wfile.write(body)
        except (ConnectionError,OSError):pass
    def do_GET(self):
        if self.headers.get('Host')!=self.server.host:return self.reply({},status=403)
        if self.path=='/':
            page = (assets/'index.html').read_bytes().replace(b'__TOKEN__',token.encode())
            return self.reply(page.replace(b'/angles.webp', angle_sheet),'text/html')
        for file,mime in [('app.js','text/javascript'),('angles.webp','image/webp'),('style.css','text/css'),('mark.svg','image/svg+xml')]:
            if self.path=='/'+file:return self.reply((assets/file).read_bytes(),mime)
        self.reply({},status=404)
    def do_POST(self):
        if (self.headers.get('Host')!=self.server.host or self.headers.get('Origin')!='http://'+self.server.host or
            self.headers.get('X-App')!=token or not self.headers.get('X-Tab')):return self.reply({},status=403)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<=n<=4000000:raise ValueError('입력이 너무 커요.')
            body=self.rfile.read(n)
            with guard:result=call(self.headers['X-Tab'],self.path[1:],body)
            self.reply(result)
        except ValueError as e:self.reply({'error':str(e)},status=400)
        except Exception:
            traceback.print_exc()
            self.reply({'error':'처리하지 못했어요. 실행 창에서 오류를 확인하세요.'},status=500)
def serve():
    cv2.setNumThreads(1)
    server=http.ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.host='127.0.0.1:'+str(server.server_port)
    url='http://'+server.host
    print('SelfiePreference v3   '+url+'\n종료하려면 이 창을 닫으세요.',flush=True)
    if '--no-browser' not in sys.argv:webbrowser.open(url)
    server.timeout=1
    try:
        while True:
            server.handle_request()
            with guard:
                if current and time.monotonic()-current.last>600:dispose()
    except KeyboardInterrupt:pass
    finally:
        with guard:
            dispose()
            if det:det.close();mesh.close()
        server.server_close()
if __name__=='__main__':serve()
