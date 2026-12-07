"""Day 3 HTTP/MQTT client; protocol implementation is included."""
import sys
sys.dont_write_bytecode = True
import copy


# ========================================================================
# topgun_protocol.py
"""Organizer API v1: raw image GET, per-image JSON POST, MQTT v5 over WSS."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import ssl
import threading
import time
from urllib.parse import urlsplit
import requests

TRACKS={'Embedded','EdgeAI','Market'}

class ProtocolError(RuntimeError):pass

def http_settings(config,password=None):
    base=config.get('base_url','').rstrip('/')
    parsed=urlsplit(base)
    if parsed.scheme not in {'http','https'} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('Set http.base_url to the organizer URL without embedded credentials')
    if 'REPLACE' in base.upper():raise ValueError('The organizer HTTP URL has not been supplied')
    env_name=config.get('bearer_token_env','DAY3_HTTP_PASSWORD')
    password=password if password is not None else os.environ.get(env_name)
    if not password:raise ValueError('Set '+env_name+' to the WEBSITE LOGIN password, or use --prompt-http-password')
    try:password.encode('latin-1')
    except UnicodeEncodeError:
        raise ValueError('Website login password contains characters that cannot be sent in the HTTP Authorization header. Check the keyboard language and enter the exact tesa-score login password. If the actual password contains Thai, ask the organizer which authentication encoding is supported.') from None
    if any(ord(char)<32 or ord(char)==127 for char in password):
        raise ValueError('Website login password contains a newline or control character. Enter the password alone, without copied line breaks.')
    return dict(base_url=base,password=password,connect_timeout=float(config.get('connect_timeout',10)),
                read_timeout=float(config.get('read_timeout',30)))

def mqtt_settings(config):
    url=urlsplit(config.get('url','wss://tesa-score.c333m.site/mqtt/'))
    if url.scheme not in {'ws','wss'} or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError('MQTT URL must be ws:// or wss:// without credentials/query/fragment')
    username=os.environ.get(config['username_env']) if config.get('username_env') else config.get('username')
    key=os.environ.get(config['password_env']) if config.get('password_env') else config.get('password')
    track=config.get('track','EdgeAI');event=str(config.get('event','1'))
    if track not in TRACKS:raise ValueError('MQTT track must be exactly Embedded, EdgeAI, or Market')
    if not event or any(c in event for c in '/+#{}\x00'):raise ValueError('Invalid MQTT event')
    if not username or not key or any(c in key for c in '/+#{}\x00'):
        raise ValueError('Provide team MQTT username and the generated MQTT key')
    return dict(host=url.hostname,port=url.port or (443 if url.scheme=='wss' else 80),
                path=url.path or '/mqtt/',tls=url.scheme=='wss',username=username,key=key,
                client_id=config.get('client_id',''),topic=f'/event/{key}/{track}/{event}',track=track,event=event)

def session_for_http(settings):
    session=requests.Session()
    session.headers.update({'Authorization':'Bearer '+settings['password']})
    return session

def get_stats(session,settings):
    response=session.get(settings['base_url']+'/api/v1/stats',
        timeout=(settings['connect_timeout'],settings['read_timeout']),allow_redirects=False)
    if response.status_code==401:
        raise ProtocolError('HTTP stats rejected with status 401 (Unauthorized). Enter the tesa-score WEBSITE LOGIN password alone; the client adds Bearer automatically. Verify that this password can log in to the website for TGR-02. If website login works but stats still returns 401, ask the organizer to check API authentication for your team.')
    if response.status_code!=200:raise ProtocolError('HTTP stats rejected with status '+str(response.status_code))
    return response.json()

def safe_image_name(name):
    if not name or len(name)>240 or Path(name).name!=name or any(c in name for c in '/\\:\x00') or name in {'.','..'}:
        raise ProtocolError('Unsafe or missing X-Image-Name header')
    if Path(name).suffix.lower() not in {'.jpg','.jpeg','.png'}:
        raise ProtocolError('X-Image-Name must have a JPG/JPEG/PNG extension')
    if name.endswith((' ','.')) or Path(name).stem.upper() in {'CON','PRN','AUX','NUL',*[f'COM{i}' for i in range(1,10)],*[f'LPT{i}' for i in range(1,10)]}:
        raise ProtocolError('X-Image-Name is not a portable filename')
    return name

def fetch_image(session,settings,mode):
    # No automatic retry: a GET can consume a test attempt and allocate a new ID.
    response=session.get(settings['base_url']+'/api/v1/image',params={'mode':mode},
        timeout=(settings['connect_timeout'],settings['read_timeout']),stream=True,allow_redirects=False)
    with response:
        if response.status_code!=200:raise ProtocolError('HTTP image rejected with status '+str(response.status_code))
        image_id=response.headers.get('X-Image-ID')
        name=safe_image_name(response.headers.get('X-Image-Name'))
        actual_mode=response.headers.get('X-Mode')
        if not image_id or not image_id.strip():raise ProtocolError('Missing X-Image-ID header; cannot submit')
        if actual_mode not in {'train','test'} or actual_mode!=mode:
            raise ProtocolError('X-Mode does not match the explicitly requested mode')
        content_type=response.headers.get('Content-Type','').split(';',1)[0].lower()
        if content_type not in {'image/jpeg','image/png'}:raise ProtocolError('Expected a raw JPEG/PNG response, not a ZIP')
        blocks=[];size=0
        for block in response.iter_content(1024*1024):
            size+=len(block)
            if size>64*1024*1024:raise ProtocolError('Image response exceeds 64 MiB')
            blocks.append(block)
        if not size:raise ProtocolError('Empty image response')
    return dict(img_id=image_id,image_name=name,mode=actual_mode,content=b''.join(blocks))

def post_prediction(session,settings,payload):
    try:
        response=session.post(settings['base_url']+'/api/v1/submit',json=payload,
            timeout=(settings['connect_timeout'],settings['read_timeout']),allow_redirects=False)
    except requests.RequestException as exc:
        # The server may already have recorded the request. Do not retry blindly.
        return dict(status='unknown_outcome',error=type(exc).__name__,automatic_retry=False)
    report=dict(status='accepted' if response.status_code==200 else 'rejected',status_code=response.status_code)
    if response.status_code==200:
        try:body=response.json()
        except ValueError:return dict(status='invalid_response',status_code=200)
        if body.get('status')!='success':return dict(status='invalid_response',status_code=200)
        if body.get('img_id')!=payload['img_id'] or body.get('image_name')!=payload['predictions']['image_name']:
            return dict(status='invalid_response',status_code=200,error='response_image_identity_mismatch')
        report['server_duration_seconds']=body.get('duration_seconds')
        report['received_at']=body.get('received_at')
    return report

class MQTTPublisher:
    def __init__(self,config):
        import paho.mqtt.client as mqtt
        self.mqtt=mqtt;self.settings=mqtt_settings(config)
        self.ready=threading.Event();self.connected=False;self.connect_failure=False
        self.condition=threading.Condition();self.acks={};self.started=False
        self.client=mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
            client_id=self.settings['client_id'],transport='websockets',protocol=mqtt.MQTTv5,
            reconnect_on_failure=False)
        self.client.username_pw_set(self.settings['username'],self.settings['key'])
        self.client.ws_set_options(path=self.settings['path'])
        if self.settings['tls']:self.client.tls_set_context(ssl.create_default_context())
        self.client.connect_timeout=10
        self.client.on_connect=self._on_connect
        self.client.on_publish=self._on_publish
        self.client.on_disconnect=self._on_disconnect

    def _on_connect(self,client,userdata,flags,reason,properties):
        self.connect_failure=bool(reason.is_failure);self.connected=not self.connect_failure
        self.ready.set()

    def _on_publish(self,client,userdata,mid,reason,properties):
        with self.condition:
            self.acks[mid]=not reason.is_failure
            self.condition.notify_all()

    def _on_disconnect(self,client,userdata,flags,reason,properties):
        with self.condition:
            self.connected=False;self.condition.notify_all()

    def start(self):
        try:
            self.client.connect(self.settings['host'],self.settings['port'],keepalive=30)
            self.client.loop_start();self.started=True
            if not self.ready.wait(15):raise ProtocolError('MQTT CONNACK timed out')
            if self.connect_failure:raise ProtocolError('MQTT login rejected')
        except Exception:
            self.close();raise

    def publish(self,payload):
        content=json.dumps(payload,separators=(',',':'),ensure_ascii=False).encode('utf-8')
        if len(content)>65536:raise ProtocolError('MQTT payload exceeds 64 KiB')
        if not self.connected:raise ProtocolError('MQTT is disconnected')
        info=self.client.publish(self.settings['topic'],content,qos=1,retain=False)
        if info.rc!=self.mqtt.MQTT_ERR_SUCCESS:raise ProtocolError('MQTT publish could not be queued')
        deadline=time.monotonic()+20
        with self.condition:
            while info.mid not in self.acks:
                if not self.connected:raise ProtocolError('MQTT disconnected before PUBACK')
                remaining=deadline-time.monotonic()
                if remaining<=0:raise ProtocolError('MQTT PUBACK timed out')
                self.condition.wait(remaining)
            accepted=self.acks.pop(info.mid)
        if not accepted:raise ProtocolError('MQTT PUBACK rejected the message')
        return dict(status='acknowledged',qos=1,protocol='MQTTv5')

    def close(self):
        try:self.client.disconnect()
        finally:
            if self.started:self.client.loop_stop();self.started=False

def deliver(session,settings,payload,summary,publisher,pool):
    pending={'http':pool.submit(post_prediction,session,settings,payload)}
    if publisher is not None:pending['mqtt']=pool.submit(publisher.publish,summary)
    report={}
    for name,future in pending.items():
        try:report[name]=future.result()
        except Exception as exc:report[name]=dict(status='failed',error=type(exc).__name__)
    if publisher is None:report['mqtt']=dict(status='skipped')
    return report


DEFAULT_CONFIG = {'protocol': 'topgun_v1', 'http': {'base_url': 'https://edgeai-tesa.c333m.site/', 'bearer_token_env': 'DAY3_HTTP_PASSWORD', 'connect_timeout': 10, 'read_timeout': 30}, 'mqtt': {'url': 'wss://tesa-score.c333m.site/mqtt/', 'client_id': 'TGR-02:device-1', 'track': 'EdgeAI', 'event': 'system-testing', 'username_env': 'DAY3_MQTT_USERNAME', 'password_env': 'DAY3_MQTT_KEY'}}


# Pipeline and command line
"""TopGun API v1 client with resident NCNN and independent HTTP/MQTT delivery."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import getpass
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')

def summary(name,objects,latency):
    from infer import CLASSES
    counts=dict.fromkeys(CLASSES,0)
    for obj in objects:counts[obj['class']]+=1
    total=sum(counts.values())
    return dict(image=name,latency_ms=int(latency),counts=counts,
        defect_ratio=(total-counts['good'])/total if total else 0.0)

def make_package(root,output,target):
    """Write only the official repository layout, with no credentials or logs."""
    names=['README.md','requirements.txt','train.py','infer.py','client.py']
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            file=root/name
            if not file.is_file() or file.is_symlink():
                raise ValueError('Missing required submission file: '+name)
            archive.write(file,'team_02_day3/'+name)
        for folder,prefix in [(root/'weights','weights'),(output,'outputs')]:
            for file in sorted(folder.rglob('*')):
                relative=file.relative_to(folder)
                if not file.is_file() or file.is_symlink():continue
                if any(part.startswith('.') or part=='__pycache__' for part in relative.parts):continue
                if prefix=='outputs' and not (relative.as_posix()=='predictions.json' or
                    len(relative.parts)==2 and relative.parts[0] in {'seg_mask','mqtt','vis'}):continue
                archive.write(file,'team_02_day3/'+prefix+'/'+relative.as_posix())


def save_round(folder,received,image,ids,objects,changes,message,payload,delivery):
    from infer import save_outputs
    output=folder/'outputs'
    for sub in ['seg_mask','vis','mqtt']:(output/sub).mkdir(parents=True,exist_ok=True)
    (folder/'input').mkdir(exist_ok=True)
    name=received['image_name']
    (folder/'input'/name).write_bytes(received['content'])
    save_outputs(output,Path(name),image,ids,objects)
    write_json(output/'predictions.json',[payload['predictions']])
    write_json(output/'mqtt'/(Path(name).stem+'.json'),message)
    write_json(folder/'http_request.json',payload)
    write_json(folder/'delivery_report.json',delivery)
    write_json(folder/'postprocess.json',changes)

def aggregate(work,rounds):
    # Retain every request under rounds/. The flat submission view stores the
    # latest result for each image name if the train server repeats an image.
    latest={};stems={}
    for record in rounds:
        name=record['image_name'];stem=Path(name).stem.casefold()
        if stem in stems and stems[stem]!=name:
            raise ProtocolError('Different image names share an output stem; per-round evidence was preserved')
        stems[stem]=name;latest[name]=record
    output=work/'outputs'
    for sub in ['seg_mask','vis','mqtt']:(output/sub).mkdir(parents=True,exist_ok=True)
    predictions=[]
    for name,record in latest.items():
        source=work/record['folder']/'outputs';stem=Path(name).stem
        for sub,ext in [('seg_mask','.png'),('vis','.jpg'),('mqtt','.json')]:
            shutil.copy2(source/sub/(stem+ext),output/sub/(stem+ext))
        predictions.extend(json.loads((source/'predictions.json').read_text(encoding='utf-8')))
    write_json(output/'predictions.json',predictions)
    write_json(work/'results.json',predictions)
    return output

def run(args):
    root=Path(__file__).resolve().parent
    config=json.loads(args.config.read_text(encoding='utf-8')) if args.config else copy.deepcopy(DEFAULT_CONFIG)
    if args.event is not None:config.setdefault('mqtt',{})['event']=args.event
    if args.send and args.mode=='test' and str(config.get('mqtt',{}).get('event',''))=='system-testing':
        raise ValueError('Set --event to the actual competition event announced by the organizer before requesting test images')
    if args.stats:
        settings=http_settings(config.get('http',{}),getpass.getpass('Website login password: ') if args.prompt_http_password or not os.environ.get(config.get('http',{}).get('bearer_token_env','DAY3_HTTP_PASSWORD')) else None)
        with session_for_http(settings) as session:print(json.dumps(get_stats(session,settings),ensure_ascii=False,indent=2))
        return 0
    if args.work is None:raise ValueError('--work is required for a pipeline run')
    if args.count<1:raise ValueError('--count must be positive')
    if args.send and args.input:raise ValueError('Live submissions require an organizer image ID; omit --input')
    if not args.send and not args.input:raise ValueError('Use --input for offline preparation, or --send for the organizer pipeline')
    if args.send and config.get('protocol')!='topgun_v1':raise ValueError('Use the new topgun_v1 config, not the legacy ZIP/multipart adapter')
    settings=None;publisher=None;session=None
    if args.send:
        password_env=config.get('http',{}).get('bearer_token_env','DAY3_HTTP_PASSWORD')
        password=getpass.getpass('Website login password (NOT MQTT key): ') if args.prompt_http_password or not os.environ.get(password_env) else None
        settings=http_settings(config.get('http',{}),password)
        if not args.skip_mqtt:
            broker_config=config.get('mqtt',{})
            username_env=broker_config.get('username_env')
            if username_env and not os.environ.get(username_env):os.environ[username_env]='TGR-02'
            key_env=broker_config.get('password_env')
            if key_env and not os.environ.get(key_env):
                key=getpass.getpass('Generated MQTT key (hidden): ')
                if not key:raise ValueError('Generated MQTT key is required')
                os.environ[key_env]=key
            broker=mqtt_settings(broker_config)
            if settings['password']==broker['key']:
                raise ValueError('HTTP uses the website password; it must not reuse the generated MQTT key')
    work=args.work.resolve()
    if work.exists():raise ValueError('Use a fresh --work directory; prior evidence is preserved')
    if work==root or work.is_relative_to(root/'weights') or (root/'weights').is_relative_to(work):
        raise ValueError('Work must be separate from package root and weights')
    if args.input:
        source=args.input.resolve()
        if work==source or work.is_relative_to(source) or source.is_relative_to(work):raise ValueError('Input and work must be separate')
    work.mkdir(parents=True)
    rounds=[];report=dict(protocol='topgun_v1',live=args.send,mode=args.mode if args.send else 'offline',rounds=rounds)
    try:
        from infer import CoffeeEngine
        from infer import collect_images
        engine=CoffeeEngine(root/'weights');engine.warmup()
        print('Model loaded and warmed before any image request',flush=True)
        if args.send:
            session=session_for_http(settings)
            stats=get_stats(session,settings);report['preflight_stats']=stats
            if args.mode=='test':
                remaining=stats.get('test_mode',{}).get('remaining_attempts')
                if not isinstance(remaining,int) or remaining<args.count:
                    raise ProtocolError('Requested count exceeds the remaining test quota, or quota is unavailable')
            if not args.skip_mqtt:
                publisher=MQTTPublisher(config.get('mqtt',{}));publisher.start()
                print('MQTT ready: track='+publisher.settings['track']+' event='+publisher.settings['event'],flush=True)
            iterator=range(args.count)
        else:iterator=collect_images(args.input.resolve())
        with ThreadPoolExecutor(max_workers=2) as pool:
            # Start the workers before the server begins timing an image.
            list(pool.map(lambda value:value,[0,1]))
            for index,item in enumerate(iterator,1):
                if args.send:received=fetch_image(session,settings,args.mode)
                else:
                    received=dict(img_id=None,image_name=safe_image_name(item.name),mode='offline',content=item.read_bytes())
                folder=work/'rounds'/f'{index:03d}';folder.mkdir(parents=True)
                write_json(folder/'received.json',{k:v for k,v in received.items() if k!='content'})
                try:image,ids,objects,changes,latency=engine.predict_bytes(received['content'])
                except Exception:
                    (folder/'input').mkdir(exist_ok=True)
                    (folder/'input'/received['image_name']).write_bytes(received['content'])
                    raise
                prediction=dict(image_name=received['image_name'],objects=objects)
                payload=dict(img_id=received['img_id'],predictions=prediction)
                message=summary(received['image_name'],objects,latency)
                if args.send:delivery=deliver(session,settings,payload,message,publisher,pool)
                else:delivery=dict(http={'status':'not_sent'},mqtt={'status':'not_sent'})
                # PNG/overlay/ZIP work starts after the timed HTTP submit path.
                save_round(folder,received,image,ids,objects,changes,message,payload,delivery)
                record=dict(folder=folder.relative_to(work).as_posix(),img_id=received['img_id'],
                    image_name=received['image_name'],latency_ms=latency,objects=len(objects),delivery=delivery)
                rounds.append(record)
                print(json.dumps(record,ensure_ascii=False),flush=True)
                write_json(work/'delivery_report.json',report)
                if args.send and (delivery['http']['status']!='accepted' or delivery['mqtt']['status'] not in {'acknowledged','skipped'}):
                    report['stopped_after_delivery_failure']=True
                    break
                del image,ids,objects,received
        output=aggregate(work,rounds)
        if args.send:
            try:report['final_stats']=get_stats(session,settings)
            except Exception as exc:report['final_stats_error']=type(exc).__name__
        # API_DOCS has no ZIP-upload endpoint. Keep the repository ZIP locally.
        make_package(root,output,work/'team_02_Day3.zip')
        report['zip_status']='created_locally_not_uploaded'
        write_json(work/'delivery_report.json',report)
        return int(bool(report.get('stopped_after_delivery_failure')))
    except Exception as exc:
        report['error']=dict(type=type(exc).__name__,message=str(exc) if isinstance(exc,(ValueError,ProtocolError)) else 'See connection settings and local per-round evidence')
        write_json(work/'delivery_report.json',report)
        raise
    finally:
        if publisher is not None:publisher.close()
        if session is not None:session.close()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,help='Optional external settings; public rehearsal defaults are built in')
    parser.add_argument('--event',help='MQTT event announced by the organizer; rehearsal default is system-testing')
    parser.add_argument('--input',type=Path,help='Offline images only; never fabricate a live image ID')
    parser.add_argument('--work',type=Path,help='New working directory')
    parser.add_argument('--send',action='store_true',help='Actually GET, POST and publish to configured services')
    parser.add_argument('--mode',choices=['train','test'],default='train')
    parser.add_argument('--count',type=int,default=1,help='Live images to request; stops after any delivery failure')
    parser.add_argument('--skip-mqtt',action='store_true')
    parser.add_argument('--stats',action='store_true',help='Read HTTP stats without requesting an image')
    parser.add_argument('--prompt-http-password',action='store_true',help='Prompt securely for the WEBSITE password')
    try:return run(parser.parse_args())
    except Exception as exc:
        print('ERROR:',type(exc).__name__,str(exc) if isinstance(exc,(ValueError,ProtocolError)) else 'Check connection settings and delivery_report.json',file=sys.stderr)
        return 1

if __name__=='__main__':raise SystemExit(main())
