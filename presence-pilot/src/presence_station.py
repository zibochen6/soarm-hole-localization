"""Assisted screw inspection on an independent workpiece database and shared camera."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
from threading import Condition, Event, Thread
from time import monotonic
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen
from uuid import uuid4

import cv2
import numpy as np

import presence_model
import presence_samples as samples
import right_inspection as base
import screw_benchmark as bench
import screw_classification as clf
import screw_validation as validation
from inspection_references import ReferenceConflict
from workpiece_scan import WorkpieceStore

sys.path.insert(0,str(samples.PROJECT/'data-collection'))
import shared_camera


def native_frame(after):
    start=monotonic()
    with urlopen(shared_camera.URL+f'?after={after}',timeout=2) as response:
        if response.status==204:
            return None
        seq,w,h=shared_camera.HEADER.unpack(response.read(shared_camera.HEADER.size))
        if (w,h) not in (base.RAW_SIZE,base.UPRIGHT_SIZE):
            raise ValueError('共享相机尺寸不匹配')
        pixels=response.read(w*h*3)
        if len(pixels)!=w*h*3:
            raise ValueError('共享原帧不完整')
    return seq,start,base.upright(np.frombuffer(pixels,np.uint8).reshape(h,w,3))


def png(image):
    ok,data=cv2.imencode('.png',image)
    if not ok:
        raise OSError('孔口图编码失败')
    return data.tobytes()


class Station:
    def __init__(self,root,spec,active,locator):
        self.root,self.spec,self.active,self.locator=root,spec,active,locator
        self.holes={row['id']:row for row in spec['holes']}
        self.required=list(dict.fromkeys(row['physical'] for row in self.holes.values()))
        self.store=WorkpieceStore(root)
        self.model=clf.load(root,active)
        approved=root/'roi-classification/approved.json'
        version=dict(identity=validation.identity(active),model=sha256(approved.read_bytes()).hexdigest()
                     if self.model else None)
        self.profile=sha256(json.dumps(version,sort_keys=True).encode()).hexdigest()
        self.windows={hole:clf.VoteWindow() for hole in self.holes}
        slots=locator.slots
        self.groups={name:group['name'] for group in slots.values() for name in group['slots'] if name}
        self.groups.update(L23=self.groups.get('L09'),L24=self.groups.get('L09'))
        self.condition=Condition()
        self.stop=Event()
        self.latest=None
        self.demand=float('-inf')
        self.epoch=0
        self.serial=0
        self.error='等待相机'
        self.capturing=False
        self.frozen={}

    def invalidate(self):
        self.epoch+=1
        self.latest=None
        for window in self.windows.values():
            window.reset()

    def analyze(self,seq,at,image):
        small=cv2.resize(image,(450,800),interpolation=cv2.INTER_AREA)
        side,points=self.locator.infer(small)
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        positions={p['id']:((p['x']+.5)*image.shape[1]/450-.5,(p['y']+.5)*image.shape[0]/800-.5)
                   for p in points}
        located={p['id']:p for p in points}
        observations={}
        for hole in self.holes:
            center=positions.get(hole)
            identified=center is not None and side==hole[0] and located[hole]['method'] in ('both','plate')
            item=dict(center=center,identified=identified,diameter=None,quality={},reason='请展示该孔和相邻孔',patch=None,score=None)
            if center is not None and side==hole[0]:
                neighbors=[xy for other,xy in positions.items() if self.groups.get(other)==self.groups.get(hole)]
                patch,dia,quality,reason=samples.extract(image,gray,center,neighbors)
                # A single-source estimate stays off the overlay and out of classification.
                if not identified:
                    reason='孔号待核对，请保留相邻孔'
                item.update(diameter=dia,quality=quality,patch=patch,reason=reason)
            observations[hole]=item
        approved=self.model.thresholds if self.model else {}
        eligible=[h for h,i in observations.items() if h in approved and i['patch'] is not None and not i['reason']]
        if eligible:
            for h,score in zip(eligible,self.model.scores([observations[h]['patch'] for h in eligible])):
                observations[h]['score']=float(score)
        return dict(seq=seq,at=at,side=side,small=small,original=image,holes=observations)

    def accept(self,snapshot):
        fresh=monotonic()-snapshot['at']<=clf.MAX_AGE
        work=self.store.current()
        if work and work['profile']!=self.profile:
            work=None
        updates=[]
        for hole,item in snapshot['holes'].items():
            score=item['score']
            vote=clf.decision(score,self.model.thresholds[hole]) if score is not None else 'review'
            state,reason=self.windows[hole].update(snapshot['at'],item['center'],vote,item['reason'],
                    invalid=score is None or not fresh or bool(item['reason']),diameter=item['diameter'])
            item.update(state=state,display_reason=reason or ('该孔尚待分类样本验收' if score is None else '等待稳定证据'))
            if not work or not fresh or not self.windows[hole].fresh or state=='review':
                continue
            physical=self.holes[hole]['physical']
            previous=work['holes'].get(physical,{})
            if previous.get('status') in (state,'conflict'):
                continue
            result='conflict' if previous.get('status') in ('installed','missing') else state
            updates.append((physical,previous.get('event'),result,'model',snapshot['seq'],png(item['patch']),
                            dict(view=hole,score=score,center=item['center'],quality=item['quality'],
                                 model=self.model.digest,observation=state)))
        if updates:
            self.store.record(work['id'],self.profile,updates,reopen_model_conflict=True)
        self.serial+=1
        snapshot['serial']=self.serial
        self.latest=snapshot
        self.error=''
        self.condition.notify_all()

    def run(self):
        seq=-1
        while not self.stop.is_set():
            with self.condition:
                if monotonic()-self.demand>3 and not self.capturing:
                    self.condition.wait(.5)
                    continue
                epoch=self.epoch
            try:
                packet=native_frame(seq)
                if packet and packet[0]!=seq:
                    seq=packet[0]
                    snapshot=self.analyze(*packet)
                    with self.condition:
                        if self.epoch==epoch:
                            self.accept(snapshot)
            except (OSError,HTTPException,ValueError,RuntimeError,cv2.error,sqlite3.Error) as error:
                with self.condition:
                    self.invalidate()
                    self.error=str(error)
                    self.condition.notify_all()
                seq=-1
                self.stop.wait(.4)
            self.stop.wait(.06)

    def fresh_frame(self,after,timeout=3):
        with self.condition:
            self.demand=monotonic()
            self.condition.notify_all()
            def available():
                return self.latest and self.latest['serial']!=after and monotonic()-self.latest['at']<1.4
            if not self.condition.wait_for(available,timeout=timeout):
                raise ValueError(self.error or '等待新相机帧')
            return self.latest

    def state(self):
        with self.condition:
            work=self.store.current()
            return dict(name=self.spec['name'],holes=list(self.holes.values()),work=work,
                        version=self.profile,automatic=list(self.model.thresholds) if self.model else [])

    def freeze_photo(self):
        packet=native_frame(-1)
        if not packet:
            raise ValueError('等待最新相机原帧')
        seq,_,image=packet
        token=uuid4().hex
        with self.condition:
            self.frozen={k:v for k,v in self.frozen.items() if v[0]>monotonic()}
            if len(self.frozen)>=3:
                self.frozen.pop(next(iter(self.frozen)))
            self.frozen[token]=(monotonic()+180,seq,image)
        return dict(token=token,seq=seq,width=image.shape[1],height=image.shape[0])

    def frozen_photo(self,token):
        with self.condition:
            frame=self.frozen.get(token)
            if not frame or frame[0]<monotonic():
                raise ValueError('冻结原帧已过期，请重新取景')
            return frame[1:]

    def save_photo(self,data):
        seq,image=self.frozen_photo(data['token'])
        hole,actual=data['hole'],data['actual']
        if hole not in self.holes or actual not in validation.LABELS:
            raise ValueError('请选择孔号并核实实物状态')
        specimen,batch=data['specimen'],data['batch']
        split=data.get('split','train')
        placement=data.get('placement','')
        if placement and (not isinstance(placement,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',placement)):
            raise ValueError('摆位编号可用字母、数字、短横线和下划线')
        if split not in clf.MINIMUM:
            raise ValueError('请选择训练、校准或独立测试集合')
        if not all(isinstance(v,str) and re.fullmatch(r'[A-Za-z0-9_-]{1,64}',v) for v in (specimen,batch)):
            raise ValueError('工件与批次编号可用字母、数字、短横线和下划线')
        x,y=data['xy']
        if not all(type(v) in (float,int) for v in (x,y)) or not (0<=x<image.shape[1] and 0<=y<image.shape[0]):
            raise ValueError('请在冻结原图上点选孔心')
        stamp=datetime.now(timezone.utc).isoformat()
        key=sha256(image).hexdigest()
        name=key+'.png'
        folder=self.root/'manual'/batch
        index=folder/'manifest.json'
        with validation.lock_records(self.root):
            self.check_batch(specimen,batch,split,hole,actual)
            record=json.loads(index.read_text()) if index.is_file() else dict(
                id=batch,specimen=specimen,batch=batch,split=split,states={},items=[],frames=[])
            if record['specimen']!=specimen or record.get('split','train')!=split or record['states'].get(hole,actual)!=actual:
                raise ValueError('批次内的实物或螺丝状态已变化，请更换批次编号')
            record['states'][hole]=actual
            frame=next((r for r in record['frames'] if r['file']==name),None)
            if frame is None:
                dest=folder/'images'/name
                dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists():
                    temp=dest.with_name('.'+uuid4().hex+'.png')
                    try:
                        base.write_image(temp,image)
                        temp.replace(dest)
                    finally:
                        temp.unlink(missing_ok=True)
                record['items'].append(dict(file=name,width=image.shape[1],height=image.shape[0],seq=seq,timestamp=stamp))
                frame=dict(number=len(record['items']),file=name,width=image.shape[1],height=image.shape[0],
                           side=hole[0],groups=[dict(points=[])])
                record['frames'].append(frame)
            if frame['side']!=hole[0]:
                raise ValueError('同一张冻结图被指派给不同检查面，请核对孔号')
            points=frame['groups'][0]['points']
            point=dict(id=hole,xy=[round(x,2),round(y,2)],visibility=2,source='station-manual',
                       physical_state=actual,readable=False if data.get('blocked') else None)
            if placement:
                point['placement']=placement
            old=next((p for p in points if p['id']==hole),None)
            if old and old!=point:
                raise ValueError('这张原图的此孔已保存，重新取景可追加样本')
            if old is None:
                points.append(point)
            base.write_json(index,record)
        return dict(batch=batch,number=frame['number'],hole=hole)

    def check_batch(self,specimen,batch,split,hole,actual):
        paths=list((self.root/'manual').glob('*/manifest.json'))
        paths.extend((self.root/'roi-classification/captures').glob('*/capture.json'))
        for path in paths:
            if path.parent.name.startswith('.'):
                continue
            record=json.loads(path.read_text())
            same_batch=record['batch']==batch
            if record.get('split','train')!=split and (same_batch or record['specimen']==specimen):
                raise ValueError('同一工件或批次不能跨训练、校准与测试集合')
            truth=record.get('physical_truth',record.get('states',{}))
            if same_batch and (record['specimen']!=specimen or truth.get(hole,actual)!=actual):
                raise ValueError('批次内的实物或螺丝状态已变化，请更换批次编号')

    def act(self,data):
        with self.condition:
            work=self.store.current()
            previous=work['id'] if work else None
            if data.get('piece')!=previous:
                raise ReferenceConflict('工件已切换，请刷新')
            action=data['action']
            if action=='start':
                result=self.store.start(previous,self.profile,self.required)
                self.invalidate()
                return result
            if not work or work['profile']!=self.profile or data['hole'] not in self.holes:
                raise ValueError('请先开始当前版本的试检并选择孔位')
            hole=data['hole']
            physical=self.holes[hole]['physical']
            decision=work['holes'].get(physical,{})
            if data.get('event')!=decision.get('event'):
                raise ReferenceConflict('此孔的判定已更新，请重新查看')
            if action=='rescan':
                self.store.record(previous,self.profile,[(physical,decision.get('event'),'pending','recheck',None,None,
                                                          dict(action='guided-rescan',view=hole))])
                self.invalidate()
            elif action=='physical':
                operator=data.get('operator','').strip()
                state=data.get('state')
                if not operator or len(operator)>64 or state not in validation.LABELS:
                    raise ValueError('请填写复核人及实物检查结果')
                if decision.get('status') in ('installed','missing') and decision['status']!=state:
                    raise ReferenceConflict('已有相反判定，请先发起单孔复检')
                if decision.get('status')==state:
                    return work
                self.store.record(previous,self.profile,[(physical,decision.get('event'),state,'operator',None,None,
                                      dict(operator=operator,view=hole,inspection='physical'))])
                self.invalidate()
            else:
                raise ValueError('未知工件操作')
            return self.store.current()

    def report(self,piece):
        if not self.store.path.is_file():
            raise ValueError('尚未开始工件')
        with closing(sqlite3.connect(self.store.path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
            db.row_factory=sqlite3.Row
            db.execute('BEGIN')
            header=db.execute('SELECT w.*,r.required FROM workpieces w JOIN piece_recipes r ON w.id=r.piece '
                              'WHERE w.id=?',(piece,)).fetchone()
            if not header:
                raise ValueError('没有该工件')
            events=[]
            for row in db.execute('SELECT d.id,d.hole,d.status,d.source,d.frame,d.at,o.metadata '
                                  'FROM decisions d LEFT JOIN observation_details o ON o.decision=d.id '
                                  'WHERE d.piece=? ORDER BY d.id',(piece,)):
                event=dict(row)
                event['metadata']=json.loads(event['metadata']) if event['metadata'] else {}
                events.append(event)
            rescans=[dict(hole=e['hole'],at=e['at'],event=e['id']) for e in events if e['source']=='recheck']
        required=json.loads(header['required'])
        last={e['hole']:e for e in events}
        final=[last.get(h,dict(hole=h,status='pending',source=None)) for h in required]
        passed=all(e['status']=='installed' for e in final)
        end=max(e['at'] for e in final) if passed else header['closed_at']
        initial={}
        for e in events:
            if e['source']!='model':
                break
            initial[e['hole']]=e['status']
        return dict(piece=piece,profile=header['profile'],opened_at=header['opened_at'],passed=passed,
                    seconds=(datetime.fromisoformat(end)-datetime.fromisoformat(header['opened_at'])).total_seconds() if end else None,
                    first_view_camera_installed=sum(v=='installed' for v in initial.values()),
                    required=len(required),rescans=len(rescans),
                    physical_checks=len({e['hole'] for e in events if e['source']=='operator'}),holes=final,history=events,
                    guidance=rescans)

    def capture(self,data):
        args=bench.sample_request(dict(data,command='capture',condition=data.get('condition','baseline')))
        targets=dict(h.split(':') for h in args.hole)
        if not targets.keys()<=self.holes.keys():
            raise ValueError('请选择试检清单内的孔')
        actual=data.get('actual')
        if len(targets)!=1 or actual not in validation.LABELS or next(iter(targets.values())) not in ('blocked',actual):
            raise ValueError('请核实并记录该孔的实物状态')
        folder=self.root/'roi-classification/captures'
        folder.mkdir(parents=True,exist_ok=True)
        staging=folder/('.'+uuid4().hex)
        staging.mkdir()
        with self.condition:
            if self.capturing:
                staging.rmdir()
                raise ReferenceConflict('正在采集另一个摆位')
            self.capturing=True
        try:
            samples_at,hashes,records=[],[],[]
            last=self.serial
            deadline=monotonic()+14
            while len(records)<5 and monotonic()<deadline:
                try:
                    frame=self.fresh_frame(last,timeout=min(3,max(.05,deadline-monotonic())))
                except ValueError:
                    continue
                last=frame['serial']
                at=frame['at']
                if samples_at and at-samples_at[-1]<.25:
                    continue
                original=frame['original']
                fingerprint=sha256(original.tobytes()).hexdigest()
                if fingerprint in hashes:
                    continue
                samples_at.append(at)
                hashes.append(fingerprint)
                seq=frame['seq']
                name=f'frame-{seq}.png'
                base.write_image(staging/name,original)
                holes={}
                for h in targets:
                    item=frame['holes'][h]
                    file=None
                    if item['patch'] is not None:
                        file=f'{h}-{seq}.png'
                        base.write_image(staging/file,item['patch'])
                    holes[h]=dict(center=item['center'],diameter=item['diameter'],quality=item['quality'],
                                  image=file,reason=item['reason'],reference='review')
                records.append(dict(at=at-samples_at[0],seq=seq,original=name,holes=holes))
            if len(records)!=5:
                raise ValueError('采集未取得五张不同新帧')
            record=dict(schema=clf.SCHEMA,identity=validation.identity(self.active),specimen=args.specimen,
                        batch=args.batch,placement=args.placement,split=args.split,condition=args.condition,
                        face=args.face,labels=targets,physical_truth={next(iter(targets)):actual},
                        frames=hashes,records=records)
            final=folder/staging.name[1:]
            with validation.lock_records(self.root):
                self.check_batch(args.specimen,args.batch,args.split,next(iter(targets)),actual)
                for path in folder.glob('*/capture.json'):
                    old=json.loads(path.read_text())
                    if old['identity']!=record['identity']:
                        continue
                    overlap=targets.keys()&old['labels'].keys()
                    if (set(hashes)&set(old['frames']) or (old['split']!=args.split and
                        (old['specimen']==args.specimen or old['batch']==args.batch or old['placement']==args.placement))
                        or (old['placement']==args.placement and any(old['labels'][h]==targets[h] for h in overlap))):
                        raise ValueError('同一实物或批次跨集合，或重复采集了同一摆位')
                base.write_json(staging/'capture.json',record)
                staging.rename(final)
            return bench.capture_summary(final,record)
        finally:
            shutil.rmtree(staging,ignore_errors=True)
            with self.condition:
                self.capturing=False


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*_):
        pass

    def send(self,data,mime='application/json',status=200,headers=None):
        if mime=='application/json':
            data=json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
        self.send_response(status)
        for key,value in (headers or {}).items():
            self.send_header(key,value)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):
            pass

    def do_GET(self):
        url=urlsplit(self.path)
        p={k:v[-1] for k,v in parse_qs(url.query).items()}
        s=self.server.station
        try:
            if url.path=='/':
                return self.send((samples.PROJECT/'data-collection/presence-station.html').read_bytes(),'text/html; charset=utf-8')
            if url.path=='/api/state':
                return self.send(s.state())
            if url.path=='/api/report':
                return self.send(s.report(int(p['piece'])),headers={'Content-Disposition':'attachment; filename="workpiece-report.json"'})
            if url.path=='/guide' and p.get('hole') in s.holes:
                return self.send((samples.PROJECT/'data-collection/presence-guides'/(p['hole']+'.jpg')).read_bytes(),'image/jpeg')
            if url.path=='/frame':
                frame=s.fresh_frame(int(p.get('after',-1)))
                rows={h:dict(center=i['center'] if i.get('identified') else None,reason=i['display_reason'],
                             readable=not bool(i['reason']),state=i['state'])
                      for h,i in frame['holes'].items()}
                ok,jpeg=cv2.imencode('.jpg',frame['small'],[cv2.IMWRITE_JPEG_QUALITY,86])
                if not ok:
                    raise ValueError('预览编码失败')
                info=dict(serial=frame['serial'],seq=frame['seq'],side=frame['side'],holes=rows,
                          width=frame['original'].shape[1],height=frame['original'].shape[0])
                return self.send(jpeg.tobytes(),'image/jpeg',headers={'X-Presence':json.dumps(info,ensure_ascii=True)})
            if url.path=='/photo':
                _,image=s.frozen_photo(p['token'])
                ok,jpeg=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,94])
                if not ok:
                    raise ValueError('相机原图编码失败')
                return self.send(jpeg.tobytes(),'image/jpeg')
            if url.path=='/api/evidence':
                piece,event=int(p['piece']),int(p['event'])
                with closing(sqlite3.connect(s.store.path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
                    row=db.execute('SELECT image FROM decisions WHERE piece=? AND id=?',(piece,event)).fetchone()
                if row and row[0]:
                    return self.send(row[0],'image/png')
            return self.send(dict(error='没有该记录'),status=404)
        except (OSError,ValueError,KeyError,sqlite3.Error) as error:
            return self.send(dict(error=str(error)),status=503 if url.path=='/frame' else 400)

    def do_POST(self):
        try:
            if (self.headers.get_content_type()!='application/json'
                    or self.headers.get('Origin') not in (None,'http://'+self.headers.get('Host',''))):
                raise ValueError('请从本机试检页面提交')
            length=int(self.headers.get('Content-Length',0))
            if not 0<length<=8192:
                raise ValueError('请求大小无效')
            data=json.loads(self.rfile.read(length))
            if self.path=='/api/action':
                return self.send(self.server.station.act(data))
            if self.path=='/api/capture':
                return self.send(self.server.station.capture(data))
            if self.path=='/api/freeze-photo':
                return self.send(self.server.station.freeze_photo())
            if self.path=='/api/save-photo':
                return self.send(self.server.station.save_photo(data))
            return self.send(dict(error='未知操作'),status=404)
        except ReferenceConflict as error:
            return self.send(dict(error=str(error)),status=409)
        except (OSError,ValueError,KeyError,TypeError,sqlite3.Error) as error:
            return self.send(dict(error=str(error)),status=400)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--recipe',type=Path,default=presence_model.RECIPE)
    parser.add_argument('--port',type=int,default=18776)
    args=parser.parse_args()
    sys.path.insert(0,str(presence_model.PILOT))
    from live_predict import HolePilot
    cv2.setNumThreads(2)
    pilot=HolePilot()
    if os.getenv('SOARM_POSE_WEIGHTS') or os.getenv('SOARM_POSE_SCHEMA'):
        from ultralytics import YOLO
        pilot.pose=YOLO(os.environ.get('SOARM_POSE_WEIGHTS',presence_model.PILOT/'runs/groups/weights/best.pt'))
        pilot.slots=presence_model.slot_map(Path(os.environ.get('SOARM_POSE_SCHEMA',presence_model.PILOT/'schema.json')))
        if any(pilot.pose.names.get(int(i))!=group['name'] for i,group in pilot.slots.items()):
            raise ValueError('权重内的类别与提供的孔槽清单不匹配')
    spec,active=presence_model.configuration(args.recipe)
    station=Station(args.data,spec,active,pilot)
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:
        server.station=station
        worker=Thread(target=station.run,daemon=True)
        worker.start()
        print(f'SOARM 装配试检 http://127.0.0.1:{server.server_port}/',flush=True)
        try:
            server.serve_forever()
        finally:
            station.stop.set()
            worker.join(timeout=4)


if __name__=='__main__':
    main()
