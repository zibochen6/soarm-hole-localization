"""Build a per-hole held-out report and link predictions to their recorded originals."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile

import cv2
import numpy as np

from binary_dataset import CODES, FOCUS, HOLES, REGRESSION, file_hash, load, write
from binary_evaluation import score_onnx
from binary_trial import BinaryTrial


def report_legacy(folder, database):
    checks = json.loads((folder/'held-out.json').read_text())
    model = json.loads((folder/'model.json').read_text())
    with ZipFile(folder/'dataset.zip') as archive:
        rows = json.loads(archive.read('manifest.json'))['samples']
        unclear = [r for r in rows if r['label']=='unclear']
        patches = [cv2.imdecode(np.frombuffer(archive.read('crops/'+r['file']),np.uint8),1) for r in unclear]
    if patches:
        trial = BinaryTrial(folder)
        for r,p in zip(unclear,trial.probabilities(patches,[r['hole'] for r in unclear])):
            r['guess'] = model['classes'][int(np.argmax(p))]
    cutoff = max(r['created'] for r in rows)
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True) as db:
        db.row_factory = sqlite3.Row
        misses = list(map(dict,db.execute("""
          SELECT id,hole,seq,truth,reason FROM collection_shots
          WHERE hole='L22' AND created<=? AND x IS NULL AND reason='V8 没有圈到目标孔'
          ORDER BY created""",(cutoff,))))
    (folder/'locator-replay.json').write_text(json.dumps(misses,ensure_ascii=False,indent=2))
    names={'installed':'有螺丝','missing':'没螺丝'}
    def link(ident,title):
        return f'<a target="_blank" href="http://127.0.0.1:18775/collect-photo/{ident}/original">{escape(title)}</a>'
    def rate(wrong,total):
        return f'{wrong} / {total}' if total else '未测'
    by_hole = defaultdict(list)
    for row in checks:
        by_hole[row['hole']].append(row)
    totals = []
    blocks = []
    for hole, items in sorted(by_hole.items()):
        record = {'hole':hole,'fold':items[0]['fold']}
        errors = []
        for label in names:
            selected = [r for r in items if r['truth']==label]
            bad = [r for r in selected if r['predicted']!=label]
            record[label+'_total'] = len(selected)
            record[label+'_wrong'] = len(bad) if selected else None
            errors.extend(bad)
        record['review'] = sum(r['review'] for r in items)
        totals.append(record)
        links = ' '.join(link(r['id'],f"{names[r['truth']]}→{names[r['predicted']]} {i+1}") for i,r in enumerate(errors))
        blocks.append(f'<tr><th>{hole}</th><td>{rate(record["missing_wrong"],record["missing_total"])}</td>'
                      f'<td>{rate(record["installed_wrong"],record["installed_total"])}</td><td>{record["review"]} / {len(items)}</td>'
                      f'<td>{("<details><summary>查看 "+str(len(errors))+" 张</summary>"+links+"</details>") if errors else "—"}</td></tr>')
    with (folder/'per-hole.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(totals[0]))
        writer.writeheader()
        for r in totals:
            writer.writerow({k:('未测' if v is None else v) for k,v in r.items()})
    miss_rows = ' '.join(link(r['id'],f"{names[r['truth']]} · 帧 {r['seq']}") for r in misses)
    unclear_rows = ' '.join(link(r['id'],f"{r['hole']} · {names[r['guess']]} · 建议复看") for r in unclear)
    html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
            '<title>53 孔二分类 · 逐孔留出成绩</title><style>body{font:16px/1.5 system-ui;color:#20362e;max-width:1100px;margin:24px auto;padding:0 14px}table{border-collapse:collapse;width:100%}td,th{padding:6px;border-bottom:1px solid #ddd;text-align:left}a{color:#185748;display:inline-block;margin-right:8px}summary{cursor:pointer}</style>',
            '<h1>53 孔二分类 · 逐孔留出成绩</h1>',
            f'<p>三轮按孔留出，共 {len(checks)} 张。每张均由训练时没见过该孔的模型预测。数字为错判张数 / 该状态测试张数。</p>',
            '<p>建议复看包含低于 80% 或孔口质量有提示的照片，这些照片的二分类错误仍计入分子。独立换摆位实测待完成。</p>',
            '<table><thead><tr><th>孔号</th><th>空孔误判有螺丝</th><th>有螺丝误判空孔</th><th>建议复看</th><th>错例原图</th></tr></thead><tbody>',
            *blocks,'</tbody></table><h2>L22 漏定位原图</h2>',
            f'<p>回放采用拍摄当时的 V8 定位记录，共 {len(misses)} 张待看，其中 {sum(r["truth"]=="missing" for r in misses)} 张为空孔。它们没有可分类的裁图，单列于此。</p>',
            miss_rows,'<h2>看不清样本回放</h2>',unclear_rows,'</html>']
    (folder/'index.html').write_text('\n'.join(html))


def csv_rows(path, rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def archived_frames(folder, archive, database):
    snapshots = json.loads((folder/'model.json').read_text())['snapshots']
    rows, patches, _, _ = load([archive])
    old_checks = {r['id']:r for r in json.loads((archive/'held-out.json').read_text())}
    models = {'A0':BinaryTrial(folder/'baseline'), 'A':BinaryTrial(folder/('control-A' if (folder/'control-A').exists() else 'shared')), 'B':BinaryTrial(folder)}
    ids = [i for i,r in enumerate(rows) if r['hole'] in (*FOCUS,*REGRESSION) and r['id'] in old_checks]
    results = {k:score_onnx(m,rows,patches,ids) for k,m in models.items()}
    sample, by_hole = [], defaultdict(list)
    for j,i in enumerate(ids):
        r=rows[i]
        info=dict(id=r['id'],hole=r['hole'],truth=r['truth'],round_id=r['round_id'],frame=r['seq'],
                  pixel_sha=r['pixel_sha'], center=[r.get('x'),r.get('y')],old_oof=old_checks[r['id']])
        for name in models:
            e=results[name][j]
            info[name]=dict(probabilities=e['probabilities'], prediction=e['state'],reason=e['reason'],
                            review=bool(e['reason']) or e['confidence']<models[name].config['review_below'])
        by_hole[r['hole']].append(info)
    field=defaultdict(list)
    for path in sorted(archive.glob('field-check*/*.json')):
        saved=json.loads(path.read_text())
        for h in (*FOCUS,*REGRESSION):
            if h[0]!=saved['side']:
                continue
            field[h].append(dict(frame=saved['seq'],expected=saved['expected'].get(h), recorded=saved['holes'].get(h),
                                 observed_at=saved['stamp'],source=str(path.resolve())))
    out=folder/'diagnostics'
    out.mkdir(exist_ok=True)
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        db.row_factory=sqlite3.Row
        for h in (*FOCUS,*REGRESSION):
            items=by_hole[h]
            def priority(r):
                old=r['old_oof']
                return (old['predicted']==r['truth'],old['review'] if old['predicted']!=r['truth'] else not old['review'])
            examples=sorted(items,key=priority)[:2]
            if h in FOCUS:
                for before,after in [(True,False),(False,True),(True,True)]:
                    example=next((r for r in items if (r['A0']['prediction']!=r['truth'])==before
                                  and (r['B']['prediction']!=r['truth'])==after), None)
                    if example and example not in examples:
                        examples.append(example)
            miss=db.execute("SELECT id,seq,truth,pixel_sha FROM collection_shots WHERE hole=? AND x IS NULL ORDER BY created LIMIT 1",(h,)).fetchone()
            if miss:
                examples=examples+[dict(id=miss['id'],hole=h,frame=miss['seq'],truth=miss['truth'],pixel_sha=miss['pixel_sha'],
                                        center=[None,None],failure='历史漏定位，未产生分类分数')]
            for item in examples:
                data=db.execute('SELECT original,crop,sha FROM collection_shots WHERE id=?',(item['id'],)).fetchone()
                if data is None:
                    raise ValueError('找不到归档原帧 '+item['id'])
                raw=data['original']
                if sha256(raw).hexdigest()!=data['sha']:
                    raise ValueError('归档原帧字节哈希不一致')
                image=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
                if sha256(image).hexdigest()!=item['pixel_sha']:
                    raise ValueError('归档原帧像素哈希不一致')
                item['original']='diagnostics/'+item['pixel_sha']+'.png'
                item['original_sha256']=data['sha']
                if not (folder/item['original']).exists():
                    (folder/item['original']).write_bytes(raw)
                if data['crop']:
                    item['crop']='diagnostics/'+item['id']+'-crop.png'
                    (folder/item['crop']).write_bytes(data['crop'])
                sample.append(item)
    overlapping=file_hash(archive/'dataset.zip') in {s['sha256'] for s in snapshots}
    write(out/'historical-replay.json', dict(overlaps_training=overlapping,
          scope='同裁图模型回放；历史逐孔留出与独立摆位盲测分开计数', field=field,examples=sample,frames=by_hole))
    summary=[]
    for h in (*FOCUS,*REGRESSION):
        items=by_hole[h]
        saved=field[h]
        record=dict(hole=h,missing=sum(r['truth']=='missing' for r in items),installed=sum(r['truth']=='installed' for r in items),
                    old_oof_wrong=sum(r['truth']!=r['old_oof']['predicted'] for r in items),
                    field_exposures=len(saved),field_unlocated=sum(r['recorded'] is None for r in saved),
                    field_review=sum(bool(r['recorded'] and r['recorded']['review']) for r in saved),
                    field_raw_wrong=sum(bool(r['recorded'] and r['expected']!=r['recorded']['state']) for r in saved),
                    field_wrong_vetoed=sum(bool(r['recorded'] and r['recorded']['review'] and r['expected']!=r['recorded']['state']) for r in saved))
        for k in models:
            record[k+'_raw_wrong']=sum(r[k]['prediction']!=r['truth'] for r in items)
            record[k+'_review']=sum(r[k]['review'] for r in items)
            record[k+'_wrong_accepted']=sum(not r[k]['review'] and r[k]['prediction']!=r['truth'] for r in items)
        summary.append(record)
    csv_rows(folder/'archive-comparison.csv',summary)
    return summary,sample


def report(folder, database=None, archive=None):
    if not (folder/'comparison.json').is_file():
        if database is None:
            raise ValueError('历史报表需要原始采样数据库')
        return report_legacy(folder,database)
    decisions=json.loads((folder/'adoption.json').read_text())
    cov=json.loads((folder/'coverage.json').read_text())
    compared=json.loads((folder/'comparison.json').read_text())
    freeze=json.loads((folder/'freeze.json').read_text())
    config=json.loads((folder/'model.json').read_text())
    held=json.loads((folder/'held-out.json').read_text())
    cv=compared['cv_at_080']
    records=[]
    for h in HOLES:
        flags=Counter(r['truth'] for r in held if r['hole']==h)
        record=dict(hole=h,focus=h in FOCUS,adoption=decisions[h],eligible=h in config['eligible_residual_holes'],
                    residual_selected=h in config['residual_holes'],held_missing=flags['missing'],held_installed=flags['installed'])
        for stage, counts in cov[h].items():
            record.update({stage+'_'+condition:value for condition,value in counts.items()})
        records.append(record)
    csv_rows(folder/'per-hole.csv',records)
    summaries, examples=(archived_frames(folder,archive,database) if archive is not None and database is not None else ([],[]))
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>53 孔分类回放</title>',
          '<style>body{font:16px/1.55 system-ui;color:#1d3430;max-width:1100px;margin:32px auto;padding:0 16px}table{border-collapse:collapse}td,th{border-bottom:1px solid #ccc;padding:5px 14px}a{color:#195f79}</style>',
          '<h1>53 孔分类回放</h1>',f'<p>候选状态 {escape(freeze["status"])}。同孔独立轮次三折得到 {len(held)} 张验证记录。阈值 {config["review_below"]:.2f}。</p>',
          '<p><a href="per-hole.csv">53 孔采集与采用名单</a> · <a href="comparison.json">同折网络与校准结果</a> · <a href="opencv-parity.json">ONNX 对照</a></p>']
    if summaries:
        html+=['<h2>重点孔与历史回归</h2><p>旧折错判是按孔留出的历史成绩。A0、A、B 是对同一批归档裁图的重算；这些裁图与本轮训练有重叠。现场五帧属于同一次摆位。空白定位与复看均保留。</p>',
               '<table><tr><th>孔号</th><th>空 / 装</th><th>旧折错判</th><th>A0 / A / B 错判</th><th>现场漏定位 / 原始错判 / 复看</th><th>归档原帧</th></tr>']
        for r in summaries:
            h=r['hole']
            links=' · '.join(f'<a href="{item["original"]}">{escape(str(item["frame"]))}</a>' for item in examples if item['hole']==h)
            html.append(f'<tr><td>{h}</td><td>{r["missing"]} / {r["installed"]}</td><td>{r["old_oof_wrong"]}</td>'
                        f'<td>{r["A0_raw_wrong"]} / {r["A_raw_wrong"]} / {r["B_raw_wrong"]}</td><td>{r["field_unlocated"]} / {r["field_raw_wrong"]} / {r["field_review"]}</td><td>{links}</td></tr>')
        html+=['</table><p><a href="archive-comparison.csv">八孔对照表</a> · <a href="diagnostics/historical-replay.json">逐帧概率、复看原因、真值、原帧与孔心</a></p>']
    provenance = config.get('training_environment') or {}
    if provenance.get('platform') == 'Jetson':
        html.insert(3, '<p>训练设备为 '+escape(str(provenance['board']))+'，计算设备 '+escape(str(provenance['device']))+'。</p>')
    elif (folder/'historical-provenance.json').exists():
        html.insert(3, '<p><strong>Mac 历史实验。</strong> 此页保留纠正前的归档对照。Jetson 训练及独立实物验收另行记录。</p>')
    for h in FOCUS:
        if cv:
            html.append(f'<details><summary>{h} 开发集各网络稳定结论</summary><pre>{escape(json.dumps({k:m[h] for k,m in cv.items()},indent=2))}</pre></details>')
    html.append('</html>')
    (folder/'index.html').write_text('\n'.join(html))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('database',nargs='?',type=Path)
    p.add_argument('--archive',type=Path)
    args=p.parse_args()
    if args.archive and not args.database:
        p.error('--archive 需要原始采样数据库')
    report(args.folder,args.database,args.archive)
