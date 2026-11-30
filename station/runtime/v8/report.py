"""Generate the project report and the locally served score sheet from the measured artifacts."""
from pathlib import Path
from html import escape
import json
from publish import HERE,VARIANTS,load,save
from gate_report import classes, run, targets
def pct(x):return '—' if x is None else f'{100*x:.1f}%'
def rate(n,d):return f'{n:,}/{d:,}（{n/d:.1%}）' if d else '待测'
def lines_table(headers,rows):
    return ['| '+' | '.join(headers)+' |','|'+'---|'*len(headers),*['| '+' | '.join(str(x) for x in row)+' |' for row in rows],'']
def render(lines):
    h=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SOARM 难例验收成绩</title><style>body{max-width:1120px;margin:24px auto;padding:0 16px;color:#193330;background:#f7faf8;font:16px/1.55 system-ui}h1{font-size:1.65rem}h2{margin-top:1.6em;font-size:1.18rem}table{border-collapse:collapse;display:block;overflow:auto}th,td{border-bottom:1px solid #cbd9d2;padding:7px 10px;white-space:nowrap;text-align:left}th{color:#20463f}a{color:#176259}</style><nav><a href="/">同帧对照</a> · <a href="/capture">独立采集</a></nav>'];inside=False
    for line in lines:
        if line.startswith('|'):
            if line.startswith('|---'):continue
            if not inside:h.append('<table>');tag='th';inside=True
            else:tag='td'
            h.append('<tr>'+''.join('<'+tag+'>'+escape(x.strip())+'</'+tag+'>' for x in line.strip('|').split('|'))+'</tr>')
        else:
            if inside:h.append('</table>');inside=False
            if line.startswith('# '):h.append('<h1>'+escape(line[2:])+'</h1>')
            elif line.startswith('## '):h.append('<h2>'+escape(line[3:])+'</h2>')
            elif line:h.append('<p>'+escape(line)+'</p>')
    if inside:h.append('</table>')
    return ''.join(h)+'</html>'
def main():
    gates=run();stats=gates['variants'];hard=load(HERE/'metrics/hard-scores.json')
    names={'baseline':'当前 18781','rules':'仅改规则','weights':'仅换权重','both':'新权重与规则'}
    report=['# SOARM 左右面难例验收','']
    freeze=HERE/'frozen.json'
    if freeze.is_file():
        f=load(freeze)
        selection=load(HERE/'selection.json')
        report+=['Jetson 首段在第 19 轮早停。恢复较早检查点的优化器后验证指标异常，该次试验单列存档。正式续训从第 19 轮的权重重建 AdamW，接续当时的学习率，再训练 21 轮。','',
                 '用原 34 张验证图及左右验证录像各 12 张等时距原图，按三个集合等权的逐孔 F1 选权重。选中 '+f['checkpoint']+'，验证 F1 为 '+pct(selection['selected']['macro_f1'])+'。权重 SHA-256 为 '+f['weights']+'。','']
    report+=['每次命中要求孔号一致，且孔心在 450×800 坐标上距复核中心不超过 5 像素。53 个有效孔号为 L01–L26 和 R01–R27。所有表格保留原分母。','',
        '## 370 张已用于开发的难例','',
        '原图来自 10 个姿态、11 段录像。原图与截图为同一摆位，两者的相机帧号分别记录在对照页。以各姿态的人工读图孔心作参考，将标注配准到每一帧，检查逐孔放大图，在 42 帧中逐项修正了 156 条标注。共 9,820 个孔次，9,412 个可见、68 个被遮挡、340 个难以确认。训练使用 28 张整图、80 张带相邻部件的裁剪和 10 张背景裁剪，混入 205 张旧训练图。此表衡量已知现场问题的复现和修复。','']
    rows=[]
    for v in VARIANTS:
        if v not in hard:continue
        s=hard[v]
        def val(stage):
            m=s.get(stage,{}).get('all',{})
            return rate(m.get('hits',0),m.get('visible',0))
        m=s['full']['all']
        rows.append([names[v],val('quick'),val('full'),val('shown'),pct(m['precision']),m.get('fp_wrong',0),
                     str(m.get('fp_occluded',0))+'/'+str(m.get('occluded',0)),m['p90']])
    report+=lines_table(['组合','首次命中','复检命中','页面回放命中','复检精确率','复检错号','复检遮挡误报','复检误差 P90（px）'],rows)
    for n,case in [('L15',4),('R12',5)]:
        z=gates['diagnostic_targets'][n]
        report+=['图 '+str(case)+' 的 '+n+' 首次定位。'+'，'.join(names[v]+' '+rate(*z[v]['quick']) for v in VARIANTS if v in z)+'。','']
    if 'both' in hard:
        rows=[]
        for case in range(1,11):
            key='case-'+str(case)
            old=hard['baseline']['full'][key]
            new=hard['both']['full'][key]
            shown=hard['both'].get('shown',{}).get(key,{})
            rows.append([str(case), rate(old.get('hits',0),old['visible']), rate(new.get('hits',0),new['visible']),
                         rate(shown.get('hits',0),shown.get('visible',0)),new.get('fp_wrong',0),new['p90']])
        report+=lines_table(['截图姿态','原版复检','新版复检','新版页面','新版复检错号','新版复检误差 P90（px）'],rows)
        reg=gates['hard_regressions']
        wr=[r for r in reg['occluded'] if r['stage']=='full']
        if wr:
            dominant=wr[0]
            shown=sum(r['count'] for r in reg['occluded'] if r['stage']=='shown' and r['case']==dominant['case'] and r['hole']==dominant['hole'])
            report+=['遮挡误报集中在图 '+str(dominant['case'])+' 的 '+dominant['hole']+'。该孔已被遮住，新版复检仍输出 '+str(dominant['count'])+' 帧，页面实际画出 '+str(shown)+' 帧。','']
    report+=['## 原 51 张与 1,069 帧回归','']
    rows=[]
    for v in VARIANTS:
        if v not in stats:continue
        st=stats[v];p=st['photos'];q=p['refined']['common'];arc=st['archive']
        rows.append([names[v],p['first']['common']['tp'],q['tp'],q['wrong_id'],str(q['occluded_fp'])+'/228',str(q['out_of_frame_fp'])+'/54',str(p['refined']['L25']['tp'])+'/10',str(p['refined']['L26']['tp'])+'/26',rate(arc['hits'],arc['visible'])])
    report+=lines_table(['组合','首次 / 1017','复检 / 1017','错号','遮挡误报','出画误报','L25','L26','历史视频页面命中'],rows)
    if 'both' in stats:
        sides=stats['both']['paired_photos'];gained=sides['gained'];lost=sides['lost']
        named=sorted(lost,key=lambda n:(-len(lost[n]),n))
        report+=['逐帧对齐 51 张照片，新版复检找回 '+str(sum(map(len,gained.values())))+' 个原版漏掉的孔次，同时失去 '+str(sum(map(len,lost.values())))+' 个原先命中的孔次。退步次数最多的孔号为 '+'、'.join(n+'（'+str(len(lost[n]))+' 次）' for n in named[:5])+'。对照页选择“51 张回归图”“原图复检”“含退步孔”即可逐帧查看。','']
    report+=['回归门槛为首次 ≥809，复检 ≥940，错号 ≤6，遮挡误报 ≤9，出画误报 0。L25 至少 9/10，L26 至少 25/26。原项目发布的历史视频基线为 6,354/7,202。此表的视频列来自相同录像、相同相机时间间隔、实际前端画布回放，计入启动时和画面来不及显示的帧。','']
    for role,title in [('val','独立验证'),('blind','独立盲测')]:
        report+=['## '+title,''];rows=[]
        for v in VARIANTS:
            for side in ('L','R'):
                ss=stats.get(v,{}).get(role,{})
                if not ss:continue
                line=[names[v],side]
                for st in ('quick','full','shown'):
                    m=ss.get(st,{}).get(side,{})
                    line.extend([rate(m.get('hits',0),m.get('visible',0)),pct(m.get('precision'))])
                m=ss.get('full',{}).get(side,{})
                line.extend([m.get('fp_wrong',0),str(m.get('fp_occluded',0))+'/'+str(m.get('occluded',0))])
                rows.append(line)
        if rows:report+=lines_table(['组合','面','首次召回','首次精确率','复检召回','复检精确率','页面召回','页面精确率','复检错号','复检遮挡误报'],rows)
        else:report+=['尚无已复核的独立'+('盲测' if role=='blind' else '验证')+'结果。','']
        table=stats.get('both',{}).get(role)
        if table and 'full' in table:
            keys=[(g['name'],'、'.join(n for n in g['slots'] if n)) for g in classes.values()]
            keys.extend((key,key) for key in ('L15','R12'))
            detail=[]
            for key,ids in keys:
                m=table['full'].get(key,{});shown=table.get('shown',{}).get(key,{})
                detail.append([ids,rate(m.get('hits',0),m.get('visible',0)),m.get('fp_wrong',0),m.get('p90','—'),
                                rate(shown.get('hits',0),shown.get('visible',0)),pct(shown.get('precision'))])
            report+=lines_table(['孔号','新版复检命中','复检错号','复检误差 P90（px）','新版页面命中','页面精确率'],detail)
    report+=['验证与盲测按重新摆位的采集轮次分开。页面逐孔成绩只比较预览和真值帧号完全相同的记录。无法确认的孔不计入分母。没有实测角度的轮次不用于 ±30° 分档验收。','',
        '## 稳定性、遮挡与响应','']
    rows=[]
    for v,st in stats.items():
        t=st['val_stability'];hand=st['events'];eligible=[e for e in hand if e.get('seen_before') and e.get('hidden_screen_frames')]
        passed=[e for e in eligible if e.get('withdraw_ms') is not None and e['withdraw_ms']<=100 and not e['reappeared']]
        maxgap=max((m['max_missing_s'] for m in t['motion'].values()),default=None)
        live=st['live'] or {}
        rows.append([names[v],rate(*t['static'].get('L20/L21',[0,0])),rate(*t['static'].get('R13–R17',[0,0])),maxgap if maxgap is not None else '待测',rate(len(passed),len(eligible)),live.get('commits_fps','—'),live.get('paint_fps','—'),live.get('age_p95_ms','—')])
    report+=lines_table(['组合','停稳 L20/L21','停稳 R13–R17','慢转最长整组消失（秒）','真实遮挡 100ms 内撤标','画布提交 fps','浏览器动画采样 fps','定位原帧年龄 P95（ms）'],rows)
    report+=['采集页前 4 秒提示停稳，第 4–8 秒提示慢转，末 4 秒提示用手遮挡。停稳目标为重点孔组同时命中 ≥99%，慢转目标 ≤0.5 秒。','',
             '左右验证录像均为 12 秒，共 451 帧预览。撤标从屏幕首次画出手已经遮孔的那一帧起算，同时检查随后是否重新冒标。遮挡前已经漏掉的孔单列为无法测量。约 19 fps 的相机预览决定了手部动作的采样精度，现场实物到屏幕的绝对延迟未测。Mac 绘制帧率取浏览器动画回调，阈值为 18 fps，定位原帧年龄目标 ≤250 ms。','']
    if (HERE/'metrics/compositor-probe.json').exists():
        report+=['在隔离浏览器里，独立探针测到动画回调本身约每秒 2 次，而视频画布每秒接收约 19 张新画面。实际 Mac 前台屏幕的刷新率仍待现场验证。定位原帧年龄以相机时间戳和浏览器提交时间实测。','']
    if 'both' in stats and freeze.exists():
        st=stats['both'];q=st['photos'];f=q['refined']['common'];ar=st['archive'];sp=st['live'] or {};stable=st['val_stability']
        still=stable['static'];motion=stable['motion']
        still_pass=all(a/b>=.99 for a,b in still.values())
        motion_pass=all(r['max_missing_s']<=.5 for r in motion.values())
        checks={'回归照片':q['first']['common']['tp']>=809 and f['tp']>=940 and f['wrong_id']<=6 and f['occluded_fp']<=9 and f['out_of_frame_fp']==0 and q['refined']['L25']['tp']>=9 and q['refined']['L26']['tp']>=25,
            '原视频回归':ar['hits']>=6354 if ar['frames']==1069 else None,'两面独立盲测':None,
            '停稳整组':still_pass if not still_pass or targets.keys()<=still.keys() else None,
            '慢转整组':motion_pass if not motion_pass or {name[0] for name in motion}=={'L','R'} else None,
            '浏览器帧率及原帧年龄':sp['paint_fps']>=18 and sp['age_p95_ms'] is not None and sp['age_p95_ms']<=250 if sp else None}
        blind=st.get('blind',{}).get('shown',{})
        if all(s in blind and blind[s].get('visible') for s in ('L','R')):checks['两面独立盲测']=all(blind[s]['recall']>=.95 and blind[s]['precision']>=.98 for s in ('L','R'))
        events=[e for e in st['events'] if e.get('seen_before') and e.get('hidden_screen_frames')]
        checks['可测遮挡事件']=all(e.get('withdraw_ms') is not None and e['withdraw_ms']<=100 and not e['reappeared'] for e in events) if events else None
        save(HERE/'metrics/decision.json',dict(gates=checks,eligible=all(v is True for v in checks.values())))
        report+=['## 切换判定','',*[(n+' · '+({True:'通过',False:'未通过',None:'待验'}[v])) for n,v in checks.items()],'']
    report+=['## 证据文件','','训练参数见 training/ 与 continuation.json。孔号映射见 schema.json。dataset-manifest.json 记录训练、验证和回归图的图像及标注哈希。复核原图清单见 review/manifest.json，逐孔真值见 review/truth.json，训练裁剪与父图对应关系见 field-training/manifest.json。metrics/hard-scores.json 与 metrics/gates.json 提供逐板、逐孔和逐组合成绩。rollback.json 记录现用 v7 的权重、推理引擎和运行代码校验值。','']
    (HERE/'comparison.md').write_text('\n'.join(report))
    (HERE/'review/quality.html').write_text(render(report))
if __name__=='__main__':main()
