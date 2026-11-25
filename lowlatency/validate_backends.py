import gc
import time

from evaluate_release import HERE, ROOT, SplitLocator, ev, np, cv2


def main():
    report={}
    rows=[r for r in ev.load(ROOT/'review/audit.json') if r['split']=='val']
    assert len(rows)==34
    backends=[('pytorch',None),('fp16',HERE/'engine/pose.engine')]
    if '--fp32' in __import__('sys').argv:
        report=ev.load(HERE/'backend-validation.json')
        backends=[('fp32',HERE/'engine/pose-fp32.engine')]
    if '--fp16' in __import__('sys').argv:
        report=ev.load(HERE/'backend-validation.json')
        backends=backends[1:]
    for tag,weight in backends:
        model=SplitLocator(weight)
        warm=ev.photo(rows[0]);model.refine(model.prepare(-1,time.monotonic(),warm))
        first=[];refined=[];pose=[];duration=[]
        for r in rows:
            image=ev.photo(r);cv2.setRNGSeed(41);a=time.monotonic()
            w=model.prepare(r['number'],a,image);pose.append(w.pose_ms);duration.append((time.monotonic()-a)*1000)
            assert w.quick.output['side']!='U' or not w.quick.output['points']
            first.append(dict(number=r['number'],output=w.quick.output))
            refined.append(dict(number=r['number'],output=model.refine(w).output))
        pct=lambda v:[round(float(x),2) for x in np.percentile(v,[50,95])]
        report[tag]=dict(pose_ms=pct(pose),first_ms=pct(duration),first=ev.score_cases(rows,first)['reviewed'],
                         refined=ev.score_cases(rows,refined)['reviewed'])
        ev.dump(HERE/'backend-validation.json',report)
        print(tag,report[tag]['pose_ms'],[(k,report[tag][k]['common']['tp']) for k in ('first','refined')],flush=True)
        del model,w,first,refined;gc.collect();ev.torch.cuda.empty_cache()
if __name__=='__main__':
    cv2.setNumThreads(2);ev.torch.set_num_threads(2);main()
