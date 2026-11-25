import argparse
import gc
import os
import time
from pathlib import Path

from evaluate_release import HERE, ROOT, SplitLocator, ev, np, cv2


def main():
    parser = argparse.ArgumentParser(description='Compare each backend using the same predictor for both passes.')
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument('--fp16', action='store_true')
    subset.add_argument('--fp32', action='store_true')
    args = parser.parse_args()
    # A deployment can mix preview/full precision. A single-backend test reuses
    # its own same-frame prediction for the full pass.
    os.environ.pop('SOARM_PREVIEW_ENGINE', None)
    engines = Path(os.environ.get('SOARM_EVAL_ENGINE_DIR', HERE / 'engine'))
    result_path = HERE / 'backend-validation.json'
    report = ev.load(result_path) if (args.fp16 or args.fp32) and result_path.exists() else {}
    rows = [r for r in ev.load(ROOT / 'review/audit.json') if r['split'] == 'val']
    assert len(rows) == 34
    if args.fp32:
        backends = [('fp32', engines / 'pose-fp32.engine')]
    elif args.fp16:
        backends = [('fp16', engines / 'pose.engine')]
    else:
        backends = [('pytorch', None), ('fp16', engines / 'pose.engine')]
    for tag,weight in backends:
        model=SplitLocator(weight)
        assert model.preview is model.pose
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
        ev.dump(result_path,report)
        print(tag,report[tag]['pose_ms'],[(k,report[tag][k]['common']['tp']) for k in ('first','refined')],flush=True)
        del model,w,first,refined;gc.collect();ev.torch.cuda.empty_cache()
if __name__=='__main__':
    cv2.setNumThreads(2);ev.torch.set_num_threads(2);main()
