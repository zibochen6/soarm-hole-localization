"""Build the active hole specification without changing a frozen weight or its historical fixtures."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / 'lowlatency'
ROOT = HERE.parent
RETIRED = frozenset(('L27', 'L28'))


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + '\n')


def build(output):
    # Keep current runtime changes out of a reconstruction of the 53-hole migration.
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Historical output directory must be empty')
    schema = json.loads((ROOT / 'schema.json').read_text())
    for group in schema['classes'].values():
        group['slots'] = [n if n not in RETIRED else None for n in group['slots']]
    schema['provisional'] = [n for n in schema['provisional'] if n not in RETIRED]
    schema['version'] += '-53-holes'
    names = {n for g in schema['classes'].values() for n in g['slots'] if n}
    assert names == {f'L{i:02}' for i in range(1, 27)} | {f'R{i:02}' for i in range(1, 28)}
    write_json(output / 'schema.json', schema)
    # The frozen v7 extrapolates two jaw points even when the pose slots are blank.
    # Generate the scoped kernel against the exact parent that the original gate measured.
    kernel = (ROOT / 'runtime/v7_predict.py').read_bytes()
    expected = json.loads((ROOT / 'candidate-lock.json').read_text())['sha256']['runtime/v7_predict.py']
    assert hashlib.sha256(kernel).hexdigest() == expected
    code = kernel.decode()
    a = code.index('    if cid==0 and "L01" in points')
    b = code.index('    return {}\n', a)
    code = code[:a] + code[b:]
    code = code.replace('for cid in (1,13,14,0):', 'for cid in (1,13,14):')
    code = code.replace('if side=="L" and 0 in raw and boxes[0]["confidence"]>=.58:',
                        'if side=="L" and len(raw.get(0, {}))>=1 and boxes[0]["confidence"]>=.58:')
    code = code.replace('if len(proposal)<3 or not ({"L01","L02"} & proposal.keys()):continue',
                        'if not proposal:continue\n'
                        '        if len(proposal)==1:\n'
                        '            name=next(iter(proposal))\n'
                        '            if raw[name][1]<.7 or len({"L03","L04","L05","L06","L26"} & points.keys())<3:continue')
    (output / 'scoped_predict.py').write_text(code)
    for source, dest in [('runtime/live.html', 'baseline.html'), ('lowlatency/live.html', 'live.html')]:
        contents = (ROOT / source).read_text()
        (output / dest).write_text(''.join(line for line in contents.splitlines(keepends=True)
                                        if not any("['" + n + "'," in line for n in RETIRED)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Separate directory for the reconstructed files')
    build(parser.parse_args().output)
