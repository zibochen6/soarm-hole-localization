"""Apply the small presence hooks to the installed V8 entry without replacing other station routes."""

from pathlib import Path
import sys

source, target = map(Path, sys.argv[1:3])
text = source.read_text()
if 'from v8_live_presence import PresenceLive, PresenceRoutes' not in text:
    if (
        'from evaluate_trial import live, make_model' not in text
        or "live.Live(make_model('both'))" not in text
    ):
        raise SystemExit('Unrecognized V8 entry. No files changed.')
    text = text.replace(
        'from evaluate_trial import live, make_model',
        'from evaluate_trial import live, make_model\nfrom v8_live_presence import PresenceLive, PresenceRoutes',
    )
    for name in ('LocatorHandler', 'Handler'):
        original = f'class {name}(live.Handler):'
        if original in text:
            text = text.replace(original, f'class {name}(PresenceRoutes, live.Handler):')
            break
    else:
        raise SystemExit('V8 handler not found')
    text = text.replace("live.Live(make_model('both'))", "PresenceLive(make_model('both'))")
    text = text.replace(
        'stream.refine, stream.render):', 'stream.refine, stream.render, stream.classify):'
    )
if 'stream.classify)' not in text or '(PresenceRoutes, live.Handler)' not in text:
    raise SystemExit('V8 presence hooks incomplete')
compile(text, str(target), 'exec')
tmp = target.with_suffix('.presence-tmp')
tmp.write_text(text)
tmp.replace(target)
