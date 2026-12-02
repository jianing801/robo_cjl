"""Resume searches written by the physical-price release, including its signed receipts."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bo
import bo_continuous as continuous
from test_bo_continuous import synthetic_initial


# SHA-256 of f8368b0 bo_continuous.py and bo.py, in LF and CRLF checkouts.
RELEASE_SOURCES = [
    ('3893f7be8a4e963add7fee6ec9fbc14955ced11448db001b0c3f11f90a5dc43e',
     '6290642d67eecca3b3d9a4f9aa668cf23e2972d19d1c08aa4f865682ba387c72'),
    ('a09a8775540bc826cdfc6f8f2481ced3e4c790c3491d3d640af6e700df637f64',
     'd912a0e6a66b7b7d33281a2af4fbf89935d2c34bad103253f7a5126d5eba4f5a'),
]


@pytest.mark.parametrize('coordinator,entry', RELEASE_SOURCES, ids=['lf','crlf'])
@pytest.mark.parametrize('method', ['legacy', 'physical-matern'])
def test_release_pending_trial_resumes_read_only(tmp_path, monkeypatch, coordinator, entry, method):
    args, source, plan, actor, conditions, _, _ = synthetic_initial(tmp_path, monkeypatch)
    args.surrogate = method
    args.no_critic_warmup_from = 51
    args.scoring.write_text(json.dumps({'method': bo.ORIGINAL_RPO_FOUR_METRIC_METHOD}))
    out = tmp_path/'search'
    out.mkdir()
    identity = {'method':method, 'descriptor':{'features':['length']}, 'implementation_sha256':'f'*64}
    monkeypatch.setattr(continuous, 'exact_price_identity', lambda *unused: identity)

    def pause(*args):
        raise KeyboardInterrupt

    def run():
        continuous.search(bo, args, out, source, plan, actor, conditions, prepare=pause)

    # Generate the full set of linked receipts as the two old source files.
    with monkeypatch.context() as old:
        actual_sha = bo.sha
        sources = {Path(bo.__file__):entry, Path(continuous.__file__):coordinator}
        old.setattr(bo, 'sha', lambda p: sources[p] if p in sources else actual_sha(p))
        audit = {'surrogate':method} if method == 'physical-matern' else {}
        old.setattr(continuous, 'propose', lambda *args, **kwargs: ((.4,.33,'k4','a4'), audit))
        with pytest.raises(KeyboardInterrupt):
            run()
    monkeypatch.setattr(continuous, 'propose', lambda *a, **kw: pytest.fail('pending proposal was replaced'))
    paths = list(out.rglob('*.json'))
    frozen = {path:path.read_bytes() for path in paths}
    args.surrogate = None
    with pytest.raises(KeyboardInterrupt):
        run()
    assert frozen == {path:path.read_bytes() for path in out.rglob('*.json')}

    args.surrogate = 'categorical-price'
    with pytest.raises(ValueError, match='surrogate'):
        run()
    args.surrogate = None
    manifest = out/'manifest.json'
    transition = out/'critic_warmup_transition.json'
    changes = [(manifest, 'acquisition', 'altered'), (transition, 'previous_warmup', 3),
               (transition, 'entry_sha256', '0'*64), (transition, 'manifest_sha256', '0'*64),
               (out/'verified_history_0050.json', 'records', [])]
    if method == 'physical-matern':
        changes.append((out/'trial_0050/proposal.json', 'search_surrogate_sha256', '0'*64))
    for path, field, value in changes:
        path.write_text(json.dumps({**bo.read(path), field:value}))
        with pytest.raises(ValueError):
            run()
        path.write_bytes(frozen[path])
    saved = bo.read(manifest)
    # Two valid release hashes from different line endings never form a signed pair.
    saved['original_protocol']['coordinator_sha256'] = next(value for _, value in RELEASE_SOURCES if value != entry)
    manifest.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='identity'):
        run()


@pytest.mark.parametrize('entry', [entry for _, entry in RELEASE_SOURCES], ids=['lf','crlf'])
def test_release_candidate_keeps_training_identity(tmp_path, entry):
    path = tmp_path/'manifest.json'
    current = dict(kind='rpo_bo_candidate_v1', sources={'bo.py':bo.sha(Path(bo.__file__)), 'rollout.py':'a'*64},
                   native_ppo_settings=dict(critic_warmup_updates=0), updates=200)
    saved = dict(current, sources={**current['sources'], 'bo.py':entry})
    bo.freeze(path, saved)
    original = path.read_bytes()
    bo.freeze_candidate_manifest(path, current, fixed_reset=True)
    assert path.read_bytes() == original
    for changed in (dict(current, updates=100), dict(current, native_ppo_settings=dict(critic_warmup_updates=10)),
                    dict(current, sources={**current['sources'], 'rollout.py':'c'*64})):
        with pytest.raises(ValueError, match='identity'):
            bo.freeze_candidate_manifest(path, changed, fixed_reset=True)
