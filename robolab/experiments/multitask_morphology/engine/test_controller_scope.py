"""Compatibility is limited to the reviewed controller and mesh-source changes."""
import ast
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pytest
import hybrid_contract as contract


ENGINE = Path(__file__).resolve().parent
ORIGINAL = '98a38c2f4bd5bd27da483c5b2fe1a1244f5c422c'
PREVIOUS = '38680ebccf5329aa441845391ccb25a816ebd130'
REVIEWED = '8c2e6e00efba0254d0e4b241e91b4bf0c4d7cdca'


@pytest.fixture
def historical_sources(tmp_path):
    # Three unmodified Git blobs from REVIEWED and SHA-256 maps of all non-test
    # engine scripts in each commit. Source exports need no Git history to test.
    folder = tmp_path / 'reviewed_engine'
    folder.mkdir()
    with ZipFile(ENGINE / 'fixtures/reviewed_controller_8c2e6e0.zip') as archive:
        hashes = json.loads(archive.read('source_hashes.json'))
        for name in ('train.py', 'hybrid_contract.py', 'hybrid_assets.py'):
            path = folder / name
            path.write_bytes(archive.read(name))
            assert contract.sha(path) == hashes[REVIEWED][name]
    return folder, hashes


@pytest.mark.parametrize('previous', [ORIGINAL, PREVIOUS])
def test_reviewed_controller_accepts_historical_identity_without_rebinding(
        historical_sources, monkeypatch, tmp_path, previous):
    folder, hashes = historical_sources
    monkeypatch.setattr(contract, 'HERE', folder)
    old = {'bank': 'same', 'hybrid_sources': hashes[previous].copy()}
    current = {'bank': 'same', 'hybrid_sources': hashes[REVIEWED].copy()}
    assert contract.controller_compatible(old, current, tmp_path)
    audit = json.loads((tmp_path / 'training_source_cache_compatibility.json').read_bytes())
    assert audit['actual_sources'] == {name: hashes[REVIEWED][name] for name in audit['original_sources']}
    assert contract.controller_compatible(old, current, tmp_path)
    assert old['hybrid_sources'] == hashes[previous] != hashes[REVIEWED]


@pytest.mark.parametrize('fault', ['physics', 'reward', 'unknown_old'])
def test_other_identity_changes_rejected(historical_sources, monkeypatch, tmp_path, fault):
    folder, hashes = historical_sources
    monkeypatch.setattr(contract, 'HERE', folder)
    old = {'bank': 'same', 'hybrid_sources': hashes[ORIGINAL].copy()}
    current = {'bank': 'same', 'hybrid_sources': hashes[REVIEWED].copy()}
    if fault == 'physics':
        current['bank'] = 'changed'
    elif fault == 'reward':
        current['hybrid_sources']['hybrid_runtime.py'] = 'changed'
    else:
        old['hybrid_sources']['train.py'] = 'unknown'
    assert not contract.controller_compatible(old, current, tmp_path)
    assert not (tmp_path / 'training_source_cache_compatibility.json').exists()


@pytest.mark.parametrize('previous', [ORIGINAL, PREVIOUS])
def test_current_training_code_rejects_historical_transition(historical_sources, tmp_path, previous):
    _, hashes = historical_sources
    current = {'bank': 'same', 'hybrid_sources': {
        path.name: contract.sha(path) for path in ENGINE.glob('*.py')
        if not path.name.startswith('test_')}}
    assert not contract.controller_compatible({'bank': 'same', 'hybrid_sources': hashes[previous]}, current, tmp_path)
    assert not (tmp_path / 'training_source_cache_compatibility.json').exists()


def test_worker_guard_allows_other_bank_but_rejects_same_and_unknown():
    text=(contract.HERE/'train.py').read_text(encoding='utf8')
    tree=ast.parse(text)
    checks=[n for n in ast.walk(tree) if isinstance(n,ast.If) and 'orphan/active same-bank' in ast.get_source_segment(text,n)]
    node=min(checks,key=lambda n:n.end_lineno-n.lineno)
    expr=compile(ast.Expression(node.test),'<guard>','eval')
    env=dict(Path=Path,bank_path=PurePosixPath('/rough/bank.json'),root=PurePosixPath('/rough/run'))
    for args,blocked in [(['python','persistent_worker.py','--bank','/backpack/bank.json','--root','/backpack/run'],False),(['python','persistent_worker.py','--bank','/rough/bank.json'],True),(['python','persistent_worker.py'],True)]:
        assert bool(eval(expr,dict(env,args=args)))==blocked
