import ast
import hashlib
import importlib
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

from utils.dist_util import master_only

def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def _snapshot_files(archs_root):
    files = []
    tree_digest = hashlib.sha256()
    for path in sorted(p for p in archs_root.rglob('*') if p.is_file()):
        relative_path = path.relative_to(archs_root)
        if ('__pycache__' in relative_path.parts or
                path.suffix in ('.pyc', '.pyo')):
            continue
        relative = relative_path.as_posix()
        checksum = _sha256(path)
        size = path.stat().st_size
        files.append({'path': relative, 'size': size, 'sha256': checksum})
        tree_digest.update(relative.encode('utf-8'))
        tree_digest.update(b'\0')
        tree_digest.update(checksum.encode('ascii'))
        tree_digest.update(b'\n')
    return files, tree_digest.hexdigest()

def _arch_module_file(source_archs, module_name):
    if module_name == 'archs':
        relative = Path('__init__.py')
    elif module_name.startswith('archs.'):
        relative = Path(*module_name.split('.')[1:]).with_suffix('.py')
    else:
        return None
    return relative if (source_archs / relative).is_file() else None

def _imported_arch_modules(tree, current_module):
    imported = set()
    current_package = current_module.split('.')[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
            continue
        if not isinstance(node, ast.ImportFrom):
            continue

        if node.level:
            keep = len(current_package) - (node.level - 1)
            module_parts = current_package[:max(keep, 0)]
            if node.module:
                module_parts += node.module.split('.')
            module_name = '.'.join(module_parts)
        else:
            module_name = node.module or ''
        if module_name:
            imported.add(module_name)
        if not node.module:
            imported.update(
                f'{module_name}.{alias.name}' if module_name else alias.name
                for alias in node.names)
    return imported

def _network_source_files(network_type, source_archs):
    from utils.registry import ARCH_REGISTRY

    if network_type not in ARCH_REGISTRY:
        importlib.import_module('archs')
    network_class = ARCH_REGISTRY.get(network_type)
    target_module = network_class.__module__
    if _arch_module_file(source_archs, target_module) is None:
        raise RuntimeError(
            f'Network {network_type} is not defined under {source_archs}: '
            f'{target_module}')

    selected = {Path('__init__.py')}
    pending = [target_module]
    visited = set()
    while pending:
        module_name = pending.pop()
        if module_name in visited:
            continue
        visited.add(module_name)
        relative = _arch_module_file(source_archs, module_name)
        if relative is None:
            continue
        selected.add(relative)
        source = source_archs / relative
        tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
        for dependency in _imported_arch_modules(tree, module_name):
            if (_arch_module_file(source_archs, dependency) is not None and
                    dependency not in visited):
                pending.append(dependency)
    entry = f'{target_module}.{network_class.__qualname__}'
    return sorted(selected, key=lambda path: path.as_posix()), entry

@master_only
def backup_network_code(network_opt, experiments_root):
    """Snapshot the selected network module and its local dependencies."""
    code_root = Path(__file__).resolve().parents[1]
    source_archs = code_root / 'archs'
    snapshot_root = Path(experiments_root) / 'network_code'
    snapshot_archs = snapshot_root / 'archs'
    manifest_path = snapshot_root / 'manifest.json'

    if snapshot_archs.is_dir() and manifest_path.is_file():
        with manifest_path.open('r', encoding='utf-8') as file:
            manifest = json.load(file)
        return {
            'status': 'preserved',
            'path': str(snapshot_root),
            'file_count': len(manifest.get('files', [])),
            'tree_sha256': manifest.get('tree_sha256')
        }
    if snapshot_root.exists():
        raise RuntimeError(
            f'Incomplete network snapshot already exists: {snapshot_root}')

    temporary = snapshot_root.with_name(
        f'.{snapshot_root.name}.tmp.{os.getpid()}')
    if temporary.exists():
        shutil.rmtree(temporary)

    try:
        network_type = (network_opt or {}).get('type')
        if not network_type:
            raise ValueError('network_g.type is required for source backup.')
        source_files, network_entry = _network_source_files(
            network_type, source_archs)
        for relative in source_files:
            destination = temporary / 'archs' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_archs / relative, destination)
        files, tree_checksum = _snapshot_files(temporary / 'archs')
        manifest = {
            'format_version': 2,
            'created_at': datetime.now().astimezone().isoformat(),
            'network_g': dict(network_opt or {}),
            'network_type': network_type,
            'network_entry': network_entry,
            'snapshot_scope': 'network_dependency_closure',
            'source_archs': str(source_archs),
            'snapshot_archs': 'archs',
            'file_count': len(files),
            'tree_sha256': tree_checksum,
            'files': files
        }
        with (temporary / 'manifest.json').open('w', encoding='utf-8') as file:
            json.dump(manifest, file, indent=2, ensure_ascii=True)
        temporary.replace(snapshot_root)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise

    return {
        'status': 'created',
        'path': str(snapshot_root),
        'file_count': len(files),
        'tree_sha256': tree_checksum
    }

def resolve_network_code_snapshot(opt):
    """Resolve an explicit snapshot or infer one from the checkpoint path."""
    path_opt = opt.get('path', {})
    explicit = path_opt.get('network_code')
    if explicit:
        snapshot_root = Path(explicit).expanduser().resolve()
        if snapshot_root.name == 'archs':
            snapshot_root = snapshot_root.parent
        if not (snapshot_root / 'archs' / '__init__.py').is_file():
            raise FileNotFoundError(
                f'Invalid network_code snapshot: {snapshot_root}')
        return snapshot_root, 'explicit'

    checkpoint = (path_opt.get('pretrain_network_g') or
                  path_opt.get('pretrain_network_g_model'))
    if checkpoint:
        checkpoint = Path(checkpoint).expanduser().resolve()
        candidate = checkpoint.parent.parent / 'network_code'
        if (candidate / 'archs' / '__init__.py').is_file():
            return candidate, 'checkpoint'
    return None, None

def activate_network_code_snapshot(opt):
    """Put the archived archs package first on sys.path before model import."""
    snapshot_root, source = resolve_network_code_snapshot(opt)
    if snapshot_root is None:
        return None

    loaded_archs = [
        name for name in sys.modules
        if name == 'archs' or name.startswith('archs.')]
    if loaded_archs:
        raise RuntimeError(
            'Network code snapshot must be activated before importing archs. '
            f'Already loaded: {loaded_archs[:5]}')

    snapshot_path = str(snapshot_root)
    if snapshot_path in sys.path:
        sys.path.remove(snapshot_path)
    sys.path.insert(0, snapshot_path)
    sys.dont_write_bytecode = True
    importlib.invalidate_caches()
    return {'path': snapshot_path, 'source': source}
