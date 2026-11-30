import importlib
from copy import deepcopy
from os import path as osp

from utils import get_root_logger, scandir
from utils.registry import ARCH_REGISTRY

__all__ = ['build_network']

# automatically scan and import arch modules for registry
# scan all the files under the 'archs' folder and collect files ending with '_arch.py'
arch_folder = osp.dirname(osp.abspath(__file__))
arch_filenames = [osp.splitext(osp.basename(v))[0] for v in scandir(arch_folder) if v.endswith('_arch.py')]
# tbnrf_arch_new.py is an experiment-only arch file whose name intentionally does not end with _arch.py.
for extra_arch in ['tbnrf_arch_new']:
    if (osp.isfile(osp.join(arch_folder, f'{extra_arch}.py')) and
            extra_arch not in arch_filenames):
        arch_filenames.append(extra_arch)
# import all the arch modules
_arch_modules = [importlib.import_module(f'archs.{file_name}') for file_name in arch_filenames]


def build_network(opt):
    opt = deepcopy(opt)
    network_type = opt.pop('type')
    net = ARCH_REGISTRY.get(network_type)(**opt)
    logger = get_root_logger()
    logger.info(f'Network [{net.__class__.__name__}] is created.')
    return net
