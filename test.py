import logging
import os
import torch
import onnx
from os import path as osp
import numpy as np

from utils import get_env_info, get_root_logger, get_time_str, make_exp_dirs
from utils.options import dict2str, parse_options
from utils.network_snapshot import activate_network_code_snapshot

def test_pipeline(root_path):
    # parse options, set distributed setting, set ramdom seed
    opt, _ = parse_options(root_path, is_train=False)

    # Keep test artifacts with the checkpoint's source experiment instead of
    # creating a separate top-level results/<name> directory.
    test_root = opt.get('path', {}).get('test_root')
    if test_root:
        test_root = osp.abspath(osp.expanduser(test_root))
    else:
        checkpoint_path = osp.abspath(osp.expanduser(opt['path']['pretrain_network_g']))
        models_dir = osp.dirname(checkpoint_path)
        if osp.basename(models_dir) != 'models':
            raise ValueError(
                'Cannot infer the source experiment from path.pretrain_network_g. '
                'Expected experiments/<experiment>/models/<checkpoint>.pth; '
                'set path.test_root explicitly for another layout.')
        test_root = osp.join(osp.dirname(models_dir), 'test', opt['name'])
    opt['path']['results_root'] = test_root
    opt['path']['log'] = test_root
    opt['path']['visualization'] = osp.join(test_root, 'visualization')
    network_snapshot = activate_network_code_snapshot(opt)

    # Import after snapshot activation so archived archs takes precedence.
    from data import build_dataloader, build_dataset
    from models import build_model

    # torch.backends.cudnn.benchmark = True
    # torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # mkdir and initialize loggers
    os.makedirs(opt['path']['visualization'], exist_ok=True)
    log_file = osp.join(opt['path']['log'], f"test_{opt['name']}_{get_time_str()}.log")
    logger = get_root_logger(log_level=logging.INFO, log_file=log_file)
    logger.info(get_env_info())
    logger.info(dict2str(opt))
    if network_snapshot:
        logger.info(
            f"Using network code snapshot ({network_snapshot['source']}): "
            f"{network_snapshot['path']}")

    # create test dataset and dataloader
    test_loaders = []
    for _, dataset_opt in sorted(opt['datasets'].items()):
        test_set = build_dataset(dataset_opt)
        test_loader = build_dataloader(
            test_set, dataset_opt, num_gpu=opt['num_gpu'], dist=opt['dist'], sampler=None, seed=opt['manual_seed'])
        logger.info(f"Number of test images in {dataset_opt['name']}: {len(test_set)}")
        test_loaders.append(test_loader)

    # create model
    # model = onnx.load("./ainr.onnx")
    model = build_model(opt)
    
    
    for test_loader in test_loaders:
        test_set_name = test_loader.dataset.opt['name']
        logger.info(f'Testing {test_set_name}...')
        model.validation(test_loader, current_iter=opt['name'], tb_logger=None, save_img=opt['val']['save_img'])

if __name__ == '__main__':
    root_path = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir))
    test_pipeline(root_path)
