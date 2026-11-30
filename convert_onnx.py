import logging
import torch
import onnx
from os import path as osp
import numpy as np
import os

from data import build_dataloader, build_dataset
from models import build_model
from utils import get_env_info, get_root_logger, get_time_str, make_exp_dirs
from utils.options import dict2str, parse_options

def test_pipeline(root_path):
    # parse options, set distributed setting, set ramdom seed
    opt, _ = parse_options(root_path, is_train=False)

    # torch.backends.cudnn.benchmark = True
    # torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # mkdir and initialize loggers
    make_exp_dirs(opt)
    log_file = osp.join(opt['path']['log'], f"test_{opt['name']}_{get_time_str()}.log")
    logger = get_root_logger(log_level=logging.INFO, log_file=log_file)
    logger.info(get_env_info())
    logger.info(dict2str(opt))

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

    if 1:
        # TBNRV0d4Res1_qdq.forward(self, x_cur, hidden, ratio) — 3 params
        # 输出onnx到与输入pth相同目录，仅改后缀为.onnx
        pth_path = opt['path']['pretrain_network_g']
        onnx_path = opt.get('onnx_output', osp.splitext(pth_path)[0] + '.onnx')
        os.makedirs(osp.dirname(onnx_path), exist_ok=True)

        example_cur = torch.randn(1, 4, 540, 960).to(model.device)
        hidden0 = torch.randn(1, 32, 270, 480).to(model.device)
        ratio = torch.randn(1, 4, 1, 1).to(model.device)
        torch.onnx.export(model.net_g, (example_cur, hidden0, ratio),
            onnx_path,
            opset_version=20,
            input_names=['input_0', 'input_1', 'input_Mul_2'],
            output_names=['output_0', 'output_1'])
            # dynamic_axes={
            #     'onnx::Div_0': {2: 'height', 3: 'width'},
            #     'onnx::Concat_1': {2: 'h_half', 3: 'w_half'},
            #     'onnx::Mul_2': {},
            #     '828': {2: 'height', 3: 'width'},
            #     'input.107': {2: 'h_half', 3: 'w_half'},
            # })
        print(f'ONNX export done: {onnx_path}')
        return

    for test_loader in test_loaders:
        test_set_name = test_loader.dataset.opt['name']
        logger.info(f'Testing {test_set_name}...')
        model.validation(test_loader, current_iter=opt['name'], tb_logger=None, save_img=opt['val']['save_img'])

if __name__ == '__main__':
    root_path = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir))
    test_pipeline(root_path)
