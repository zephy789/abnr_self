import datetime
import json
import logging
import math
import os
import time
import numpy as np
import torch
from os import path as osp

from data import build_dataloader, build_dataset
from data.data_sampler import EnlargedSampler
from data.prefetch_dataloader import CPUPrefetcher, CUDAPrefetcher
from models import build_model
from utils import (AvgTimer, MessageLogger, check_resume, get_env_info, get_root_logger, get_time_str,
                           init_tb_logger, init_wandb_logger, make_exp_dirs, mkdir_and_rename, scandir)
from utils.options import copy_opt_file, dict2str, parse_options

def dump_train_data_16bit(model, dump_root, current_iter, white_level=4095):
    """Dump the exact LQ/GT tensors used by the model as 12-bit data in uint16 files."""
    dump_dir = osp.join(dump_root, f'iter_{current_iter:06d}')
    os.makedirs(dump_dir, exist_ok=True)

    metadata = {
        'iter': current_iter,
        'source': 'model.lq/model.gt immediately after feed_data',
        'conversion': f'round(clamp(tensor, 0, 1) * {white_level})',
        'dtype': 'uint16 little-endian',
        'valid_code_range': [0, white_level],
        'packed_channel_order': ['R', 'Gr', 'Gb', 'B'],
        'bayer_pattern': 'RGGB',
        'files': {}
    }

    for data_name in ('lq', 'gt'):
        tensor = getattr(model, data_name)
        if tensor.ndim != 5 or tensor.shape[2] != 4:
            raise ValueError(
                f'{data_name} must have shape [B, T, 4, H, W], got {tuple(tensor.shape)}')

        normalized = tensor.detach().cpu().numpy()
        packed = np.clip(np.rint(normalized * white_level), 0, white_level).astype('<u2')
        batch, frames, channels, height, width = packed.shape

        bayer = np.empty((batch, frames, height * 2, width * 2), dtype='<u2')
        bayer[:, :, 0::2, 0::2] = packed[:, :, 0]
        bayer[:, :, 0::2, 1::2] = packed[:, :, 1]
        bayer[:, :, 1::2, 0::2] = packed[:, :, 2]
        bayer[:, :, 1::2, 1::2] = packed[:, :, 3]

        metadata['files'][data_name] = []
        for batch_idx in range(batch):
            packed_name = f'{data_name}_sample_{batch_idx:02d}_packed_rggb_u16.npy'
            raw_name = (
                f'{data_name}_sample_{batch_idx:02d}_{frames}frm_'
                f'{height * 2}x{width * 2}_rggb_u16le.raw')
            np.save(osp.join(dump_dir, packed_name), packed[batch_idx])
            bayer[batch_idx].tofile(osp.join(dump_dir, raw_name))
            metadata['files'][data_name].append({
                'batch_index': batch_idx,
                'packed_npy': packed_name,
                'packed_shape': [frames, channels, height, width],
                'bayer_raw': raw_name,
                'bayer_raw_shape': [frames, height * 2, width * 2],
                'frame_order': 'consecutive frames, row-major within each frame',
                'min': int(packed[batch_idx].min()),
                'max': int(packed[batch_idx].max()),
                'mean': float(packed[batch_idx].mean()),
                'channel_mean': [float(v) for v in packed[batch_idx].mean(axis=(0, 2, 3))]
            })

    for key in ('bl_tmp', 'mv_step', 'wbg'):
        value = getattr(model, key, None)
        if value is not None:
            metadata[key] = value.detach().cpu().numpy().tolist()

    with open(osp.join(dump_dir, 'metadata.json'), 'w', encoding='utf-8') as file:
        json.dump(metadata, file, indent=2, ensure_ascii=True)

    return dump_dir

def init_tb_loggers(opt):
    # initialize wandb logger before tensorboard logger to allow proper sync
    if (opt['logger'].get('wandb') is not None) and (opt['logger']['wandb'].get('project')
                                                     is not None) and ('debug' not in opt['name']):
        assert opt['logger'].get('use_tb_logger') is True, ('should turn on tensorboard when using wandb')
        init_wandb_logger(opt)
    tb_logger = None
    if opt['logger'].get('use_tb_logger') and 'debug' not in opt['name']:
        tb_logger = init_tb_logger(log_dir=osp.join(opt['root_path'], 'tb_logger', opt['name']))
    return tb_logger

def create_train_val_dataloader(opt, logger):
    # create train and val dataloaders
    train_loader, val_loaders = None, []
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train':
            dataset_enlarge_ratio = dataset_opt.get('dataset_enlarge_ratio', 1)
            train_set = build_dataset(dataset_opt)
            train_sampler = EnlargedSampler(train_set, opt['world_size'], opt['rank'], dataset_enlarge_ratio)
            train_loader = build_dataloader(
                train_set,
                dataset_opt,
                num_gpu=opt['num_gpu'],
                dist=opt['dist'],
                sampler=train_sampler,
                seed=opt['manual_seed'])

            num_iter_per_epoch = math.ceil(
                len(train_set) * dataset_enlarge_ratio / (dataset_opt['batch_size_per_gpu'] * opt['world_size']))
            total_iters = int(opt['train']['total_iter'])
            total_epochs = math.ceil(total_iters / (num_iter_per_epoch))
            logger.info('Training statistics:'
                        f'\n\tNumber of train images: {len(train_set)}'
                        f'\n\tDataset enlarge ratio: {dataset_enlarge_ratio}'
                        f'\n\tBatch size per gpu: {dataset_opt["batch_size_per_gpu"]}'
                        f'\n\tWorld size (gpu number): {opt["world_size"]}'
                        f'\n\tRequire iter number per epoch: {num_iter_per_epoch}'
                        f'\n\tTotal epochs: {total_epochs}; iters: {total_iters}.')
        elif phase.split('_')[0] == 'val':
            val_set = build_dataset(dataset_opt)
            val_loader = build_dataloader(
                val_set, dataset_opt, num_gpu=opt['num_gpu'], dist=opt['dist'], sampler=None, seed=opt['manual_seed'])
            logger.info(f'Number of val images/folders in {dataset_opt["name"]}: {len(val_set)}')
            val_loaders.append(val_loader)
        else:
            raise ValueError(f'Dataset phase {phase} is not recognized.')

    return train_loader, train_sampler, val_loaders, total_epochs, total_iters

def load_resume_state(opt):
    resume_state_path = None
    if opt['auto_resume']:
        state_path = osp.join('experiments', opt['name'], 'training_states')
        if osp.isdir(state_path):
            states = list(scandir(state_path, suffix='state', recursive=False, full_path=False))
            if len(states) != 0:
                states = [float(v.split('.state')[0]) for v in states]
                resume_state_path = osp.join(state_path, f'{max(states):.0f}.state')
                opt['path']['resume_state'] = resume_state_path
    else:
        if opt['path'].get('resume_state'):
            resume_state_path = opt['path']['resume_state']

    if resume_state_path is None:
        resume_state = None
    else:
        device_id = torch.cuda.current_device()
        resume_state = torch.load(resume_state_path, map_location=lambda storage, loc: storage.cuda(device_id))
        check_resume(opt, resume_state['iter'])
    return resume_state

def train_pipeline(root_path):
    # parse options, set distributed setting, set random seed
    opt, args = parse_options(root_path, is_train=True)
    opt['root_path'] = root_path
    if args.val_only and opt.get('path', {}).get('validation_root'):
        validation_root = osp.abspath(osp.expanduser(opt['path']['validation_root']))
        opt['path']['experiments_root'] = validation_root
        opt['path']['log'] = validation_root
        opt['path']['visualization'] = osp.join(validation_root, 'visualization')

    # 训练可复现的开关
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # load resume states if necessary
    resume_state = load_resume_state(opt)
    # mkdir for experiments and logger
    if resume_state is None:
        if args.val_only and opt.get('path', {}).get('validation_root'):
            os.makedirs(opt['path']['log'], exist_ok=True)
            os.makedirs(opt['path']['visualization'], exist_ok=True)
        else:
            make_exp_dirs(opt)
        if opt['logger'].get('use_tb_logger') and 'debug' not in opt['name'] and opt['rank'] == 0:
            mkdir_and_rename(osp.join(opt['root_path'], 'tb_logger', opt['name']))

    # copy the yml file to the experiment root
    network_snapshot = copy_opt_file(
        args.opt, opt['path']['experiments_root'], opt.get('network_g'))

    # WARNING: should not use get_root_logger in the above codes, including the called functions
    # Otherwise the logger will not be properly initialized
    log_file = osp.join(opt['path']['log'], f"train_{opt['name']}_{get_time_str()}.log")
    logger = get_root_logger(log_level=logging.INFO, log_file=log_file)
    logger.info(get_env_info())
    logger.info(dict2str(opt))
    if network_snapshot:
        logger.info(
            f"Network code snapshot {network_snapshot['status']}: "
            f"{network_snapshot['path']} "
            f"({network_snapshot['file_count']} files, "
            f"sha256={network_snapshot['tree_sha256']})")

    # initialize wandb and tb loggers
    tb_logger = init_tb_loggers(opt)

    # create train and validation dataloaders
    result = create_train_val_dataloader(opt, logger)
    train_loader, train_sampler, val_loaders, total_epochs, total_iters = result

    # create model
    model = build_model(opt)
    if args.val_only:
        if not val_loaders:
            raise RuntimeError("--val_only requires at least one datasets.val entry")
        logger.info("Running standalone validation only.")
        for val_loader in val_loaders:
            model.validation(val_loader, current_iter=0, tb_logger=tb_logger,
                             save_img=opt["val"].get("save_img", True))
        if tb_logger:
            tb_logger.close()
        return
    model.setup_optimizers()
    model.setup_schedulers()
    if resume_state:  # resume training
        model.resume_training(resume_state)  # handle optimizers and schedulers
        logger.info(f"Resuming training from epoch: {resume_state['epoch']}, iter: {resume_state['iter']}.")
        start_epoch = resume_state['epoch']
        current_iter = resume_state['iter']
    else:
        start_epoch = 0
        current_iter = 0

    # create message logger (formatted outputs)
    msg_logger = MessageLogger(opt, current_iter, tb_logger)

    # dataloader prefetcher
    prefetch_mode = opt['datasets']['train'].get('prefetch_mode')
    if prefetch_mode is None or prefetch_mode == 'cpu':
        prefetcher = CPUPrefetcher(train_loader)
    elif prefetch_mode == 'cuda':
        prefetcher = CUDAPrefetcher(train_loader, opt)
        logger.info(f'Use {prefetch_mode} prefetch dataloader')
        if opt['datasets']['train'].get('pin_memory') is not True:
            raise ValueError('Please set pin_memory=True for CUDAPrefetcher.')
    else:
        raise ValueError(f"Wrong prefetch_mode {prefetch_mode}. Supported ones are: None, 'cuda', 'cpu'.")

    # training
    logger.info(f'Start training from epoch: {start_epoch}, iter: {current_iter}')
    data_timer, iter_timer = AvgTimer(), AvgTimer()
    start_time = time.time()

    for epoch in range(start_epoch, total_epochs + 1):

        train_sampler.set_epoch(epoch)
        prefetcher.reset()
        train_data = prefetcher.next()

        while train_data is not None:
            data_timer.record()
            # str_time = time.time()
            current_iter += 1
            if current_iter > total_iters:
                break
            # update learning rate
            model.update_learning_rate(current_iter, warmup_iter=opt['train'].get('warmup_iter', -1))
            # training
            model.feed_data(train_data)
            dump_opt = opt['train'].get('dump_train_data_16bit', {})
            if dump_opt.get('enabled', False) and current_iter <= dump_opt.get('max_iter', total_iters):
                dump_root = osp.join(
                    opt['path']['experiments_root'], dump_opt.get('subdir', 'train_data_16bit'))
                dump_dir = dump_train_data_16bit(
                    model, dump_root, current_iter, dump_opt.get('white_level', 4095))
                logger.info(f'Dumped training LQ/GT uint16 data to {dump_dir}')
            model.optimize_parameters(epoch, current_iter)
            iter_timer.record()
            if current_iter == 1:
                # reset start time in msg_logger for more accurate eta_time
                # not work in resume mode
                msg_logger.reset_start_time()
            # log
            if current_iter % opt['logger']['print_freq'] == 0:
                log_vars = {'epoch': epoch, 'iter': current_iter}
                log_vars.update({'lrs': model.get_current_learning_rate()})
                log_vars.update({'time': iter_timer.get_avg_time(), 'data_time': data_timer.get_avg_time()})
                log_vars.update(model.get_current_log())
                msg_logger(log_vars)

            # save models and training states
            if current_iter % opt['logger']['save_checkpoint_freq'] == 0:
                logger.info('Saving models and training states.')
                model.save(epoch, current_iter)

            # validation
            if opt.get('val') is not None and (current_iter % opt['val']['val_freq'] == 0):
                if len(val_loaders) > 1:
                    logger.warning('Multiple validation datasets are *only* supported by SRModel.')
                for val_loader in val_loaders:
                    model.validation(val_loader, current_iter, tb_logger, opt['val']['save_img'])
            # end_time = time.time()
            # print('train', end_time - str_time)
            data_timer.start()
            iter_timer.start()
            train_data = prefetcher.next()
        # end of iter

    # end of epoch

    consumed_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    logger.info(f'End of training. Time consumed: {consumed_time}')
    logger.info('Save the latest model.')
    model.save(epoch=-1, current_iter=-1)  # -1 stands for the latest
    if opt.get('val') is not None:
        for val_loader in val_loaders:
            model.validation(val_loader, current_iter, tb_logger, opt['val']['save_img'])
    if tb_logger:
        tb_logger.close()

if __name__ == '__main__':
    root_path = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir))
    train_pipeline(root_path)
