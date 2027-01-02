import os
import logging
import argparse
import importlib
import torch
import torch.distributed as dist
from datetime import datetime
from mmcv import Config, DictAction
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import EpochBasedRunner, build_optimizer, load_checkpoint
from mmdet.apis import set_random_seed
from mmdet.core import DistEvalHook, EvalHook
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from loaders.builder import build_dataloader


def main():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--config', required=True)
    parser.add_argument('--override', nargs='+', action=DictAction)
    parser.add_argument('--work-dir', help='New output directory or resume directory')
    parser.add_argument('--local-rank', '--local_rank', type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    args = parser.parse_args()

    # parse configs
    cfgs = Config.fromfile(args.config)
    if args.override is not None:
        cfgs.merge_from_dict(args.override)

    # register custom module
    importlib.import_module('models')
    importlib.import_module('loaders')

    # MMCV, please shut up
    from mmcv.utils.logging import logger_initialized

    logger_initialized['root'] = logging.Logger(__name__, logging.WARNING)
    logger_initialized['mmcv'] = logging.Logger(__name__, logging.WARNING)
    logger_initialized['mmdet3d'] = logging.Logger(__name__, logging.WARNING)

    # you need GPUs
    assert torch.cuda.is_available()

    # determine local_rank and world_size
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if 'WORLD_SIZE' not in os.environ:
        os.environ['WORLD_SIZE'] = str(args.world_size)

    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    # torchrun with one worker uses the same group sampler as the v3 release.
    distributed = world_size > 1 or ('RANK' in os.environ and bool(cfgs.get('speed_mode')))

    work_dir = args.work_dir or (
        os.path.dirname(cfgs.resume_from)
        if cfgs.resume_from
        else os.path.join('outputs', 'SRCF-UAV', datetime.now().strftime('%Y%m%d-%H%M%S'))
    )
    torch.cuda.set_device(local_rank)
    if distributed:
        dist.init_process_group('nccl', init_method='env://')
        shared = [work_dir]
        dist.broadcast_object_list(shared, src=0)
        work_dir = shared[0]
    if local_rank == 0:
        os.makedirs(work_dir, exist_ok=bool(cfgs.resume_from))
        cfgs.dump(os.path.join(work_dir, 'config.json'))
        logging.basicConfig(
            level=logging.INFO,
            handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(work_dir, 'train.log'))],
        )
    else:
        logging.root.disabled = True

    logging.info('Using GPU: %s' % torch.cuda.get_device_name(local_rank))
    logging.info('Setting random seed: %s', cfgs.seed)
    set_random_seed(cfgs.seed, deterministic=True)

    if cfgs.batch_size < world_size or cfgs.batch_size % world_size:
        raise ValueError('batch_size must be divisible by WORLD_SIZE')

    logging.info('Loading training set from %s' % cfgs.dataset_root)
    train_dataset = build_dataset(cfgs.data.train)
    train_loader = build_dataloader(
        train_dataset,
        samples_per_gpu=cfgs.batch_size // world_size,
        workers_per_gpu=cfgs.data.workers_per_gpu,
        num_gpus=world_size,
        dist=distributed,
        shuffle=True,
        seed=cfgs.seed,
    )

    logging.info('Loading validation set from %s' % cfgs.dataset_root)
    val_dataset = build_dataset(cfgs.data.val)
    val_loader = build_dataloader(
        val_dataset,
        samples_per_gpu=1,
        workers_per_gpu=cfgs.data.workers_per_gpu,
        num_gpus=world_size,
        dist=distributed,
        shuffle=False,
    )

    logging.info('Creating model: %s' % cfgs.model.type)
    if cfgs.get('speed_mode'):
        set_random_seed(cfgs.seed, deterministic=True)
    model = build_model(cfgs.model)
    model.init_weights()
    if cfgs.get('speed_mode'):
        from r50_speed import configure
        configure(model, cfgs.speed_mode)
    model.cuda()
    model.train()

    n_params = sum([p.numel() for p in model.parameters() if p.requires_grad])
    logging.info('Trainable parameters: %d (%.1fM)' % (n_params, n_params / 1e6))
    logging.info('Batch size per GPU: %d' % (cfgs.batch_size // world_size))

    if distributed:
        model = MMDistributedDataParallel(
            model, [local_rank], broadcast_buffers=False, find_unused_parameters=True
        )
    else:
        model = MMDataParallel(model, [0])

    logging.info('Creating optimizer: %s' % cfgs.optimizer.type)
    optimizer = build_optimizer(model, cfgs.optimizer)

    runner = EpochBasedRunner(
        model,
        optimizer=optimizer,
        work_dir=work_dir,
        logger=logging.root,
        max_epochs=cfgs.total_epochs,
        meta=dict(),
    )

    runner.register_lr_hook(cfgs.lr_config)
    runner.register_optimizer_hook(cfgs.optimizer_config)
    runner.register_checkpoint_hook(cfgs.checkpoint_config)
    runner.register_logger_hooks(cfgs.log_config)
    runner.register_timer_hook(dict(type='IterTimerHook'))
    runner.register_custom_hooks(dict(type='DistSamplerSeedHook'))

    if cfgs.eval_config['interval'] > 0:
        hook = DistEvalHook if distributed else EvalHook
        if cfgs.get('keep_best', False):
            from r50_eval import R50Eval, R50SingleEval
            hook = R50Eval if distributed else R50SingleEval
        options = dict(gpu_collect=True) if distributed else {}
        runner.register_hook(hook(val_loader, interval=cfgs.eval_config['interval'], **options))

    if cfgs.resume_from is not None:
        logging.info('Resuming from %s' % cfgs.resume_from)
        runner.resume(cfgs.resume_from)

    elif cfgs.load_from is not None:
        logging.info('Loading checkpoint from %s' % cfgs.load_from)
        if cfgs.revise_keys is not None:
            load_checkpoint(model, cfgs.load_from, map_location='cpu', revise_keys=cfgs.revise_keys)
        else:
            load_checkpoint(
                model,
                cfgs.load_from,
                map_location='cpu',
            )

    if cfgs.get('speed_mode'):
        set_random_seed(cfgs.seed, deterministic=True)
    runner.run([train_loader], [('train', 1)])


if __name__ == '__main__':
    main()
