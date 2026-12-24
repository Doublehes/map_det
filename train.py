import os
import sys
import time
import random
import argparse
import pprint
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR, MultiStepLR, LinearLR, SequentialLR,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.dataset import MapTRDataset, collate_fn
from data.planning_utils import PlanningCommandSampler, resolve_planning_enabled
from models.maptr import MapTR
from models.planning_head import check_planning_missing_keys
from eval import run_eval
from torch.utils.tensorboard import SummaryWriter
from utils.timer import Timer
from utils.device import (
    is_npu, synchronize, setup_worker_threads, amp_context, build_grad_scaler,
)

def _get_lr_str(optimizer):
    lrs = sorted(set(round(g['lr'], 8) for g in optimizer.param_groups))
    return 'lr=' + ', '.join(f'{lr:.2e}' for lr in lrs)


def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, 'npu') and torch.npu.is_available():
        torch.npu.manual_seed_all(seed)


def _to_plain(obj):
    """递归转换 AttrDict/tuple → 可 repr 的结构 (torch.device → str)"""
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, torch.device):
        return str(obj)
    if isinstance(obj, tuple):
        return tuple(_to_plain(v) for v in obj)
    if isinstance(obj, list):
        return [_to_plain(v) for v in obj]
    return obj


def dump_config(cfg, src_path, work_dir):
    """将解析后的完整配置 (含继承字段) 序列化为可重新加载的 config.py 写入 work_dir"""
    os.makedirs(work_dir, exist_ok=True)
    body = pprint.pformat(_to_plain(cfg), width=120, sort_dicts=False)
    content = '\n'.join([
        '# ===== 解析后的完整配置 (含继承字段) =====',
        f'# 原始配置: {os.path.abspath(src_path)}',
        '# 自动生成, 可被 load_config 重新加载',
        '',
        'import torch',
        'from configs.default import AttrDict',
        '',
        'def _from_dict(d):',
        '    return AttrDict({k: (_from_dict(v) if isinstance(v, dict) else v) for k, v in d.items()})',
        '',
        'config_default = _from_dict(',
        body,
        ')',
        '',
        'config_default.device = torch.device(config_default.device)',
        '',
    ])
    with open(os.path.join(work_dir, 'config.py'), 'w', encoding='utf-8') as f:
        f.write(content)
    print(f'[配置] 已保存解析后的完整配置到: {os.path.join(work_dir, "config.py")}')


def build_optimizer(model, cfg):
    param_groups = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lr_mult = cfg.backbone_lr_mult if 'backbone' in name else 1.0
        param_groups.append({
            'params': [param],
            'lr': cfg.lr * lr_mult,
            'weight_decay': cfg.weight_decay,
        })
    return AdamW(param_groups, lr=cfg.lr, weight_decay=cfg.weight_decay)


def _worker_init_fn(num_threads, seed=None):
    def _init(worker_id):
        setup_worker_threads(num_threads)
        if seed is not None:
            worker_seed = int(seed) + worker_id
            random.seed(worker_seed)
            np.random.seed(worker_seed)
            torch.manual_seed(worker_seed)
    return _init


def train_one_epoch(model, loader, optimizer, scheduler, epoch, cfg, writer=None,
                    global_step=0, amp_enabled=False, amp_dtype='float16', scaler=None):
    model.train()
    # 分层采样器: 每 epoch 重派生采样索引 (仅当 sampler 实现 set_epoch)
    if hasattr(loader, 'sampler') and hasattr(loader.sampler, 'set_epoch'):
        loader.sampler.set_epoch(epoch)
    total_loss = total_cls_loss = total_reg_loss = total_seg_loss = total_heatmap_loss = 0.0
    total_aux_cls_loss = total_aux_reg_loss = 0.0

    data_times, model_times = [], []
    epoch_start = time.time()

    t_data = time.time()
    for batch_idx, batch in enumerate(loader):
        
        imgs = batch['imgs'].to(cfg.device)
        intrinsics = batch['intrinsics'].to(cfg.device)
        extrinsics = batch['extrinsics'].to(cfg.device)

        t_model = time.time()
        with amp_context(cfg.device, amp_enabled, amp_dtype):
            cls_scores, reg_preds, seg_preds, heatmap_pred, _ = model(
                imgs, intrinsics, extrinsics, batch=batch, return_all_layers=True)

            batch_cpu = {k: v for k, v in batch.items() if k not in ['imgs', 'intrinsics', 'extrinsics']}

            loss_dict = model.compute_loss(
                cls_scores, reg_preds, seg_preds, batch_cpu, heatmap_pred=heatmap_pred)
            loss = sum(loss_dict.values())

        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_max_norm)
            optimizer.step()
        if is_npu(cfg.device):
            synchronize(cfg.device)   # NPU 异步执行, 计时前同步; CUDA 路径保持原样
        t_end = time.time()

        data_times.append(t_model - t_data)
        model_times.append(t_end - t_model)

        total_loss += loss.item()
        total_cls_loss += loss_dict.get('cls_loss', torch.tensor(0.0)).item()
        total_reg_loss += loss_dict.get('reg_loss', torch.tensor(0.0)).item()
        total_seg_loss += loss_dict.get('seg_loss', torch.tensor(0.0)).item() + loss_dict.get('dice_loss', torch.tensor(0.0)).item()
        total_heatmap_loss += loss_dict.get('heatmap_loss', torch.tensor(0.0)).item()
        total_aux_cls_loss += loss_dict.get('aux_cls_loss', torch.tensor(0.0)).item()
        total_aux_reg_loss += loss_dict.get('aux_reg_loss', torch.tensor(0.0)).item()
        plan_terms = ('planning_cls_loss', 'planning_reg_loss', 'planning_status_loss',
                      'cmd_loss', 'planning_div_loss')
        has_plan = any(k in loss_dict for k in plan_terms)

        if writer is not None:
            writer.add_scalar('loss/total', loss.item(), global_step)
            writer.add_scalar('loss/cls', loss_dict.get('cls_loss', 0), global_step)
            writer.add_scalar('loss/reg', loss_dict.get('reg_loss', 0), global_step)
            writer.add_scalar('loss/seg', loss_dict.get('seg_loss', 0), global_step)
            writer.add_scalar('loss/dice', loss_dict.get('dice_loss', 0), global_step)
            writer.add_scalar('loss/heatmap', loss_dict.get('heatmap_loss', 0), global_step)
            writer.add_scalar('loss/aux_cls', loss_dict.get('aux_cls_loss', 0), global_step)
            writer.add_scalar('loss/aux_reg', loss_dict.get('aux_reg_loss', 0), global_step)
            if has_plan:
                for k in plan_terms:
                    writer.add_scalar(f'loss/{k}', loss_dict.get(k, 0), global_step)
            writer.add_scalar('lr', optimizer.param_groups[0]['lr'], global_step)
        global_step += 1

        if batch_idx % 50 == 0:
            avg_data = sum(data_times[-50:]) / min(len(data_times), 50)
            avg_model = sum(model_times[-50:]) / min(len(model_times), 50)
            iter_time = avg_data + avg_model
            iters_done = epoch * len(loader) + batch_idx + 1
            iters_total = cfg.num_epochs * len(loader)
            eta = (iters_total - iters_done) * iter_time
            line_loss = '' if 'cls_loss' not in loss_dict else f'cls={loss_dict.get("cls_loss",0):.4f} reg={loss_dict.get("reg_loss",0):.4f} '

            if model.head is not None:
                cls_list = model.head.last_layer_cls_losses or []
                reg_list = model.head.last_layer_reg_losses or []
                layer_str = '  '.join(
                    f'L{l}: cls={c.item():.4f} reg={r.item():.4f}'
                    for l, (c, r) in enumerate(zip(cls_list, reg_list))
                    if c is not None)
            else:
                layer_str = ''
        
            plan_str = ''
            if has_plan:
                plan_str = ' '.join(
                    f'{k.replace("planning_", "").replace("_loss", "")}={loss_dict.get(k, 0):.4f}'
                    for k in plan_terms) + ' '
            log = (
                f'[E {epoch+1}/{cfg.num_epochs}] [{batch_idx}/{len(loader)}] '
                f'ETA={eta/60:.0f}min '
                f'{_get_lr_str(optimizer)} '
                f'data_t={avg_data:.3f}s '
                f'model_t={avg_model:.3f}s '
                f'loss={loss.item():.4f} '
                f'{line_loss}'
                f'seg={loss_dict.get("seg_loss",0):.4f}+{loss_dict.get("dice_loss",0):.4f} '
                f'heat={loss_dict.get("heatmap_loss",0):.4f} '
                f'aux_cls={loss_dict.get("aux_cls_loss",0):.4f} aux_reg={loss_dict.get("aux_reg_loss",0):.4f} '
                f'{plan_str}'
                f'{layer_str} '
            )
            print(log)

        if scheduler is not None:
            scheduler.step()
        
        t_data = time.time()

    epoch_time = time.time() - epoch_start
    avg_loss = total_loss / len(loader)
    if writer is not None:
        writer.add_scalar('epoch/avg_loss', avg_loss, epoch)
    print(f'[Epoch {epoch+1}] 平均 loss={avg_loss:.4f} {_get_lr_str(optimizer)} 耗时={epoch_time:.0f}s')
    return avg_loss, global_step


def save_checkpoint(model, optimizer, epoch, cfg, save_dir, filename=None):
    os.makedirs(save_dir, exist_ok=True)
    if filename is None:
        filename = f'epoch_{epoch+1}.pth'
    path = os.path.join(save_dir, filename)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, path)
    print(f'[保存] {path}')


def load_pretrained(model, checkpoint_path, cfg, freeze_backbone=False):
    print(f'[预训练] 加载: {checkpoint_path}')
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    state_dict = ckpt.get('model_state_dict', ckpt)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f'  [警告] 缺少的key ({len(missing)}): {missing[:5]}...')
    if unexpected:
        print(f'  [警告] 多余的key ({len(unexpected)}): {unexpected[:5]}...')
    # 预训练加载允许不含规划头 (stage1 ckpt 无 planning_head.* 键); 仅当要求时断言
    check_planning_missing_keys(missing, require_planning_head=False)
    if freeze_backbone:
        for name, param in model.named_parameters():
            if 'backbone' in name:
                param.requires_grad = False
        frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f'  [冻结] backbone {frozen/1e6:.1f}M/{total/1e6:.1f}M 参数已冻结')
    print('  [完成] 预训练权重加载')


def main():
    parser = argparse.ArgumentParser(description='MapTR 道路结构线检测训练')
    parser.add_argument('config', type=str, help='配置文件路径 (所有参数均从 config 读取)')
    args = parser.parse_args()

    from configs.loader import load_config
    cfg = load_config(args.config)

    seed = cfg.get('seed')
    if seed is not None:
        set_seed(int(seed))
        print(f'[seed] {int(seed)}')

    # 未指定 work_dir 时, 以配置文件名为 work_dir
    if not cfg.work_dir:
        cfg.work_dir = os.path.join('./work_dirs', Path(args.config).stem)
        print(f'[工作目录] 未指定 work_dir, 使用配置文件名: {cfg.work_dir}')

    # 保存解析后的完整配置 (含继承字段) 到工作目录
    dump_config(cfg, args.config, cfg.work_dir)

    if cfg.device.type == 'npu':
        torch.npu.set_device(cfg.device)
    print(f'[设备] {cfg.device}')
    print(f'[配置] num_epochs={cfg.num_epochs}, batch_size={cfg.data.batch_size}')
    print(f'[数据] train={cfg.data.train_ann_file}')

    # heatmap head 关闭时跳过软热力图计算 (减少 CPU 开销)
    heatmap_head = cfg.model.get('heatmap_head')
    cfg.data.compute_heatmap = bool(heatmap_head is not None and heatmap_head.get('enabled', True))

    # 规划开关单一数据源: cfg.model.planning_head.enabled → cfg.data.planning_enabled
    planning_enabled = resolve_planning_enabled(cfg.model)
    cfg.data.planning_enabled = planning_enabled
    if planning_enabled:
        fs = cfg.model.planning_head.get('feature_source', 'map')
        print(f'[规划] planning_head enabled, feature_source={fs} '
              f'(non_causal_oracle={cfg.model.planning_head.get("non_causal_oracle", True)})')

    if is_npu(cfg.device) and cfg.get('npu_jit_compile', False):
        torch.npu.set_compile_mode(jit_compile=True)
        print('[NPU] 已开启 jit_compile 图模式')

    train_dataset = MapTRDataset(
        ann_file=cfg.data.train_ann_file,
        data_root=cfg.data.data_root,
        cfg=cfg.data,
        is_train=True,
    )

    val_dataset = MapTRDataset(
        ann_file=cfg.data.val_ann_file,
        data_root=cfg.data.data_root,
        cfg=cfg.data,
        is_train=False,
    )

    worker_init = _worker_init_fn(
        int(cfg.get('worker_num_threads', 1)), cfg.get('seed'))

    generator = None
    if cfg.get('seed') is not None:
        generator = torch.Generator()
        generator.manual_seed(int(cfg.seed))

    train_loader_kwargs = dict(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        collate_fn=collate_fn,
        drop_last=True,
        worker_init_fn=worker_init,
    )
    if planning_enabled:
        # 分层有放回采样器: 与 shuffle=True 互斥, 必须 shuffle=False
        plan_balance = cfg.model.planning_head.get('cmd_balance', [0.70, 0.15, 0.15])
        train_sampler = PlanningCommandSampler(
            train_dataset, balance=plan_balance, seed=cfg.get('seed') or 0)
        train_loader = DataLoader(
            train_dataset, sampler=train_sampler, shuffle=False, **train_loader_kwargs)
        print(f'[规划] 使用 PlanningCommandSampler balance={list(plan_balance)} '
              f'len={len(train_sampler)}')
    else:
        train_loader = DataLoader(
            train_dataset, shuffle=True, generator=generator, **train_loader_kwargs)

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        collate_fn=collate_fn,
        drop_last=False,
        worker_init_fn=worker_init,
    )

    model = MapTR(cfg.model).to(cfg.device)
    # model.bev_encoder.debug_dir = "./debug_bev_porj"
    # print(model)
    start_epoch = 0

    if cfg.pretrained and os.path.exists(cfg.pretrained):
        load_pretrained(model, cfg.pretrained, cfg, cfg.freeze_backbone)

    freeze_modules = getattr(cfg, 'freeze_modules', [])
    if freeze_modules:
        for name, param in model.named_parameters():
            if any(name.startswith(p) for p in freeze_modules):
                param.requires_grad = False
        frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f'[冻结] 模块 {freeze_modules}, {frozen/1e6:.1f}M/{total/1e6:.1f}M 参数冻结')

    optimizer = build_optimizer(model, cfg)

    total_iters = cfg.num_epochs * len(train_loader)
    if cfg.scheduler == 'none':
        scheduler = None
    else:
        if cfg.scheduler == 'step':
            milestones = [m * len(train_loader) for m in cfg.lr_milestones]
            main_lr_scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=cfg.lr_gamma)
        else:
            main_lr_scheduler = CosineAnnealingLR(
                optimizer, T_max=total_iters - cfg.warmup_iters,
                eta_min=cfg.lr * cfg.min_lr_ratio)

        if cfg.warmup_iters > 0:
            warmup_scheduler = LinearLR(
                optimizer, start_factor=cfg.warmup_ratio, total_iters=cfg.warmup_iters)
            scheduler = SequentialLR(
                optimizer, [warmup_scheduler, main_lr_scheduler],
                milestones=[cfg.warmup_iters])
        else:
            scheduler = main_lr_scheduler

    if cfg.resume and os.path.exists(cfg.resume):
        print(f'[恢复] 从 {cfg.resume} 恢复训练')
        checkpoint = torch.load(cfg.resume, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[模型] 总参数: {total_params/1e6:.2f}M, 可训练: {trainable_params/1e6:.2f}M')

    amp_enabled = bool(cfg.get('amp', False))
    amp_dtype = cfg.get('amp_dtype', 'float16')
    scaler = build_grad_scaler(cfg.device, amp_enabled, amp_dtype)
    if amp_enabled:
        print(f'[AMP] 已开启 dtype={amp_dtype}, grad_scaler={scaler is not None}')

    writer = SummaryWriter(log_dir=os.path.join(cfg.work_dir, 'logs'))
    timer = Timer()
    global_step = 0
    for epoch in range(start_epoch, cfg.num_epochs):
        train_loss, global_step = train_one_epoch(
            model, train_loader, optimizer, scheduler, epoch, cfg,
            writer=writer, global_step=global_step,
            amp_enabled=amp_enabled, amp_dtype=amp_dtype, scaler=scaler)
        
        save_checkpoint(model, optimizer, epoch, cfg, cfg.work_dir, filename='latest.pth')
        if (epoch + 1) % cfg.checkpoint_interval == 0:
            save_checkpoint(model, optimizer, epoch, cfg, cfg.work_dir)

        if model.head is not None and cfg.eval_interval > 0 and (epoch + 1) % cfg.eval_interval == 0:
            print(f'\n{"="*50}\n[评测] Epoch {epoch+1}')
            model.eval()
            with timer('评测整体'):
                results, evaluator = run_eval(model, val_loader, cfg, n_workers=4, writer=writer, epoch=epoch)
            model.train()

    writer.close()
    print('[训练完成]')


if __name__ == '__main__':
    main()
