from datetime import datetime
import os
import yaml
import random
from argparse import ArgumentParser
import math
from tqdm import tqdm
import numpy as np

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
from models import FNO3d

from train_utils.losses import LpLoss, PINO_loss3d, get_forcing
from train_utils.datasets import KFDataset, KFaDataset, sample_data
from train_utils.utils import save_ckpt, count_params, dict2str

try:
    import wandb
except ImportError:
    wandb = None

@torch.no_grad()
def eval_ns(model, val_loader, criterion, device):
    model.eval()
    val_err = []
    for u, a in val_loader:
        u = u.to(device).unsqueeze(-1)   # (B, X, Y, T_u, 1)
        a = a.to(device)

        out = model(a)                   # (B, X, Y, T_out, 1)

        # ----- MATCH TIME DIMENSIONS -----
        T = min(u.shape[-2], out.shape[-2])
        u   = u[..., :T, :]
        out = out[..., :T, :]

        print("-------------------------------------------------")
        print("u shape:  ", u.shape)
        print("out shape:", out.shape)
        print("-------------------------------------------------")

        assert out.shape == u.shape, f"Eval mismatch: out={out.shape}, u={u.shape}"

        val_loss = criterion(out, u)
        val_err.append(val_loss.item())

    N = len(val_loader)
    avg_err = np.mean(val_err)
    std_err = np.std(val_err, ddof=1) / np.sqrt(N)
    return avg_err, std_err



def train_ns(model,
             train_u_loader,
             train_a_loader,
             val_loader,
             optimizer,
             scheduler,
             device, config, args):

    start_iter = config['train']['start_iter']
    v = 1 / config['data']['Re']
    t_duration = config['data']['t_duration']
    save_step = config['train']['save_step']

    eval_step = config['train']['eval_step']
    ic_weight = config['train']['ic_loss']
    f_weight = config['train']['f_loss']
    xy_weight = config['train']['xy_loss']

    base_dir = os.path.join('exp', config['log']['logdir'])
    ckpt_dir = os.path.join(base_dir, 'ckpts')
    os.makedirs(ckpt_dir, exist_ok=True)

    lploss = LpLoss(size_average=True)

    S = config['data']['pde_res'][0]
    forcing = get_forcing(S).to(device)

    u_loader = sample_data(train_u_loader)
    a_loader = sample_data(train_a_loader)

    print("\n===== DEBUG: MODEL INFO =====")
    print("Model:", model.__class__.__name__)
    print("Model parameters:", sum(p.numel() for p in model.parameters()))
    print("==============================\n")

    pbar = range(start_iter, config['train']['num_iter'])
    if args.tqdm:
        pbar = tqdm(pbar, dynamic_ncols=True, smoothing=0.2)

    for e in pbar:
        log_dict = {}

        optimizer.zero_grad()

        # --------------------------
        # DATA LOSS DEBUGGING
        # --------------------------
        if xy_weight > 0:
            u, a_in = next(u_loader)
            u = u.to(device)
            a_in = a_in.to(device)

            out = model(a_in)
            u = u.unsqueeze(-1)                  # (B,128,128,129,1)
            # --- MATCH TIME DIMS SAFELY ---
            T = min(out.shape[-2], u.shape[-2])  
            out = out[..., :T, :]
            u   = u[..., :T, :]
            # --- PRINT SHAPES ---
            print("\n=== DEBUG SHAPES (ITER {}) ===".format(e))
            print("a_in shape: ", tuple(a_in.shape))
            print("u shape:     ", tuple(u.shape))
            print("out shape:   ", tuple(out.shape))

            # Check for mismatch
            if out.shape != u.shape:
                print("\n!!! SHAPE MISMATCH DETECTED !!!")
                print("Expected out.shape == u.shape")
                print("out.shape =", tuple(out.shape))
                print("u.shape   =", tuple(u.shape))
                print("==================================\n")

            data_loss = lploss(out, u)
        else:
            data_loss = torch.zeros(1, device=device)

        # --------------------------
        # PDE LOSS DEBUGGING
        # --------------------------
        if f_weight != 0:
            a = next(a_loader).to(device)
            out_pde = model(a)

            print("\n=== DEBUG: PDE FORWARD ===")
            print("a for PDE shape:", tuple(a.shape))
            print("out_pde shape:  ", tuple(out_pde.shape))

            # Check IC slice extraction
            try:
                u0 = a[:, :, :, 0, -1]
                print("u0 (IC) shape:", tuple(u0.shape))
            except Exception as ex:
                print("\n!!! ERROR FORMING u0 (IC) !!!")
                print("a shape:", a.shape)
                print("Indexing used: a[:, :, :, 0, -1]")
                print("Error:", ex)
                raise

            # Compute PDE losses
            try:
                loss_ic, loss_f = PINO_loss3d(out_pde, u0, forcing, v, t_duration)
            except Exception as ex:
                print("\n!!! PDE LOSS SHAPE ERROR !!!")
                print("out_pde shape:", tuple(out_pde.shape))
                print("u0 shape:     ", tuple(u0.shape))
                print("forcing shape:", tuple(forcing.shape))
                print("Error:", ex)
                raise

            log_dict['IC'] = float(loss_ic)
            log_dict['PDE'] = float(loss_f)
        else:
            loss_ic = loss_f = 0.0

        loss = data_loss * xy_weight + loss_f * f_weight + loss_ic * ic_weight

        loss.backward()
        optimizer.step()
        scheduler.step()

        log_dict['train loss'] = float(loss)
        log_dict['data'] = float(data_loss)

        if e % eval_step == 0:
            eval_err, std_err = eval_ns(model, val_loader, lploss, device)
            log_dict['val error'] = eval_err

        if args.tqdm:
            pbar.set_description(dict2str(log_dict))

        if e % save_step == 0 and e > 0:
            ckpt_path = os.path.join(ckpt_dir, f'model-{e}.pt')
            save_ckpt(ckpt_path, model, optimizer, scheduler)



def subprocess(args):
    with open(args.config, 'r') as f:
        config = yaml.load(f, yaml.FullLoader)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # set random seed
    config['seed'] = args.seed
    seed = args.seed
    torch.manual_seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # create model
    print('Creating model...')
    model = FNO3d(modes1=config['model']['modes1'],
                  modes2=config['model']['modes2'],
                  modes3=config['model']['modes3'],
                  fc_dim=config['model']['fc_dim'],
                  layers=config['model']['layers'],
                  act=config['model']['act'],
                  pad_ratio=config['model']['pad_ratio']).to(device)
    num_params = count_params(model)
    config['num_params'] = num_params
    print(f'Number of parameters: {num_params}')

    if args.ckpt:
        ckpt_path = args.ckpt
        ckpt = torch.load(ckpt_path)
        model.load_state_dict(ckpt['model'])
        print('Weights loaded from %s' % ckpt_path)

    if args.test:
        batchsize = config['test']['batchsize']
        testset = KFDataset(paths=config['data']['paths'],
                            raw_res=config['data']['raw_res'],
                            data_res=config['test']['data_res'],
                            pde_res=config['test']['data_res'],
                            n_samples=config['data']['n_test_samples'],
                            offset=config['data']['testoffset'],
                            t_duration=config['data']['t_duration'])
        testloader = DataLoader(testset, batch_size=batchsize, num_workers=4)
        criterion = LpLoss()
        test_err, std_err = eval_ns(model, testloader, criterion, device)
        print(f'Averaged test relative L2 error: {test_err}; Standard error: {std_err}')
    else:
        # training set
        batchsize = config['train']['batchsize']
        print("Here")
        u_set = KFDataset(paths=config['data']['paths'],
                          raw_res=config['data']['raw_res'],
                          data_res=config['data']['data_res'],
                          pde_res=config['data']['data_res'],
                          n_samples=config['data']['n_data_samples'],
                          offset=config['data']['offset'],
                          t_duration=config['data']['t_duration'])
        u_loader = DataLoader(u_set, batch_size=batchsize, num_workers=4, shuffle=True)

        a_set = KFaDataset(paths=config['data']['paths'],
                           raw_res=config['data']['raw_res'],
                           pde_res=config['data']['pde_res'],
                           n_samples=config['data']['n_a_samples'],
                           offset=config['data']['a_offset'],
                           t_duration=config['data']['t_duration'])
        a_loader = DataLoader(a_set, batch_size=batchsize, num_workers=4, shuffle=True)

        valset = KFDataset(paths=config['data']['paths'],
                           raw_res=config['data']['raw_res'],
                           data_res=config['test']['data_res'],
                           pde_res=config['test']['data_res'],
                           n_samples=config['data']['n_test_samples'],
                           offset=config['data']['testoffset'],
                           t_duration=config['data']['t_duration'])
        val_loader = DataLoader(valset, batch_size=batchsize, num_workers=4)
        print(f'Train set: {len(u_set)}; Test set: {len(valset)}; IC set: {len(a_set)}')
        optimizer = Adam(model.parameters(), lr=config['train']['base_lr'])
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,
                                                         milestones=config['train']['milestones'],
                                                         gamma=config['train']['scheduler_gamma'])
        
        if args.ckpt:
            ckpt = torch.load(ckpt_path)
            optimizer.load_state_dict(ckpt['optim'])
            scheduler.load_state_dict(ckpt['scheduler'])
            config['train']['start_iter'] = scheduler.last_epoch
        train_ns(model,
                 u_loader, a_loader,
                 val_loader,
                 optimizer, scheduler,
                 device,
                 config, args)
    print('Done!')

if __name__ == '__main__':

    torch.backends.cudnn.benchmark = True
    parser = ArgumentParser(description='Basic paser')
    parser.add_argument('--config', type=str, help='Path to the configuration file')

    parser.add_argument('--log', action='store_true', help='Turn on the wandb')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--ckpt', type=str, default=None)
    parser.add_argument('--test', action='store_true', help='Test')
    parser.add_argument('--tqdm', action='store_true', help='Turn on the tqdm')

    args = parser.parse_args()
    if args.seed is None:
        args.seed = random.randint(0, 100000)
    subprocess(args)