import os
import logging
from datetime import datetime

from tools.load_data import get_device, load_data
from experiment import run_experiments
from optim.utils import MetaData
from tools.load_imagenet_parquet import load_ImageNetTiny
from tools.util_experiments import initialise_experiments_by_mask, load_resnet, get_extra_params,\
    mask_netline, mask_dz, mask_lookahead, mask_leap, mask_sgd
from tools.param_set import ParamSet
from tools.util_optimisers import clone_resnet18v2, clone_resnet34v2

device = get_device()

# =====================
import sys 
from pathlib import Path

all_exp = [mask_netline, mask_dz, mask_lookahead, mask_leap, mask_sgd]

if __name__ == '__main__' and Path(sys.argv[0]).stem not in {"ipython", "ipython3", "ipykernel_launcher"}:
    run_test = int(sys.argv[1])

if 'run_test' in locals():
    os.makedirs(".data_experiments", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

param_set = ParamSet()
#Default and short experiments
param_set.add_set(\
    ParamSet.default_key,\
    ParamSet.params(lr1 = 5e-5, lr_max = 0.02, linearity_coeff = 0.1, momentum = 0.9, weight_decay = 5e-3, sigma_coeff = 0.08, la_steps=5, la_alpha=1.0)\
)

#100/200-epoch netline experiments with lookahead=off
param_set.add_set(\
    ParamSet.key(exps=[101, 111, 121, 131, 141], epochs=[100, 200], opts=[mask_netline, mask_dz]),\
    ParamSet.params(lr1 = 5e-5, lr_max = 0.05, linearity_coeff = 0.1, momentum = 0.9, weight_decay = 1e-3, sigma_coeff = 0., la_steps=0., la_alpha=1.0)\
)
#100/200-epoch non-netline experiments with lookahead=off
param_set.add_set(\
    ParamSet.key(exps=[101, 111, 121, 131, 141], epochs=[100, 200], opts=[mask_leap, mask_sgd]),\
    ParamSet.params(lr1 = 5e-5, lr_max = 0.1, linearity_coeff = 0., momentum = 0.9, weight_decay = 5e-4, sigma_coeff = 0.8, la_steps=0., la_alpha=1.0)\
)
#100/200-epoch non-netline experiments with lookahead=on
param_set.add_set(\
    ParamSet.key(exps=[101, 111, 121, 131, 141], epochs=[100, 200], opts=[mask_lookahead]),\
    ParamSet.params(lr1 = 5e-5, lr_max = 0.1, linearity_coeff = 0., momentum = 0.9, weight_decay = 5e-4, sigma_coeff = 0.8, la_steps=5, la_alpha=0.8)\
)

#50-epoch netline tinyImageNet with lookahead=off
param_set.add_set(\
    ParamSet.key(exps=[151], epochs=[50, 75, 100], opts=[mask_netline, mask_dz]),\
    ParamSet.params(lr1 = 5e-5, lr_max = 0.025, linearity_coeff = 0.1, momentum = 0.9, weight_decay = 2e-4, sigma_coeff = 0., la_steps=0., la_alpha=1.0)\
)
#50-epoch non-netline tinyImageNet with lookahead=off
param_set.add_set(\
    ParamSet.key(exps=[151], epochs=[50, 75, 100], opts=[mask_leap, mask_sgd]),\
    ParamSet.params(lr1 = 5e-5, lr_max = 0.025, linearity_coeff = 0., momentum = 0.9, weight_decay = 2e-4, sigma_coeff = 0.8, la_steps=0., la_alpha=1.0)\
)
#50-epoch non-netline tinyImageNet with lookahead=on
param_set.add_set(\
    ParamSet.key(exps=[151], epochs=[50, 75, 100], opts=[mask_lookahead]),\
    ParamSet.params(lr1 = 5e-5, lr_max = 0.025, linearity_coeff = 0., momentum = 0.9, weight_decay = 2e-4, sigma_coeff = 0.8, la_steps=5, la_alpha=0.8)\
)

#Exp100 RESNET18/CIFAR10 with lookahead on
if 'run_test' in locals() and run_test == 100:

    job_nr_str, EPOCHS_PER_EXPERIMENT, mask_exp, manual_seed = get_extra_params(sys.argv)
    logging.basicConfig(filename=f"logs/exp100_{job_nr_str}.log", level=logging.INFO, format="%(levelname)s: %(asctime)s %(message)s")

    meta = MetaData(output_dim=10, device=device)
    train_dl, test_dl = load_data('CIFAR10', manual_seed = manual_seed)
    model = load_resnet('R18D10', net_num = manual_seed).to(device)

    print(f"Experiment_100 RESNET18/CIFAR10/{EPOCHS_PER_EXPERIMENT} epochs №{job_nr_str} with manual_seed={manual_seed} "+
          f"started at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")
    for curr_exp in all_exp:
        if mask_exp & curr_exp > 0:
            exps = initialise_experiments_by_mask(model, meta, EPOCHS_PER_EXPERIMENT, param_set, 100, curr_exp, fn_clone = clone_resnet18v2)
            run_experiments(train_dl, test_dl, exps, num_epochs=EPOCHS_PER_EXPERIMENT)
    print(f"Experiment {job_nr_str} finished at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")

#Exp101 RESNET18/CIFAR10 with lookahead off
if 'run_test' in locals() and run_test == 101:
    la_alpha = 1.0

    job_nr_str, EPOCHS_PER_EXPERIMENT, mask_exp, manual_seed = get_extra_params(sys.argv)
    logging.basicConfig(filename=f"logs/exp101_{job_nr_str}.log", level=logging.INFO, format="%(levelname)s: %(asctime)s %(message)s")

    meta = MetaData(output_dim=10, device=device)
    train_dl, test_dl = load_data('CIFAR10', manual_seed = manual_seed)
    model = load_resnet('R18D10', net_num = manual_seed).to(device)

    print(f"Experiment_101 RESNET18/CIFAR10/{EPOCHS_PER_EXPERIMENT} epochs №{job_nr_str} with manual_seed={manual_seed} "+
          f"started at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")
    for curr_exp in all_exp:
        if mask_exp & curr_exp > 0:
            exps = initialise_experiments_by_mask(model, meta, EPOCHS_PER_EXPERIMENT, param_set, 101, curr_exp, fn_clone = clone_resnet18v2)
            run_experiments(train_dl, test_dl, exps, num_epochs=EPOCHS_PER_EXPERIMENT)
    print(f"Experiment {job_nr_str} finished at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")

#Exp110 RESNET18/CIFAR100 with lookahead on
if 'run_test' in locals() and run_test == 110:

    job_nr_str, EPOCHS_PER_EXPERIMENT, mask_exp, manual_seed = get_extra_params(sys.argv)
    logging.basicConfig(filename=f"logs/exp110_{job_nr_str}.log", level=logging.INFO, format="%(levelname)s: %(asctime)s %(message)s")

    meta = MetaData(output_dim=100, device=device)
    train_dl, test_dl = load_data('CIFAR100', manual_seed = manual_seed)
    model = load_resnet('R18D100', net_num = manual_seed).to(device)

    print(f"Experiment_110 RESNET18/CIFAR100/{EPOCHS_PER_EXPERIMENT} epochs №{job_nr_str} with manual_seed={manual_seed} "+
          f"started at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")
    for curr_exp in all_exp:
        if mask_exp & curr_exp > 0:
            exps = initialise_experiments_by_mask(model, meta, EPOCHS_PER_EXPERIMENT, param_set, 110, curr_exp, fn_clone = clone_resnet18v2)
            run_experiments(train_dl, test_dl, exps, num_epochs=EPOCHS_PER_EXPERIMENT)
    print(f"Experiment {job_nr_str} finished at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")

#Exp111 RESNET18/CIFAR100 with lookahead off
if 'run_test' in locals() and run_test == 111:
    la_alpha = 1.0

    job_nr_str, EPOCHS_PER_EXPERIMENT, mask_exp, manual_seed = get_extra_params(sys.argv)
    logging.basicConfig(filename=f"logs/exp111_{job_nr_str}.log", level=logging.INFO, format="%(levelname)s: %(asctime)s %(message)s")

    meta = MetaData(output_dim=100, device=device)
    train_dl, test_dl = load_data('CIFAR100', manual_seed = manual_seed)
    model = load_resnet('R18D100', net_num = manual_seed).to(device)

    print(f"Experiment_111 RESNET18/CIFAR100/{EPOCHS_PER_EXPERIMENT} epochs №{job_nr_str} with manual_seed={manual_seed} "+
          f"started at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")
    for curr_exp in all_exp:
        if mask_exp & curr_exp > 0:
            exps = initialise_experiments_by_mask(model, meta, EPOCHS_PER_EXPERIMENT, param_set, 111, curr_exp, fn_clone = clone_resnet18v2)
            run_experiments(train_dl, test_dl, exps, num_epochs=EPOCHS_PER_EXPERIMENT)
    print(f"Experiment {job_nr_str} finished at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")

#Exp120 RESNET34/CIFAR10 with lookahead on
if 'run_test' in locals() and run_test == 120:

    job_nr_str, EPOCHS_PER_EXPERIMENT, mask_exp, manual_seed = get_extra_params(sys.argv)
    logging.basicConfig(filename=f"logs/exp120_{job_nr_str}.log", level=logging.INFO, format="%(levelname)s: %(asctime)s %(message)s")

    meta = MetaData(output_dim=10, device=device)
    train_dl, test_dl = load_data('CIFAR10', manual_seed = manual_seed)
    model = load_resnet('R34D10', net_num = manual_seed).to(device)

    print(f"Experiment_120 RESNET34/CIFAR10/{EPOCHS_PER_EXPERIMENT} epochs №{job_nr_str} with manual_seed={manual_seed} "+
          f"started at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")
    for curr_exp in all_exp:
        if mask_exp & curr_exp > 0:
            exps = initialise_experiments_by_mask(model, meta, EPOCHS_PER_EXPERIMENT, param_set, 120, curr_exp, fn_clone = clone_resnet34v2)
            run_experiments(train_dl, test_dl, exps, num_epochs=EPOCHS_PER_EXPERIMENT)
    print(f"Experiment {job_nr_str} finished at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")

#Exp121 RESNET34/CIFAR10 with lookahead off
if 'run_test' in locals() and run_test == 121:

    job_nr_str, EPOCHS_PER_EXPERIMENT, mask_exp, manual_seed = get_extra_params(sys.argv)
    logging.basicConfig(filename=f"logs/exp121_{job_nr_str}.log", level=logging.INFO, format="%(levelname)s: %(asctime)s %(message)s")

    meta = MetaData(output_dim=10, device=device)
    train_dl, test_dl = load_data('CIFAR10', manual_seed = manual_seed)
    model = load_resnet('R34D10', net_num = manual_seed).to(device)

    print(f"Experiment_121 RESNET34/CIFAR10/{EPOCHS_PER_EXPERIMENT} epochs №{job_nr_str} with manual_seed={manual_seed} "+
          f"started at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")
    for curr_exp in all_exp:
        if mask_exp & curr_exp > 0:
            exps = initialise_experiments_by_mask(model, meta, EPOCHS_PER_EXPERIMENT, param_set, 121, curr_exp, fn_clone = clone_resnet34v2)
            run_experiments(train_dl, test_dl, exps, num_epochs=EPOCHS_PER_EXPERIMENT)
    print(f"Experiment {job_nr_str} finished at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")

#Exp130 RESNET34/CIFAR100 with lookahead on
if 'run_test' in locals() and run_test == 130:

    job_nr_str, EPOCHS_PER_EXPERIMENT, mask_exp, manual_seed = get_extra_params(sys.argv)
    logging.basicConfig(filename=f"logs/exp130_{job_nr_str}.log", level=logging.INFO, format="%(levelname)s: %(asctime)s %(message)s")

    meta = MetaData(output_dim=100, device=device)
    train_dl, test_dl = load_data('CIFAR100', manual_seed = manual_seed)
    model = load_resnet('R34D100', net_num = manual_seed).to(device)

    print(f"Experiment_130 RESNET34/CIFAR100/{EPOCHS_PER_EXPERIMENT} epochs №{job_nr_str} with manual_seed={manual_seed} "+
          f"started at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")

    for curr_exp in all_exp:
        if mask_exp & curr_exp > 0:
            exps = initialise_experiments_by_mask(model, meta, EPOCHS_PER_EXPERIMENT, param_set, 130, curr_exp, fn_clone = clone_resnet34v2)
            run_experiments(train_dl, test_dl, exps, num_epochs=EPOCHS_PER_EXPERIMENT)
    print(f"Experiment {job_nr_str} finished at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")

#Exp131 RESNET34/CIFAR100 with lookahead off
if 'run_test' in locals() and run_test == 131:
    la_alpha = 1.0

    job_nr_str, EPOCHS_PER_EXPERIMENT, mask_exp, manual_seed = get_extra_params(sys.argv)
    logging.basicConfig(filename=f"logs/exp131_{job_nr_str}.log", level=logging.INFO, format="%(levelname)s: %(asctime)s %(message)s")

    meta = MetaData(output_dim=100, device=device)
    train_dl, test_dl = load_data('CIFAR100', manual_seed = manual_seed)
    model = load_resnet('R34D100', net_num = manual_seed).to(device)

    print(f"Experiment_131 RESNET34/CIFAR100/{EPOCHS_PER_EXPERIMENT} epochs №{job_nr_str} with manual_seed={manual_seed} "+
          f"started at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")
    for curr_exp in all_exp:
        if mask_exp & curr_exp > 0:
            exps = initialise_experiments_by_mask(model, meta, EPOCHS_PER_EXPERIMENT, param_set, 131, curr_exp, fn_clone = clone_resnet34v2)
            run_experiments(train_dl, test_dl, exps, num_epochs=EPOCHS_PER_EXPERIMENT)
    print(f"Experiment {job_nr_str} finished at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")

#Exp141 RESNET18/SVHN with lookahead on
if 'run_test' in locals() and run_test == 141:
    la_alpha = 1.0

    job_nr_str, EPOCHS_PER_EXPERIMENT, mask_exp, manual_seed = get_extra_params(sys.argv)
    logging.basicConfig(filename=f"logs/exp141_{job_nr_str}.log", level=logging.INFO, format="%(levelname)s: %(asctime)s %(message)s")

    meta = MetaData(output_dim=10, device=device)
    train_dl, test_dl = load_data('SVHN', manual_seed = manual_seed)
    model = load_resnet('R18D10', net_num = manual_seed).to(device)

    print(f"Experiment_141 RESNET18/SVHN/{EPOCHS_PER_EXPERIMENT} epochs №{job_nr_str} with manual_seed={manual_seed} "+
          f"started at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")
    for curr_exp in all_exp:
        if mask_exp & curr_exp > 0:
            exps = initialise_experiments_by_mask(model, meta, EPOCHS_PER_EXPERIMENT, param_set, 141, curr_exp, fn_clone = clone_resnet18v2)
            run_experiments(train_dl, test_dl, exps, num_epochs=EPOCHS_PER_EXPERIMENT)
    print(f"Experiment {job_nr_str} finished at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")

#Exp151 RESNET18/TinyImageNet with lookahead off
if 'run_test' in locals() and run_test == 151:
    la_alpha = 1.0

    job_nr_str, EPOCHS_PER_EXPERIMENT, mask_exp, manual_seed = get_extra_params(sys.argv)
    logging.basicConfig(filename=f"logs/exp151_{job_nr_str}.log", level=logging.INFO, format="%(levelname)s: %(asctime)s %(message)s")

    meta = MetaData(output_dim=200, device=device)
    train_dl, test_dl = load_ImageNetTiny(manual_seed = manual_seed)
    model = load_resnet('R18D200', net_num = manual_seed).to(device)

    print(f"Experiment_151 RESNET18/TinyImageNet/{EPOCHS_PER_EXPERIMENT} epochs №{job_nr_str} with manual_seed={manual_seed} "+
          f"started at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")

    for curr_exp in all_exp:
        if mask_exp & curr_exp > 0:
            exps = initialise_experiments_by_mask(model, meta, EPOCHS_PER_EXPERIMENT, param_set, 151, curr_exp, fn_clone = clone_resnet18v2)
            run_experiments(train_dl, test_dl, exps, num_epochs=EPOCHS_PER_EXPERIMENT)
    print(f"Experiment {job_nr_str} finished at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")
