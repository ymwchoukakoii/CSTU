import os
import sys
import random

# TODO: remove it when basicts can be installed by pip
sys.path.append(os.path.abspath(__file__ + "/../../.."))
import torch
from easydict import EasyDict
from basicts.utils.serialization import load_adj

from .cstu_arch import CSTU
from .cstu_runner import CSTURunner

from .cstu_data import ForecastingDataset
from basicts.data import TimeSeriesForecastingDataset
from basicts.losses import masked_mae
from basicts.utils import load_adj

CFG = EasyDict()

# ================= general ================= #
CFG.DESCRIPTION = "CSTU(PEMS03) configuration"
CFG.RUNNER = CSTURunner
CFG.DATASET_CLS = ForecastingDataset
CFG.DATASET_NAME = "PEMS03"
CFG.DATASET_TYPE = "Traffic flow"
CFG.DATASET_INPUT_LEN = 12
CFG.DATASET_OUTPUT_LEN = 12
CFG.DATASET_ARGS = {
    "seq_len": 288*3
    }
CFG.GPU_NUM = 1

# ================= environment ================= #
CFG.ENV = EasyDict()
CFG.ENV.SEED = 0
CFG.ENV.CUDNN = EasyDict()
CFG.ENV.CUDNN.ENABLED = True

# ================= model ================= #
CFG.MODEL = EasyDict()
CFG.MODEL.NAME = "CSTU"
CFG.MODEL.ARCH = CSTU
adj_mx, _ = load_adj("datasets/" + CFG.DATASET_NAME + "/adj_mx.pkl", "doubletransition")
CFG.MODEL.PARAM = {
    "dataset_name": CFG.DATASET_NAME,
    "pre_trained_tmae_path": "mask_save/TMAE_PEMS03_864.pt",
    "pre_trained_smae_path": "mask_save/SMAE_PEMS03_864.pt",
    "mask_args": {
                    "patch_size":12,
                    "in_channel":1,
                    "embed_dim":96,
                    "num_heads":4,
                    "mlp_ratio":4,
                    "dropout":0.1,
                    "mask_ratio":0.25,
                    "encoder_depth":4,
                    "decoder_depth":1,
                    "mode":"forecasting"
    },
    "backend_args": {
                    "num_nodes" : 358,
                    "supports"  :[torch.tensor(i) for i in adj_mx],     
                    "dropout"   : 0.3,
                    "gcn_bool"  : True,
                    "addaptadj" : True,
                    "aptinit"   : None,
                    "in_dim"    : 2,
                    "out_dim"   : 12,
                    "residual_channels" : 32,
                    "dilation_channels" : 32,
                    "skip_channels"     : 256,
                    "end_channels"      : 512,
                    "kernel_size"       : 2,
                    "blocks"            : 4,
                    "layers"            : 2
    }
}
CFG.MODEL.FROWARD_FEATURES = [0, 1]
CFG.MODEL.TARGET_FEATURES = [0]
CFG.MODEL.DDP_FIND_UNUSED_PARAMETERS = True

# ================= optim ================= #
CFG.TRAIN = EasyDict()
CFG.TRAIN.LOSS =  masked_mae
CFG.TRAIN.OPTIM = EasyDict()
CFG.TRAIN.OPTIM.TYPE = "Adam"
CFG.TRAIN.OPTIM.PARAM= {
    "lr":0.002,
    "weight_decay":1.0e-5,
    "eps":1.0e-8,
}
CFG.TRAIN.LR_SCHEDULER = EasyDict()
CFG.TRAIN.LR_SCHEDULER.TYPE = "MultiStepLR"
CFG.TRAIN.LR_SCHEDULER.PARAM= {
    "milestones":[1, 18, 36, 54, 72],
    "gamma":0.5
}

# ================= train ================= #
CFG.TRAIN.CLIP_GRAD_PARAM = {
    "max_norm": 3.0
}
CFG.TRAIN.NUM_EPOCHS = 300

CFG.TRAIN.CKPT_SAVE_DIR = os.path.join(
    "checkpoints",
    "_".join([CFG.MODEL.NAME, str(CFG.TRAIN.NUM_EPOCHS)])
)
# train data
CFG.TRAIN.DATA = EasyDict()
CFG.TRAIN.NULL_VAL = 0.0
# read data
CFG.TRAIN.DATA.DIR = "datasets/" + CFG.DATASET_NAME
# dataloader args, optional
CFG.TRAIN.DATA.BATCH_SIZE = 8
CFG.TRAIN.DATA.PREFETCH = False
CFG.TRAIN.DATA.SHUFFLE = True
CFG.TRAIN.DATA.NUM_WORKERS = 2
CFG.TRAIN.DATA.PIN_MEMORY = True
# curriculum learning
CFG.TRAIN.CL = EasyDict()
CFG.TRAIN.CL.WARM_EPOCHS = 0
CFG.TRAIN.CL.CL_EPOCHS = 6
CFG.TRAIN.CL.PREDICTION_LENGTH = 12

# ================= validate ================= #
CFG.VAL = EasyDict()
CFG.VAL.INTERVAL = 1
# validating data
CFG.VAL.DATA = EasyDict()
# read data
CFG.VAL.DATA.DIR = "datasets/" + CFG.DATASET_NAME
# dataloader args, optional
CFG.VAL.DATA.BATCH_SIZE = 8
CFG.VAL.DATA.PREFETCH = False
CFG.VAL.DATA.SHUFFLE = False
CFG.VAL.DATA.NUM_WORKERS = 2
CFG.VAL.DATA.PIN_MEMORY = True

# ================= test ================= #
CFG.TEST = EasyDict()
CFG.TEST.INTERVAL = 1
# evluation
# test data
CFG.TEST.DATA = EasyDict()
# read data
CFG.TEST.DATA.DIR = "datasets/" + CFG.DATASET_NAME
# dataloader args, optional
CFG.TEST.DATA.BATCH_SIZE = 8
CFG.TEST.DATA.PREFETCH = False
CFG.TEST.DATA.SHUFFLE = False
CFG.TEST.DATA.NUM_WORKERS = 2
CFG.TEST.DATA.PIN_MEMORY = True

# Main-model fusion configuration.
import os

from .cdmp_prior import build_cdmp_di_prior


CFG.DESCRIPTION = "CDMP-DI dynamic residual CSTU(PEMS03) configuration"
CFG.ENV.SEED = 0

cdmp_di_prior = build_cdmp_di_prior(
    CFG.DATASET_NAME,
    input_len=CFG.DATASET_INPUT_LEN,
    output_len=CFG.DATASET_OUTPUT_LEN,
    peak_gamma=0.5,
    peak_boost=1.0,
)

CFG.MODEL.PARAM["pre_trained_tmae_path"] = "mask_save/TMAE_PEMS03_864_mv.pt"
CFG.MODEL.PARAM["pre_trained_smae_path"] = "mask_save/SMAE_PEMS03_864_degree.pt"
CFG.MODEL.PARAM["fusion_args"] = {
    "pool_len": 1,
    "use_gate": True,
    "gate_type": "scaled_residual",
    "temporal_res_scale": 0.0,
    "spatial_res_scale": 0.0,
    "node_static_prior": cdmp_di_prior,
    "dynamic_node_residual": True,
    "node_mix_init": 0.7,
    "node_residual_max": 0.5,
}
CFG.MODEL.PARAM["backend_args"]["fusion_type"] = "add"

CFG.TRAIN.HORIZON_WEIGHTING = {
    "enabled": False,
    "weights": [1.00, 1.02, 1.04, 1.05, 1.07, 1.09, 1.11, 1.13, 1.15, 1.16, 1.18, 1.20],
}
CFG.TRAIN.GATE_BALANCE_REGULARIZATION = {
    "enabled": False,
    "weight": 1.0e-3,
    "warm_epochs": 100,
    "target": 0.5,
}
CFG.TRAIN.CKPT_SAVE_DIR = os.path.join(
    "checkpoints",
    "CSTU_CDMP_DI_PEMS03_300_seed0",
)

# Main-experiment settings and portable checkpoint names.
CFG.DESCRIPTION = "CSTU PEMS03 main experiment"
CFG.ENV.SEED = 0
CFG.DATASET_ARGS["seq_len"] = 864
CFG.MODEL.PARAM["mask_args"]["mask_ratio"] = 0.25
CFG.MODEL.PARAM["pre_trained_smae_path"] = "mask_save/CSMAE_PEMS03_864.pt"
CFG.MODEL.PARAM["pre_trained_tmae_path"] = "mask_save/CTMAE_PEMS03_864.pt"
CFG.TRAIN.CKPT_SAVE_DIR = "checkpoints/CSTU_PEMS03"
