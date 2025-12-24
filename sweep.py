# sweep.py
import os
import gc
import torch
from ultralytics import YOLO
import wandb

# (Optional but recommended) reduce OpenCV allocator stress
# os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = "104857600"

def train(config=None):
    with wandb.init(config=config):
        config = wandb.config

        model = YOLO("yolo11s.pt")

        model.train(
            data="data_1223/data.yaml",
            project="dwarf-or-syrian",
            epochs=30,

            batch=config.batch,
            lr0=config.lr0,
            freeze=config.freeze,
            mosaic=config.mosaic,

            imgsz=512,
            amp=True,
            plots=False,
            save_period=0,
            device=0,
        )

        del model
        torch.cuda.empty_cache()
        gc.collect()


# def train():
#     """
#     One sweep run.
#     W&B run is created automatically by wandb.agent().
#     YOLO handles W&B logging internally.
#     """
#     # run = wandb.init()
#     # config = run.config
#     config = wandb.config

#     model = YOLO("yolo11s.pt")

#     model.train(
#         data="data_1223/data.yaml",
#         project="dwarf-or-syrian",

#         # NOTE: run name will still be auto-generated in sweeps
#         # (this is expected W&B behavior)
#         name=f"b{config.batch}_lr{config.lr0}_f{config.freeze}_m{config.mosaic}",

#         epochs=30,
#         batch=config.batch,
#         lr0=config.lr0,
#         freeze=config.freeze,
#         mosaic=config.mosaic,

#         # FIXED augmentations
#         degrees=10.0,
#         fliplr=0.5,
#         perspective=0.0005,
#         scale=0.25,
#         hsv_v=0.25,

#         # MEMORY-SAFE SETTINGS
#         imgsz=512,
#         amp=True,
#         plots=False,
#         save_period=0,
#         device=0,
#     )

#     # 🔥 critical cleanup
#     del model
#     torch.cuda.empty_cache()
#     gc.collect()


if __name__ == "__main__":
    # wandb agent crqc-nyp/dwarf-or-syrian/98ts54g8
    sweep_configuration = {
        "method": "random",
        "metric": {
            "name": "metrics/mAP_0.5",
            "goal": "maximize",
        },
        "parameters": {
            "batch": {"values": [8, 16]},
            "lr0": {"values": [0.003, 0.005]},
            "freeze": {"values": [0, 10]},
            "mosaic": {"values": [0.0, 0.5]},
        },
    }
    # sweep_configuration = {
    #     "method": "grid",
    #     "metric": {
    #         "name": "metrics/mAP_0.5",
    #         "goal": "maximize"
    #     },
    #     "parameters": {
    #         "batch": {"values": [16, 32]},
    #         "lr0": {"values": [0.005, 0.01]},
    #         "freeze": {"values": [0, 10]},
    #         "mosaic": {"values": [0.3, 0.5]}
    #     }
    # }

    sweep_id = wandb.sweep(
        sweep=sweep_configuration,
        project="dwarf-or-syrian",
    )

    # Run a limited number of sweep trials
    wandb.agent(
        sweep_id,
        function=train,
        # count=8,
    )
