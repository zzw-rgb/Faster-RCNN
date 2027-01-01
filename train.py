import datetime
import os
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from torch.utils.data import DataLoader

from config import CLASSES_PATH, DATASET_DIR, WEIGHTS_DIR
from model.frcnn import FasterRCNN
from model.frcnn_training import (
    FasterRCNNTrainer,
    get_lr_scheduler,
    set_optimizer_lr,
    weights_init,
)
from utils.callbacks import EvalCallback, LossHistory
from utils.dataloader import FRCNNDataset, frcnn_dataset_collate
from utils.utils import get_classes, seed_everything, show_config, worker_init_fn
from utils.utils_fit import fit_one_epoch
from utils.voc import load_voc_annotation_lines


def main():
    # Basic paths.
    dataset_path = DATASET_DIR
    classes_path = str(CLASSES_PATH)
    save_dir = str(WEIGHTS_DIR)

    # Set this to a .pth file if you want to resume from a full Faster R-CNN checkpoint.
    model_path = ""

    # Training switches.
    Cuda = True
    seed = 11
    train_gpu = [0]
    fp16 = False

    # Model settings.
    input_shape = [600, 600]
    pretrained = True
    anchors_size = [8, 16, 32]

    # Freeze stage.
    Init_Epoch = 0
    Freeze_Epoch = 50
    Freeze_batch_size = 4

    # Unfreeze stage.
    UnFreeze_Epoch = 100
    Unfreeze_batch_size = 2
    Freeze_Train = True

    # Optimizer and scheduler.
    Init_lr = 1e-4
    Min_lr = Init_lr * 0.01
    optimizer_type = "adam"
    momentum = 0.9
    weight_decay = 0
    lr_decay_type = "cos"

    # Saving and evaluation.
    save_period = 5
    eval_flag = True
    eval_period = 5
    num_workers = 4

    Cuda = Cuda and torch.cuda.is_available()
    fp16 = fp16 and Cuda
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    if Cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(x) for x in train_gpu)
    ngpus_per_node = len(train_gpu) if Cuda else 0
    print(f"Number of CUDA devices: {ngpus_per_node}")
    seed_everything(seed)

    class_names, num_classes = get_classes(classes_path)
    train_lines = load_voc_annotation_lines(dataset_path, split="train", class_names=class_names)
    val_lines = load_voc_annotation_lines(dataset_path, split="val", class_names=class_names)
    num_train = len(train_lines)
    num_val = len(val_lines)

    if num_train == 0 or num_val == 0:
        raise ValueError("训练集或验证集为空，请检查 VOC/ImageSets/Main/train.txt 和 val.txt。")

    use_pretrained_resnet = pretrained and model_path == ""
    model = FasterRCNN(
        num_classes,
        anchor_scales=anchors_size,
        pretrained=use_pretrained_resnet,
    )

    if not use_pretrained_resnet:
        weights_init(model)

    if model_path:
        model_path_obj = Path(model_path)
        if not model_path_obj.exists():
            raise FileNotFoundError(f"找不到权重文件: {model_path_obj}")
        print(f"Load weights {model_path_obj}.")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_dict = model.state_dict()
        pretrained_dict = torch.load(model_path_obj, map_location=device)
        load_key, no_load_key, temp_dict = [], [], {}
        for key, value in pretrained_dict.items():
            if key in model_dict and np.shape(model_dict[key]) == np.shape(value):
                temp_dict[key] = value
                load_key.append(key)
            else:
                no_load_key.append(key)
        model_dict.update(temp_dict)
        model.load_state_dict(model_dict)
        print(f"Successful Load Key Num: {len(load_key)}")
        print(f"Fail To Load Key Num: {len(no_load_key)}")

    time_str = datetime.datetime.strftime(datetime.datetime.now(), "%Y_%m_%d_%H_%M_%S")
    log_dir = os.path.join(save_dir, "loss_" + time_str)
    loss_history = LossHistory(log_dir, model, input_shape=input_shape)

    if fp16:
        from torch.cuda.amp import GradScaler

        scaler = GradScaler()
    else:
        scaler = None

    model_train = model.train()
    if Cuda:
        model_train = torch.nn.DataParallel(model_train)
        cudnn.benchmark = True
        model_train = model_train.cuda()

    show_config(
        dataset_path=dataset_path,
        classes_path=classes_path,
        model_path=model_path or "None",
        input_shape=input_shape,
        Init_Epoch=Init_Epoch,
        Freeze_Epoch=Freeze_Epoch,
        UnFreeze_Epoch=UnFreeze_Epoch,
        Freeze_batch_size=Freeze_batch_size,
        Unfreeze_batch_size=Unfreeze_batch_size,
        Freeze_Train=Freeze_Train,
        Init_lr=Init_lr,
        Min_lr=Min_lr,
        optimizer_type=optimizer_type,
        momentum=momentum,
        lr_decay_type=lr_decay_type,
        save_period=save_period,
        save_dir=save_dir,
        num_workers=num_workers,
        num_train=num_train,
        num_val=num_val,
    )

    wanted_step = 5e4 if optimizer_type == "sgd" else 1.5e4
    total_step = num_train // Unfreeze_batch_size * UnFreeze_Epoch
    if total_step <= wanted_step:
        if num_train // Unfreeze_batch_size == 0:
            raise ValueError("数据集过小，无法进行训练，请扩充数据集。")
        wanted_epoch = wanted_step // (num_train // Unfreeze_batch_size) + 1
        print(
            f"[Warning] 当前总训练步长为 {total_step}，小于建议步长 {wanted_step}；"
            f"建议将 UnFreeze_Epoch 调整到 {int(wanted_epoch)} 左右。"
        )

    UnFreeze_flag = False
    if Freeze_Train:
        for param in model.extractor.parameters():
            param.requires_grad = False
    model.freeze_bn()

    batch_size = Freeze_batch_size if Freeze_Train else Unfreeze_batch_size

    nbs = 16
    lr_limit_max = 1e-4 if optimizer_type == "adam" else 5e-2
    lr_limit_min = 1e-4 if optimizer_type == "adam" else 5e-4
    Init_lr_fit = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
    Min_lr_fit = min(max(batch_size / nbs * Min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)

    optimizer = {
        "adam": optim.Adam(model.parameters(), Init_lr_fit, betas=(momentum, 0.999), weight_decay=weight_decay),
        "sgd": optim.SGD(model.parameters(), Init_lr_fit, momentum=momentum, nesterov=True, weight_decay=weight_decay),
    }[optimizer_type]

    lr_scheduler_func = get_lr_scheduler(lr_decay_type, Init_lr_fit, Min_lr_fit, UnFreeze_Epoch)

    epoch_step = num_train // batch_size
    epoch_step_val = num_val // batch_size

    if epoch_step == 0 or epoch_step_val == 0:
        raise ValueError("数据集过小，无法继续训练，请扩充数据集或调小 batch_size。")

    train_dataset = FRCNNDataset(train_lines, input_shape, train=True)
    val_dataset = FRCNNDataset(val_lines, input_shape, train=False)

    gen = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=frcnn_dataset_collate,
        worker_init_fn=partial(worker_init_fn, rank=0, seed=seed),
    )
    gen_val = DataLoader(
        val_dataset,
        shuffle=True,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=frcnn_dataset_collate,
        worker_init_fn=partial(worker_init_fn, rank=0, seed=seed),
    )

    train_util = FasterRCNNTrainer(model_train, optimizer)
    eval_callback = EvalCallback(
        model_train,
        input_shape,
        class_names,
        num_classes,
        val_lines,
        log_dir,
        Cuda,
        eval_flag=eval_flag,
        period=eval_period,
    )

    for epoch in range(Init_Epoch, UnFreeze_Epoch):
        if epoch >= Freeze_Epoch and not UnFreeze_flag and Freeze_Train:
            batch_size = Unfreeze_batch_size

            Init_lr_fit = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
            Min_lr_fit = min(max(batch_size / nbs * Min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)
            lr_scheduler_func = get_lr_scheduler(lr_decay_type, Init_lr_fit, Min_lr_fit, UnFreeze_Epoch)

            for param in model.extractor.parameters():
                param.requires_grad = True
            model.freeze_bn()

            epoch_step = num_train // batch_size
            epoch_step_val = num_val // batch_size
            if epoch_step == 0 or epoch_step_val == 0:
                raise ValueError("数据集过小，无法继续训练，请扩充数据集或调小 batch_size。")

            gen = DataLoader(
                train_dataset,
                shuffle=True,
                batch_size=batch_size,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=True,
                collate_fn=frcnn_dataset_collate,
                worker_init_fn=partial(worker_init_fn, rank=0, seed=seed),
            )
            gen_val = DataLoader(
                val_dataset,
                shuffle=True,
                batch_size=batch_size,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=True,
                collate_fn=frcnn_dataset_collate,
                worker_init_fn=partial(worker_init_fn, rank=0, seed=seed),
            )

            UnFreeze_flag = True

        set_optimizer_lr(optimizer, lr_scheduler_func, epoch)
        fit_one_epoch(
            model,
            train_util,
            loss_history,
            eval_callback,
            optimizer,
            epoch,
            epoch_step,
            epoch_step_val,
            gen,
            gen_val,
            UnFreeze_Epoch,
            Cuda,
            fp16,
            scaler,
            save_period,
            save_dir,
        )

    loss_history.writer.close()


if __name__ == "__main__":
    main()
