"""
python standalone/pgt_traineval_v12.py --config config/diy/PGT_DIY_Prev7_NEW_tuned.yaml
"""

import os
import sys
import json
import math
import time
import pickle
import random
import shutil
import argparse
from datetime import datetime
from functools import partial

import numpy as np
import pandas as pd
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from torch.optim.lr_scheduler import StepLR
from sklearn.metrics import f1_score
from transformers import get_linear_schedule_with_warmup
from easydict import EasyDict as edict


# Embedding modules
class PositionalEncoding(nn.Module):
    def __init__(self, emb_size: int, dropout: float, maxlen: int = 5000):
        super().__init__()
        den = torch.exp(-torch.arange(0, emb_size, 2) * math.log(10000) / emb_size)
        pos = torch.arange(0, maxlen).reshape(maxlen, 1)
        pos_embedding = torch.zeros((maxlen, emb_size))
        pos_embedding[:, 0::2] = torch.sin(pos * den)
        pos_embedding[:, 1::2] = torch.cos(pos * den)
        pos_embedding = pos_embedding.unsqueeze(-2)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("pos_embedding", pos_embedding)

    def forward(self, token_embedding: Tensor):
        return self.dropout(token_embedding + self.pos_embedding[: token_embedding.size(0), :])


class TemporalEmbedding(nn.Module):

    def __init__(self, d_input):
        super().__init__()
        self.minute_size   = 4   # 15-min bins per hour
        self.minute_embed  = nn.Embedding(self.minute_size, d_input)
        self.hour_embed    = nn.Embedding(24, d_input)
        self.weekday_embed = nn.Embedding(7,  d_input)

    def forward(self, time, weekday):
        hour    = torch.div(time, self.minute_size, rounding_mode="floor")
        minutes = time % self.minute_size
        return self.hour_embed(hour) + self.minute_embed(minutes) + self.weekday_embed(weekday)


class AllEmbedding(nn.Module):


    def __init__(self, d_input, config, total_loc_num):
        super().__init__()
        self.d_input = d_input

        self.emb_loc = nn.Embedding(total_loc_num, d_input)

        self.if_include_time = config.if_embed_time
        if self.if_include_time:
            self.temporal_embedding = TemporalEmbedding(d_input)

        self.if_include_duration = config.if_embed_duration
        if self.if_include_duration:
            self.emb_duration = nn.Embedding(60 * 24 * 2 // 30, d_input)

        self.pos_encoder = PositionalEncoding(d_input, dropout=0.1)

    def forward(self, src, context_dict) -> Tensor:
        emb = self.emb_loc(src)

        if self.if_include_time:
            emb = emb + self.temporal_embedding(context_dict["time"], context_dict["weekday"])

        if self.if_include_duration:
            emb = emb + self.emb_duration(context_dict["duration"])

        return self.pos_encoder(emb * math.sqrt(self.d_input))


# Pointer-Generator head

class PointerGeneratorHead(nn.Module):

    def __init__(self, d_input, total_loc_num, total_user_num):
        super().__init__()
        self.d_input       = d_input
        self.total_loc_num = total_loc_num

        self.emb_user      = nn.Embedding(total_user_num, d_input)
        self.pointer_query = nn.Linear(d_input, d_input)
        self.pointer_key   = nn.Linear(d_input, d_input)
        self.gen_head      = nn.Linear(d_input, total_loc_num)
        self.ptr_gen_gate  = nn.Sequential(
            nn.Linear(d_input, d_input // 2),
            nn.GELU(),
            nn.Linear(d_input // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, context, user, encoded_bf, src_bf, src_ext_bf,
                max_oovs, src_padding_mask, device):
        
        # Inject user id
        context = context + self.emb_user(user)   

        batch_size     = context.shape[0]
        ext_vocab_size = self.total_loc_num + max_oovs

        # Pointer attention
        query      = self.pointer_query(context).unsqueeze(1)
        keys       = self.pointer_key(encoded_bf)
        ptr_scores = torch.bmm(query, keys.transpose(1, 2)).squeeze(1) / math.sqrt(self.d_input)
        ptr_scores = ptr_scores.masked_fill(src_padding_mask, float("-inf"))
        ptr_probs  = F.softmax(ptr_scores, dim=-1)   # [B, S]

        # Accumulate copy weights into vocab slots
        ptr_dist = torch.zeros(batch_size, ext_vocab_size, device=device)
        ptr_dist.scatter_add_(1, src_ext_bf, ptr_probs)

        # Generation distribution
        gen_probs = F.softmax(self.gen_head(context), dim=-1)   # [B, V]
        if max_oovs > 0:
            gen_probs = torch.cat(
                [gen_probs, torch.zeros(batch_size, max_oovs, device=device)], dim=-1
            )

        # Learned gate
        p_gen          = self.ptr_gen_gate(context)
        combined_probs = p_gen * gen_probs + (1 - p_gen) * ptr_dist
        return torch.log(combined_probs + 1e-10)


# PGT model
class PGT(nn.Module):

    def __init__(self, config, total_loc_num) -> None:
        super().__init__()
        self.d_input       = config.base_emb_size
        self.total_loc_num = total_loc_num

        self.Embedding = AllEmbedding(self.d_input, config, total_loc_num)

        encoder_layer = nn.TransformerEncoderLayer(
            self.d_input,
            nhead=config.nhead,
            activation="gelu",
            dim_feedforward=config.dim_feedforward,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=config.num_encoder_layers,
            norm=nn.LayerNorm(self.d_input),
        )

        self.pgn_head = PointerGeneratorHead(self.d_input, total_loc_num, config.total_user_num)
        self._init_weights()

    def forward(self, src, context_dict, device) -> Tensor:
        emb            = self.Embedding(src, context_dict)
        seq_len_tensor = context_dict["len"]
        batch_size     = src.shape[1]

        src_mask         = self._causal_mask(src.shape[0]).to(device)
        src_padding_mask = (src == 0).transpose(0, 1).to(device)   # [B, S]
        encoded          = self.encoder(emb, mask=src_mask,
                                        src_key_padding_mask=src_padding_mask)

        # Extract last timestep as context vector
        context = encoded.gather(
            0, seq_len_tensor.view([1, -1, 1]).expand([1, batch_size, self.d_input]) - 1
        ).squeeze(0)   # [B, D]

        encoded_bf = encoded.permute(1, 0, 2)   # [B, S, D]
        src_bf     = src.T                       # [B, S]


        if "loc_ext" in context_dict:
            src_ext_bf = context_dict["loc_ext"].T
            max_oovs   = int(context_dict["max_oovs"].item())
        else:
            src_ext_bf = src_bf
            max_oovs   = 0

        return self.pgn_head(
            context, context_dict["user"], encoded_bf, src_bf, src_ext_bf, max_oovs, src_padding_mask, device
        )

    def _causal_mask(self, sz):
        return torch.triu(torch.full((sz, sz), float("-inf")), diagonal=1)

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)



# Dataset & collate functions

class LocationDataset(Dataset):
    def __init__(self, data_path, dataset_name="geolife"):
        with open(data_path, "rb") as f:
            self.data = pickle.load(f)
        self.dataset_name = dataset_name
        self.len = len(self.data)

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        selected    = self.data[idx]
        return_dict = {}

        x = torch.tensor(selected["X"])
        y = torch.tensor(selected["Y"])

        return_dict["user"]     = torch.tensor(selected["user_X"][0])
        return_dict["time"]     = torch.tensor(selected["start_min_X"] // 15)
        return_dict["diff"]     = torch.tensor(selected["diff"])
        return_dict["duration"] = torch.tensor(selected["dur_X"] // 30, dtype=torch.long)
        return_dict["weekday"]  = torch.tensor(selected["weekday_X"])

        if "poi_X" in selected:
            return_dict["poi"] = torch.tensor(np.array(selected["poi_X"]), dtype=torch.float32)

        if "X_raw" in selected:
            return_dict["x_raw"] = torch.tensor(selected["X_raw"], dtype=torch.int64)
            return_dict["y_raw"] = torch.tensor(selected["Y_raw"], dtype=torch.int64)

        return x, y, return_dict


def collate_fn(batch):

    x_batch, y_batch = [], []
    has_raw = "y_raw" in batch[0][-1]

    x_dict_batch = {"len": []}
    for key in batch[0][-1]:
        if key not in ("x_raw", "y_raw"):
            x_dict_batch[key] = []
    if has_raw:
        x_dict_batch["y_raw"] = []

    for src_sample, tgt_sample, return_dict in batch:
        x_batch.append(src_sample)
        y_batch.append(tgt_sample)
        x_dict_batch["len"].append(len(src_sample))
        for key in return_dict:
            if key == "x_raw":
                continue
            if key == "y_raw":
                x_dict_batch["y_raw"].append(return_dict[key])
                continue
            x_dict_batch[key].append(return_dict[key])

    x_batch = pad_sequence(x_batch)
    y_batch = torch.tensor(y_batch, dtype=torch.int64)

    x_dict_batch["user"] = torch.tensor(x_dict_batch["user"], dtype=torch.int64)
    x_dict_batch["len"]  = torch.tensor(x_dict_batch["len"],  dtype=torch.int64)
    if has_raw:
        x_dict_batch["y_raw"] = torch.stack(x_dict_batch["y_raw"])
    for key in x_dict_batch:
        if key in ["user", "len", "history_count", "y_raw"]:
            continue
        x_dict_batch[key] = pad_sequence(x_dict_batch[key])

    return x_batch, y_batch, x_dict_batch


def pgt_collate_fn(batch, total_loc_num):

    x_batch, x_ext_batch, y_batch = [], [], []
    batch_max_oovs = 0
    has_raw = "y_raw" in batch[0][-1]

    x_dict_batch = {"len": []}
    for key in batch[0][-1]:
        if key not in ("x_raw", "y_raw"):
            x_dict_batch[key] = []
    if has_raw:
        x_dict_batch["y_raw"]      = []
        x_dict_batch["oov_tables"] = []

    for src_sample, tgt_sample, return_dict in batch:
        x_raw = return_dict.get("x_raw", None)
        y_raw = return_dict.get("y_raw", None)

        if x_raw is not None:
            oovs  = {}
            x_ext = src_sample.clone()
            for i in range(len(src_sample)):
                if src_sample[i].item() == 1:   # UNK token
                    raw_id = x_raw[i].item()
                    if raw_id not in oovs:
                        oovs[raw_id] = total_loc_num + len(oovs)
                    x_ext[i] = oovs[raw_id]
            batch_max_oovs = max(batch_max_oovs, len(oovs))

            y_raw_val = y_raw.item() if y_raw is not None else -1
            if tgt_sample.item() == 1 and y_raw_val in oovs:
                y_ext = torch.tensor(oovs[y_raw_val], dtype=torch.int64)
            else:
                y_ext = tgt_sample.clone()

            oov_table = {ext_id: raw_id for raw_id, ext_id in oovs.items()}
        else:
            x_ext     = src_sample.clone()
            y_ext     = tgt_sample.clone()
            oov_table = {}

        x_batch.append(src_sample)
        x_ext_batch.append(x_ext)
        y_batch.append(y_ext)

        x_dict_batch["len"].append(len(src_sample))
        for key in return_dict:
            if key in ("x_raw", "y_raw"):
                continue
            x_dict_batch[key].append(return_dict[key])

        if has_raw:
            x_dict_batch["y_raw"].append(y_raw if y_raw is not None else torch.tensor(-1))
            x_dict_batch["oov_tables"].append(oov_table)

    x_batch     = pad_sequence(x_batch)
    x_ext_batch = pad_sequence(x_ext_batch)
    y_batch     = torch.stack(y_batch)

    x_dict_batch["user"]     = torch.tensor(x_dict_batch["user"], dtype=torch.int64)
    x_dict_batch["len"]      = torch.tensor(x_dict_batch["len"],  dtype=torch.int64)
    x_dict_batch["loc_ext"]  = x_ext_batch
    x_dict_batch["max_oovs"] = torch.tensor(batch_max_oovs, dtype=torch.int64)
    if has_raw:
        x_dict_batch["y_raw"] = torch.stack(x_dict_batch["y_raw"])

    for key in x_dict_batch:
        if key in ["user", "len", "history_count", "loc_ext", "max_oovs", "y_raw", "oov_tables"]:
            continue
        x_dict_batch[key] = pad_sequence(x_dict_batch[key])

    return x_batch, y_batch, x_dict_batch



class EarlyStopping:
    def __init__(self, logdir, patience=7, verbose=False, delta=0):
        self.log_dir          = logdir
        self.patience         = patience
        self.verbose          = verbose
        self.counter          = 0
        self.best_score       = None
        self.early_stop       = False
        self.best_return_dict = {"val_loss": np.inf}
        self.delta            = delta

    def __call__(self, return_dict, model):
        score = return_dict["val_loss"]

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(return_dict, model)
            return

        if score < self.best_score - self.delta:
            self.best_score = score
            self.save_checkpoint(return_dict, model)
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True

    def save_checkpoint(self, return_dict, model):
        if self.verbose:
            print(
                f"Validation loss decreased "
                f"({self.best_return_dict['val_loss']:.6f} --> {return_dict['val_loss']:.6f}). "
                f"Saving model ..."
            )
        ckpt_dir = os.path.join(self.log_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(ckpt_dir, "checkpoint.pt"))
        self.best_return_dict = return_dict


# Training & evaluation

def get_performance_dict(return_dict):
    perf = {k: return_dict[k] for k in
            ("correct@1", "correct@3", "correct@5", "correct@10",
             "rr", "ndcg", "f1", "total")}
    perf["acc@1"]  = perf["correct@1"]  / perf["total"] * 100
    perf["acc@5"]  = perf["correct@5"]  / perf["total"] * 100
    perf["acc@10"] = perf["correct@10"] / perf["total"] * 100
    perf["mrr"]    = perf["rr"]   / perf["total"] * 100
    perf["ndcg"]   = perf["ndcg"] / perf["total"] * 100
    return perf


def send_to_device(inputs, device):
    x, y, x_dict = inputs
    x = x.to(device)
    for key in x_dict:
        if isinstance(x_dict[key], torch.Tensor):
            x_dict[key] = x_dict[key].to(device)
    y = y.to(device)
    return x, y, x_dict


def calculate_correct_total_prediction(logits, true_y):
    top1      = []
    result_ls = []
    for k in [1, 3, 5, 10]:
        if logits.shape[-1] < k:
            k = logits.shape[-1]
        prediction = torch.topk(logits, k=k, dim=-1).indices
        if k == 1:
            top1 = torch.squeeze(prediction).cpu()
        top_k = torch.eq(true_y[:, None], prediction).any(dim=1).sum().cpu().numpy()
        result_ls.append(top_k)
    result_ls.append(get_mrr(logits, true_y))
    result_ls.append(get_ndcg(logits, true_y))
    result_ls.append(true_y.shape[0])
    return np.array(result_ls, dtype=np.float32), true_y.cpu(), top1


def get_mrr(prediction, targets):
    index = torch.argsort(prediction, dim=-1, descending=True)
    hits  = (targets.unsqueeze(-1).expand_as(index) == index).nonzero()
    ranks = (hits[:, -1] + 1).float()
    return torch.sum(torch.reciprocal(ranks)).cpu().numpy()


def get_ndcg(prediction, targets, k=10):
    index = torch.argsort(prediction, dim=-1, descending=True)
    hits  = (targets.unsqueeze(-1).expand_as(index) == index).nonzero()
    ranks = (hits[:, -1] + 1).float().cpu().numpy()
    ndcg  = 1 / np.log2(ranks + 1)
    ndcg[ranks > k] = 0
    return np.sum(ndcg)


def get_loss_fn():
    """PGT outputs log-probabilities → NLLLoss."""
    return torch.nn.NLLLoss(reduction="mean", ignore_index=0)


def get_optimizer(config, model):
    """Adam optimizer with config lr, betas, weight_decay."""
    return torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay,
    )


def _train_one_epoch(config, model, train_loader, optim, device,
                     epoch, scheduler, scheduler_count, globaliter):
    model.train()
    running_loss = 0.0
    n_batches    = len(train_loader)
    loss_fn      = get_loss_fn()
    start_time   = time.time()
    optim.zero_grad(set_to_none=True)

    for i, inputs in enumerate(train_loader):
        globaliter   += 1
        x, y, x_dict  = send_to_device(inputs, device)
        logits         = model(x, x_dict, device)
        loss_size      = loss_fn(logits.view(-1, logits.shape[-1]), y.reshape(-1))

        optim.zero_grad(set_to_none=True)
        loss_size.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optim.step()


        if scheduler_count == 0:
            scheduler.step()

        running_loss += loss_size.item()

        if config.verbose and (i + 1) % config["print_step"] == 0:
            print(
                "Epoch {}, {:.1f}%\t loss: {:.3f}, took: {:.2f}s \r".format(
                    epoch + 1, 100 * (i + 1) / n_batches,
                    running_loss / config["print_step"],
                    time.time() - start_time,
                ),
                end="", flush=True,
            )
            running_loss = 0.0
            start_time   = time.time()

        if config["debug"] and i > 20:
            break

    if config.verbose:
        print()
    return globaliter


def validate(config, model, data_loader, device):
    total_val_loss = 0
    true_ls, top1_ls = [], []
    result_arr = np.array([0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    loss_fn    = get_loss_fn()

    model.eval()
    with torch.no_grad():
        for inputs in data_loader:
            x, y, x_dict = send_to_device(inputs, device)
            logits        = model(x, x_dict, device)
            loss          = loss_fn(logits.view(-1, logits.shape[-1]), y.reshape(-1))
            total_val_loss += loss.item()

            batch_result_arr, batch_true, batch_top1 = calculate_correct_total_prediction(logits, y)
            result_arr += batch_result_arr
            true_ls.extend(batch_true.tolist())
            if not batch_top1.shape:
                top1_ls.extend([batch_top1.tolist()])
            else:
                top1_ls.extend(batch_top1.tolist())

    val_loss = total_val_loss / len(data_loader)
    f1       = f1_score(true_ls, top1_ls, average="weighted")

    if config.verbose:
        print(
            "Validation loss = {:.2f} acc@1 = {:.2f} f1 = {:.2f} mrr = {:.2f}, ndcg = {:.2f}".format(
                val_loss,
                100 * result_arr[0] / result_arr[-1],
                100 * f1,
                100 * result_arr[4] / result_arr[-1],
                100 * result_arr[5] / result_arr[-1],
            )
        )

    return {
        "val_loss":   val_loss,
        "correct@1":  result_arr[0],
        "correct@3":  result_arr[1],
        "correct@5":  result_arr[2],
        "correct@10": result_arr[3],
        "f1":    f1,
        "rr":    result_arr[4],
        "ndcg":  result_arr[5],
        "total": result_arr[6],
    }


def trainNet(config, model, train_loader, val_loader, device, log_dir):
    performance = {}
    optim       = get_optimizer(config, model)

    # Linear warmup for num_warmup_epochs steps, then linear decay to num_training_epochs
    scheduler = get_linear_schedule_with_warmup(
        optim,
        num_warmup_steps=len(train_loader) * config.num_warmup_epochs,
        num_training_steps=len(train_loader) * config.num_training_epochs,
    )
    # StepLR applied on each early-stop event (lr ×= lr_gamma = 0.1)
    scheduler_ES = StepLR(optim, step_size=config.lr_step_size, gamma=config.lr_gamma)

    if config.verbose:
        print("Current learning rate: ", scheduler.get_last_lr()[0])

    training_start_time = time.time()
    globaliter      = 0
    scheduler_count = 0

    early_stopping = EarlyStopping(
        log_dir, patience=config["patience"], verbose=config.verbose, delta=0.001
    )

    for epoch in range(config.max_epoch):
        globaliter = _train_one_epoch(
            config, model, train_loader, optim, device,
            epoch, scheduler, scheduler_count, globaliter,
        )

        return_dict = validate(config, model, val_loader, device)
        early_stopping(return_dict, model)

        if early_stopping.early_stop:
            if config.verbose:
                print("=" * 50)
                print("Early stopping")

            if scheduler_count == 2:
                # Third early-stop: training complete — load best checkpoint
                performance = get_performance_dict(early_stopping.best_return_dict)
                print(
                    "Training finished.\t Time: {:.2f}s.\t acc@1: {:.2f}%".format(
                        time.time() - training_start_time, performance["acc@1"]
                    )
                )
                model.load_state_dict(
                    torch.load(os.path.join(log_dir, "checkpoints", "checkpoint.pt"))
                )
                break
            else:
                # First/second early-stop: reload best, decay LR × lr_gamma, reset counter
                scheduler_count += 1
                model.load_state_dict(
                    torch.load(os.path.join(log_dir, "checkpoints", "checkpoint.pt"))
                )
                early_stopping.early_stop = False
                early_stopping.counter    = 0
                scheduler_ES.step()

        if config.verbose:
            print("Current learning rate: {:.6f}".format(optim.param_groups[0]["lr"]))
            print("=" * 50)

        if config["debug"]:
            break

    return model, performance


def test(config, model, data_loader, device):
    true_ls, top1_ls = [], []
    result_arr  = np.array([0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    result_dict = {i: np.array([0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
                   for i in range(1, config.total_user_num)}

    model.eval()
    with torch.no_grad():
        for inputs in data_loader:
            x, y, x_dict = send_to_device(inputs, device)
            logits        = model(x, x_dict, device)

            user_arr = x_dict["user"].cpu().detach().numpy()
            for user in np.unique(user_arr):
                index      = np.nonzero(user_arr == user)[0]
                batch_user, _, _ = calculate_correct_total_prediction(
                    logits[index, :], y[index]
                )
                result_dict[user] += batch_user

            batch_result_arr, batch_true, batch_top1 = calculate_correct_total_prediction(
                logits, y
            )
            result_arr += batch_result_arr
            true_ls.extend(batch_true.numpy())
            top1_ls.extend(batch_top1.numpy())

    f1 = f1_score(true_ls, top1_ls, average="weighted")

    if config.verbose:
        print(
            "acc@1 = {:.2f} f1 = {:.2f} mrr = {:.2f} ndcg = {:.2f}".format(
                100 * result_arr[0] / result_arr[-1],
                100 * f1,
                100 * result_arr[4] / result_arr[-1],
                100 * result_arr[5] / result_arr[-1],
            )
        )

    return (
        {"correct@1":  result_arr[0], "correct@3": result_arr[1],
         "correct@5":  result_arr[2], "correct@10": result_arr[3],
         "f1": f1, "rr": result_arr[4], "ndcg": result_arr[5], "total": result_arr[6]},
        result_dict,
    )


# helpers

def load_config(path):
    """Load and flatten YAML config into a single-level dict."""
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    config = {}
    for key, value in cfg.items():
        if isinstance(value, dict):
            for k, v in value.items():
                config[k] = v
        else:
            config[key] = value
    return config


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def get_model(config, device):
    model = PGT(config=config, total_loc_num=config.total_loc_num).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total number of trainable parameters: {total_params:,}")
    return model


def get_dataloaders(config):
    data_dir       = config.data_dir
    dataset_prefix = config.dataset_prefix

    train_path = os.path.join(data_dir, f"{dataset_prefix}_train.pk")
    val_path   = os.path.join(data_dir, f"{dataset_prefix}_validation.pk")
    test_path  = os.path.join(data_dir, f"{dataset_prefix}_test.pk")

    dataset_train = LocationDataset(train_path, config.dataset)
    dataset_val   = LocationDataset(val_path,   config.dataset)
    dataset_test  = LocationDataset(test_path,  config.dataset)

    kwds_train = {"shuffle": True,  "num_workers": config["num_workers"],
                  "drop_last": True, "batch_size": config["batch_size"], "pin_memory": True}
    kwds_val   = {"shuffle": False, "num_workers": config["num_workers"],
                  "batch_size": config["batch_size"], "pin_memory": True}

    train_loader = torch.utils.data.DataLoader(
        dataset_train, collate_fn=collate_fn, **kwds_train)
    val_loader   = torch.utils.data.DataLoader(
        dataset_val,   collate_fn=collate_fn, **kwds_val)
    test_loader  = torch.utils.data.DataLoader(
        dataset_test,  collate_fn=collate_fn, **kwds_val)

    print(f"Data loaders: train={len(train_loader)}, val={len(val_loader)}, test={len(test_loader)}")
    return train_loader, val_loader, test_loader


def get_pgn_test_loader(config):
    """Test loader with pgt_collate_fn for the second evaluation pass (OOV pointer)."""
    test_path    = os.path.join(config.data_dir, f"{config.dataset_prefix}_test.pk")
    dataset_test = LocationDataset(test_path, config.dataset)
    fn           = partial(pgt_collate_fn, total_loc_num=config.total_loc_num)
    kwds = {"shuffle": False, "num_workers": config["num_workers"],
            "batch_size": config["batch_size"], "pin_memory": True}
    return torch.utils.data.DataLoader(dataset_test, collate_fn=fn, **kwds)


def get_trainedNets(config, model, train_loader, val_loader, device, log_dir):
    best_model, performance = trainNet(
        config, model, train_loader, val_loader, device, log_dir=log_dir
    )
    performance["type"] = "vali"
    return best_model, performance


def get_test_result(config, best_model, test_loader, device):
    return_dict, result_arr_user = test(config, best_model, test_loader, device)
    performance = get_performance_dict(return_dict)
    performance["type"] = "test"

    result_user_df = pd.DataFrame(result_arr_user).T
    result_user_df.columns = [
        "correct@1", "correct@3", "correct@5", "correct@10", "rr", "ndcg", "total",
    ]
    result_user_df.index.name = "user"
    return performance, result_user_df


# Main script

def init_experiment_dir(config):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name  = f"{config.dataset}_PGT_{config.dataset_prefix}_{timestamp}"
    exp_dir   = os.path.join("output", exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "checkpoints"), exist_ok=True)
    return exp_dir


def save_version_info(exp_dir):
    info = {
        "torch":          torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version":   torch.version.cuda if torch.cuda.is_available() else None,
        "numpy":          np.__version__,
        "python":         sys.version,
        "timestamp":      datetime.now().isoformat(),
    }
    with open(os.path.join(exp_dir, "version_info.json"), "w") as f:
        json.dump(info, f, indent=2)


class Tee:
    """Duplicate stdout/stderr to a log file."""
    def __init__(self, filepath, stream):
        self.file   = open(filepath, "a")
        self.stream = stream

    def write(self, data):
        self.stream.write(data)
        self.stream.flush()
        self.file.write(data)
        self.file.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()


def setup_logging(exp_dir):
    log_path   = os.path.join(exp_dir, "training.log")
    sys.stdout = Tee(log_path, sys.stdout)
    sys.stderr = Tee(log_path, sys.stderr)


def print_metrics(label, perf):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  acc@1:  {perf.get('acc@1',  0):.2f}%")
    print(f"  acc@5:  {perf.get('acc@5',  0):.2f}%")
    print(f"  acc@10: {perf.get('acc@10', 0):.2f}%")
    print(f"  mrr:    {perf.get('mrr',    0):.2f}%")
    print(f"  ndcg:   {perf.get('ndcg',   0):.2f}%")
    print(f"  f1:     {perf.get('f1',     0) * 100:.2f}%")
    print(f"{'='*60}\n")


if __name__ == "__main__":

    _script_dir   = os.path.dirname(os.path.abspath(__file__)) 
    _project_root = os.path.dirname(_script_dir)                  
    os.chdir(_project_root)

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config (relative to project root or absolute).")
    args = parser.parse_args()

    config_path = args.config if os.path.isabs(args.config) \
        else os.path.join(_project_root, args.config)
    config_path = os.path.abspath(config_path)
    print(f"\n>>> Config: {config_path}")

    config = load_config(config_path)

    # Load dataset metadata (total_loc_num, total_user_num)
    meta_path = os.path.join(config["data_dir"], f"{config['dataset_prefix']}_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        config["total_loc_num"]  = meta["total_loc_num"]
        config["total_user_num"] = meta["total_user_num"]
        print(f">>> Dataset: {config['dataset']} | "
              f"locs={config['total_loc_num']}, users={config['total_user_num']}")

    config = edict(config)

    setup_seed(config.seed)

    exp_dir = init_experiment_dir(config)
    print(f">>> Experiment dir: {os.path.abspath(exp_dir)}")

    shutil.copy2(config_path, os.path.join(exp_dir, "config_original.yaml"))
    with open(os.path.join(exp_dir, "config.yaml"), "w") as f:
        yaml.dump(dict(config), f, default_flow_style=False)

    save_version_info(exp_dir)
    setup_logging(exp_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> Device: {device}")

    train_loader, val_loader, test_loader = get_dataloaders(config)
    model = get_model(config, device)

    best_model, val_perf = get_trainedNets(
        config, model, train_loader, val_loader, device, log_dir=exp_dir
    )

    with open(os.path.join(exp_dir, "val_results.json"), "w") as f:
        json.dump({k: float(v) if isinstance(v, (np.floating, float)) else v
                   for k, v in val_perf.items()}, f, indent=2)

    # test_perf, test_user_df = get_test_result(config, best_model, test_loader, device)
    # test_user_df.to_csv(os.path.join(exp_dir, "user_detail.csv"))

    # with open(os.path.join(exp_dir, "test_results.json"), "w") as f:
    #     json.dump({k: float(v) if isinstance(v, (np.floating, float)) else v
    #                for k, v in test_perf.items()}, f, indent=2)

    print_metrics("Validation Results", val_perf)
    # print_metrics("Test Results", test_perf)

    # evaluation
    pgn_test_loader = get_pgn_test_loader(config)
    pgn_test_perf, pgn_test_user_df = get_test_result(
        config, best_model, pgn_test_loader, device
    )
    pgn_test_user_df.to_csv(os.path.join(exp_dir, "user_detail_pgn.csv"))
    with open(os.path.join(exp_dir, "test_results_pgn.json"), "w") as f:
        json.dump({k: float(v) if isinstance(v, (np.floating, float)) else v
                   for k, v in pgn_test_perf.items()}, f, indent=2)
    print_metrics("Test Results", pgn_test_perf)

    print(f">>> Experiment saved to: {os.path.abspath(exp_dir)}")
