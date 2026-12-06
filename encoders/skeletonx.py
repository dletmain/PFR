"""Features of the models that run through SkeletonX: the official CTR-GCN checkpoints and our TCA-GCN and ST-GCN.

SkeletonX (https://github.com/zzysteve/SkeletonX, CC BY-NC 4.0) is not part of this repository. ``upstream/fetch.py``
clones it at the pinned commit and ``upstream.locate("SkeletonX")`` puts the checkout on ``sys.path``; its model,
graph, feeder and utility modules are imported from there and used unchanged.

* The model is assembled as SkeletonX's ``main_few_shot_xmix.py`` assembles it: the backbone named in the
  configuration (``model.ctrgcn.Model``, ``model.tcagcn.Model`` or ``model.stgcn.Model``) is wrapped in
  ``model.stdecouple.Model``; every weight of the checkpoint is loaded, and a missing or unexpected key is an error.
* The feature is the wrapper output with ``get_hidden_feat=True``: the concatenation of its two 128-dimensional
  branches (256 dimensions), averaged over the two person slots.
* Samples go through SkeletonX's evaluation feeder (``eval_feeder`` of the configuration, with its
  ``eval_feeder_args``: the central 95 per cent of the valid frames, resized to 64 frames) for every split,
  including the base-class split. Our subclass of that feeder only changes where the arrays come from (a
  memory-mapped one-shot file and a selection of its rows instead of loading the whole file).
* Batches of 64 samples in a fixed order. Convolutions run in TensorFloat-32 by default on recent GPUs, so the
  feature of a sample can change in the last bits with the batch size; the order and batch size used here are
  those of the features used in the manuscript.
"""
import os
import sys
from collections import OrderedDict

import numpy as np

SKX_PACKAGES = ("model", "graph", "feeders", "utils", "torchlight")
BATCH = 64


def import_skeletonx():
    """Locate the pinned SkeletonX checkout and make its top-level packages importable; returns its path."""
    import upstream
    root = os.path.abspath(upstream.locate("SkeletonX"))
    for name in list(sys.modules):
        if name.split(".")[0] in SKX_PACKAGES:
            path = getattr(sys.modules[name], "__file__", None) or ""
            if not os.path.abspath(path).startswith(root + os.sep):
                del sys.modules[name]          # a same-named module of another repository
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    return root


def import_class(path):
    module, _, name = path.rpartition(".")
    __import__(module)
    return getattr(sys.modules[module], name)


def load_config(rel_path):
    """A configuration file of the SkeletonX checkout, e.g. config/ntu120/one_shot/st_decouple.yaml."""
    import yaml
    root = import_skeletonx()
    with open(os.path.join(root, rel_path), encoding="utf-8") as f:
        return yaml.safe_load(f)


class _NullWriter:
    """Stands in for the tensorboard writer that the wrapper requires; nothing is logged when extracting features."""

    def __getattr__(self, _name):
        return lambda *a, **k: None


def build_model(cfg, backbone):
    """Backbone wrapped in model.stdecouple.Model, constructed as in SkeletonX's main_few_shot_xmix.py (test phase)."""
    import torch.nn as nn
    Backbone = import_class(backbone)
    gcn = Backbone(**cfg["model_args"], metric_func=cfg.get("metric_func"))
    if not hasattr(gcn, "attn_mode"):
        gcn.attn_mode = None                   # read only by the backbone's own get_hidden_feat, not by the wrapper
    weight_dict = {k: cfg.get("w_xsample") for k in ("loss_DASP_xa", "loss_DASP_xb", "loss_SADP_xa", "loss_SADP_xb")}
    weight_dict["loss_DASP_mix"] = weight_dict["loss_SADP_mix"] = cfg.get("w_mixup")
    weight_dict["loss_SP"] = cfg.get("w_SP")
    weight_dict["loss_SA"] = cfg.get("w_SA")
    Wrapper = import_class("model.stdecouple.Model")
    return Wrapper(gcn, nn.CrossEntropyLoss(), cfg["feat_aggr_mode"], gcn.base_channel * 4, gcn.num_frame // 4,
                   gcn.num_point, gcn.num_person, w_SA=cfg.get("w_SA"), w_SP=cfg.get("w_SP"),
                   CA_mode=cfg.get("CA_mode"), DASP_mixup_ep=cfg.get("DASP_mixup_ep", -1),
                   SADP_mixup_ep=cfg.get("SADP_mixup_ep", -1), tb_writer=_NullWriter(), weight_dict=weight_dict)


def load_weights(model, path):
    """Load every weight of a checkpoint (a state_dict, possibly saved from DataParallel) into the wrapped model."""
    import torch
    raw = torch.load(path, map_location="cpu")
    if isinstance(raw, dict) and raw and not hasattr(next(iter(raw.values())), "shape"):
        for key in ("model", "state_dict", "weights", "net"):
            if key in raw:
                raw = raw[key]
                break
    state = OrderedDict((k.split("module.")[-1], v) for k, v in raw.items())
    res = model.load_state_dict(state, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f"{path} does not fit the model: missing {list(res.missing_keys)[:5]}, "
                           f"unexpected {list(res.unexpected_keys)[:5]}")
    return len(state)


class _Rows:
    """Selected rows of an (N, T, 150) array, each returned as (C, T, V, M) like the arrays of SkeletonX's feeders."""

    def __init__(self, x, rows):
        self.x = x
        self.rows = np.asarray(rows, dtype=np.int64)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        a = np.asarray(self.x[self.rows[i]])
        return a.reshape((a.shape[0], 2, 25, 3)).transpose(3, 0, 2, 1)


def eval_feeder(cfg, x, labels, rows, split):
    """SkeletonX's evaluation feeder over rows of an array, with the eval_feeder_args of the configuration."""
    Feeder = import_class(cfg["eval_feeder"])
    rows = np.asarray(rows, dtype=np.int64)
    sel = np.asarray(labels)[rows]

    class ArrayFeeder(Feeder):
        def load_data(self):
            self.data = _Rows(x, rows)
            self.label = sel
            self.sample_name = [f"{split}_{i}" for i in range(len(rows))]

    args = dict(cfg["eval_feeder_args"])
    args.update(data_path=None, split=split, debug=False)
    return ArrayFeeder(**args)


def features(model, feeder, device, batch_size=BATCH, workers=0):
    """(len(feeder), 256) float32 features in feeder order."""
    import torch
    from .data import loader_context
    calc_diff_modality = import_class("utils.data_utils.calc_diff_modality")
    dl = torch.utils.data.DataLoader(feeder, batch_size=batch_size, shuffle=False, num_workers=workers,
                                     drop_last=False, **loader_context(workers))
    z_all = np.zeros((len(feeder), model.n_channel), np.float32)
    seen = np.zeros(len(feeder), bool)
    with torch.no_grad():
        for data, _label, index in dl:
            z = model(calc_diff_modality(data.float().to(device), bone=False, vel=False), get_hidden_feat=True)
            if z.dim() != 2 or z.shape[1] != model.n_channel:
                raise RuntimeError(f"unexpected feature shape {tuple(z.shape)}")
            idx = index.numpy()
            z_all[idx] = z.float().cpu().numpy()
            seen[idx] = True
    if not seen.all():
        raise RuntimeError("some samples were not processed")
    return z_all


def load_encoder(spec, weights, device):
    """Configuration and wrapped model of a SkeletonX-family encoder, in evaluation mode on ``device``."""
    cfg = load_config(spec["config"])
    model = build_model(cfg, spec["backbone"])
    load_weights(model, weights)
    model.to(device)
    model.eval()                               # the wrapper's train()/eval() do not return the module
    return cfg, model
