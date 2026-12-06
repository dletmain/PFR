"""Skeleton encoders: the CTR-GCN encoders trained by the authors and the models run through SkeletonX.

Every encoder maps a skeleton sequence to a 256-dimensional feature. ``python -m encoders.extract`` writes, for an
encoder and each evaluation setting it is used in, the feature files used in the experiments of the manuscript:

* ``pool_<setting>_<encoder>.npz``: ``z`` (N x 256, float32, in the row order of the pool defined in
  ``protocol/``) and ``y`` (class labels 0..C-1, class k being the k-th evaluation class in increasing official id);
* ``base_<encoder>.npz``: ``z`` (features of the base-class samples the encoder was trained on) and ``y`` (the
  0-based class id of each row: the official action id minus one for NTU RGB+D, the class index of the SkeletonX
  one-shot file for PKU-MMD Part II; the same ids for every encoder of a dataset);
* ``exemplars_<setting>_<encoder>.npz``: ``z`` (C x 256, the official one-shot exemplars in class order), for the
  settings that have an official one-shot protocol.

Encoders (``ENCODERS``; weights in ``weights/`` of release v1.0, or released by SkeletonX):

========================== =========== =============================================== ============================
name                       backbone    trained on                                      settings
========================== =========== =============================================== ============================
ctrgcn_pkummd2_base31      CTR-GCN     PKU-MMD Part II, 31 base classes (ours)          pkummd2
ctrgcn_ntu120_split1..3    CTR-GCN     training classes of protocol/splits (ours)      ntu120_split1..3
tcagcn_ntu120_base100      TCA-GCN     NTU RGB+D 120, 100 base classes (ours)           ntu120, ntu60
stgcn_ntu120_base100       ST-GCN      NTU RGB+D 120, 100 base classes (ours)           ntu120, ntu60
tcagcn_pkummd2_base31      TCA-GCN     PKU-MMD Part II, 31 base classes (ours)          pkummd2
stgcn_pkummd2_base31       ST-GCN      PKU-MMD Part II, 31 base classes (ours)          pkummd2
ctrgcn_official_ntu120     CTR-GCN     SkeletonX checkpoint, NTU RGB+D 120              ntu120, ntu60
ctrgcn_official_ntu60      CTR-GCN     SkeletonX checkpoint, NTU RGB+D 60               ntu60
ctrgcn_official_pkummd2    CTR-GCN     SkeletonX checkpoint, PKU-MMD Part II            pkummd2
========================== =========== =============================================== ============================
"""
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTOCOL = os.path.join(REPO, "protocol")

SKX_NTU120 = "config/ntu120/one_shot/st_decouple.yaml"
SKX_NTU60 = "config/ntu/one_shot/st_decouple.yaml"
SKX_PKUMMD2 = "config/pkummdv2/one_shot/st_decouple.yaml"


def _ours(data, settings, num_class, training_split=None):
    return {"family": "ours", "backbone": "ctrgcn", "data": data, "settings": settings, "num_class": num_class,
            "training_split": training_split}


def _skx(backbone, data, config, settings):
    return {"family": "skeletonx", "backbone": backbone, "data": data, "config": config, "settings": settings}


ENCODERS = {
    "ctrgcn_pkummd2_base31": _ours("pkummd2", ("pkummd2",), 31),
    "ctrgcn_ntu120_split1": _ours("ntu120_archives", ("ntu120_split1",), 80, "ntu120_split1"),
    "ctrgcn_ntu120_split2": _ours("ntu120_archives", ("ntu120_split2",), 81, "ntu120_split2"),
    "ctrgcn_ntu120_split3": _ours("ntu120_archives", ("ntu120_split3",), 81, "ntu120_split3"),
    "tcagcn_ntu120_base100": _skx("model.tcagcn.Model", "ntu120", SKX_NTU120, ("ntu120", "ntu60")),
    "stgcn_ntu120_base100": _skx("model.stgcn.Model", "ntu120", SKX_NTU120, ("ntu120", "ntu60")),
    "tcagcn_pkummd2_base31": _skx("model.tcagcn.Model", "pkummd2", SKX_PKUMMD2, ("pkummd2",)),
    "stgcn_pkummd2_base31": _skx("model.stgcn.Model", "pkummd2", SKX_PKUMMD2, ("pkummd2",)),
    "ctrgcn_official_ntu120": dict(_skx("model.ctrgcn.Model", "ntu120", SKX_NTU120, ("ntu120", "ntu60")),
                                   exemplar_batch=292),
    "ctrgcn_official_ntu60": _skx("model.ctrgcn.Model", "ntu60", SKX_NTU60, ("ntu60",)),
    "ctrgcn_official_pkummd2": _skx("model.ctrgcn.Model", "pkummd2", SKX_PKUMMD2, ("pkummd2",)),
}

# ``exemplar_batch``: the exemplar features of this encoder used in the manuscript were computed in one batch of
# 292 samples. Convolutions run in TensorFloat-32, so the batch shape changes the last bits of a feature; the 20
# exemplars are therefore passed in a batch of that size, filled up with copies of the first exemplar whose outputs
# are discarded (encoders/extract.py).

# settings with an official one-shot protocol (exemplar files are written for these)
OFFICIAL_SETTINGS = ("ntu120", "ntu60", "pkummd2")


def use_protocol(path):
    """Read class splits and pool checks from this protocol directory (default: protocol/ of the repository)."""
    global PROTOCOL
    PROTOCOL = os.path.abspath(path)


def protocol_path(*parts):
    """Path inside the protocol directory in use."""
    return os.path.join(PROTOCOL, *parts)


def split_file(setting):
    """Content of protocol/splits/<setting>.json."""
    with open(protocol_path("splits", setting + ".json"), encoding="utf-8") as f:
        return json.load(f)


def evaluation_classes(setting):
    """Official ids of the evaluation classes of a setting, increasing (class label k = k-th id)."""
    d = split_file(setting)
    key = "novel_classes" if "novel_classes" in d else "evaluation_classes"
    return sorted(int(c["id"]) for c in d[key])


def training_classes(setting):
    """Official ids of the training classes of an additional class split (protocol/splits/ntu120_split<k>.json)."""
    return sorted(int(c["id"]) for c in split_file(setting)["training_classes"])
