"""Interfaces unifiées pour les détecteurs CNN (YOLOv8) et Transformer (RT-DETR).

Les deux familles passent par le même chemin de données :
    image RGB uint8 (résolution d'origine) -> tenseur [0,1] -> pré-traitement différentiable
    (interpolation bilinéaire torch) -> réseau -> post-traitement -> boîtes en coordonnées d'origine.
Le pré-traitement étant différentiable, exactement le même chemin sert pour l'évaluation clean,
les corruptions et les attaques adversariales (gradient par rapport aux pixels d'origine).
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from .config import COCO80_TO_91, IMG_SIZE, THIRD_PARTY, WEIGHTS, get_device

DEVICE = get_device()

CONF_MIN = 0.001  # seuil de confiance pour le calcul du mAP
MAX_DET = 300


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """HWC uint8 RGB -> (1,3,H,W) float [0,1]."""
    return torch.from_numpy(np.ascontiguousarray(img)).to(DEVICE).permute(2, 0, 1).float().div(255.0).unsqueeze(0)


class Detector:
    name: str
    family: str
    imgsz: int = IMG_SIZE  # taille d'entrée (YOLOv8, RT-DETR) ; les modèles affinés utilisent celle de leur entraînement

    def preprocess(self, x: torch.Tensor):
        raise NotImplementedError

    def raw_forward(self, xin: torch.Tensor):
        raise NotImplementedError

    def postprocess(self, out, meta) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError

    def loss(self, x: torch.Tensor, boxes_xyxy: np.ndarray, labels: np.ndarray) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, img: np.ndarray):
        """Renvoie (boxes xyxy [N,4], scores [N], classes [N]) en pixels de l'image d'origine."""
        x = to_tensor(img)
        xin, meta = self.preprocess(x)
        return self.postprocess(self.raw_forward(xin), meta)

    @torch.no_grad()
    def neck_features(self, img: np.ndarray) -> list[torch.Tensor]:
        """Cartes multi-échelles (P3, P4, P5) en entrée de la tête de détection (modèles Ultralytics)."""
        store = {}
        h = self.net.model[-1].register_forward_pre_hook(lambda m, inp: store.update(f=inp[0]))
        try:
            self.net(self.preprocess(to_tensor(img))[0])
        finally:
            h.remove()
        return [f.detach().cpu() for f in store["f"]]

    def candidate_scores(self, x: torch.Tensor) -> torch.Tensor:
        """Score de confiance (différentiable) de chaque candidat : ancres, propositions ou requêtes. Tenseur 1-D."""
        raise NotImplementedError

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())


# ----------------------------------------------------------------------------------------
# YOLOv8 (Ultralytics)
# ----------------------------------------------------------------------------------------
class YoloDetector(Detector):
    family = "CNN"

    def __init__(self, name: str, weights=None, imgsz=None):
        from ultralytics import YOLO
        from ultralytics.cfg import get_cfg
        from ultralytics.utils.loss import v8DetectionLoss

        self.name = name
        self.imgsz = imgsz or IMG_SIZE
        self.net = YOLO(str(weights or WEIGHTS / f"{name}.pt")).model.float().eval().to(DEVICE)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.args = get_cfg()  # gains de perte par défaut (box=7.5, cls=0.5, dfl=1.5)
        self.criterion = v8DetectionLoss(self.net)
        self.stride = 32

    def preprocess(self, x: torch.Tensor):
        """Letterbox rectangulaire (comme la validation Ultralytics, rect=True), différentiable."""
        h, w = x.shape[-2:]
        r = min(self.imgsz / h, self.imgsz / w)
        nh, nw = round(h * r), round(w * r)
        y = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False) if (nh, nw) != (h, w) else x
        ph, pw = (-nh) % self.stride, (-nw) % self.stride
        top, left = ph // 2, pw // 2
        y = F.pad(y, (left, pw - left, top, ph - top), value=114 / 255)
        return y, SimpleNamespace(r=r, top=top, left=left, h=h, w=w)

    def raw_forward(self, xin):
        return self.net(xin)

    def postprocess(self, out, meta):
        from ultralytics.utils.nms import non_max_suppression

        det = non_max_suppression(out[0], conf_thres=CONF_MIN, iou_thres=0.7, max_det=MAX_DET, max_time_img=10.0)[0]
        det = det.cpu().numpy()
        boxes = det[:, :4].copy()
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - meta.left) / meta.r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - meta.top) / meta.r
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, meta.w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, meta.h)
        return boxes, det[:, 4], det[:, 5].astype(int)

    def candidate_scores(self, x):
        return self.net(self.preprocess(x)[0])[0][0, 4:, :].max(0).values

    def loss(self, x, boxes_xyxy, labels):
        """Perte d'entraînement YOLOv8 (box + cls + dfl), différentiable par rapport à x."""
        xin, meta = self.preprocess(x)
        out = self.net(xin)
        H, W = xin.shape[-2:]
        b = torch.as_tensor(boxes_xyxy, dtype=torch.float32, device=DEVICE).reshape(-1, 4) * meta.r
        b[:, [0, 2]] += meta.left
        b[:, [1, 3]] += meta.top
        xywhn = torch.stack([(b[:, 0] + b[:, 2]) / 2 / W, (b[:, 1] + b[:, 3]) / 2 / H,
                             (b[:, 2] - b[:, 0]) / W, (b[:, 3] - b[:, 1]) / H], 1)
        batch = {"batch_idx": torch.zeros(len(b), device=DEVICE),
                 "cls": torch.as_tensor(labels, dtype=torch.float32, device=DEVICE).view(-1, 1),
                 "bboxes": xywhn}
        total, _ = self.criterion(out, batch)
        return total.sum()



# ----------------------------------------------------------------------------------------
# RT-DETR-L (implémentation et poids Ultralytics, backbone HGNetv2-L)
# ----------------------------------------------------------------------------------------
class UltraRTDetrDetector(Detector):
    family = "Transformer"

    def __init__(self, name: str, weights=None, imgsz=None):
        from ultralytics import RTDETR

        self.name = name
        self.imgsz = imgsz or IMG_SIZE
        self.net = RTDETR(str(weights or WEIGHTS / "rtdetr-l.pt")).model.float().eval().to(DEVICE)
        for p in self.net.parameters():
            p.requires_grad_(False)
        from ultralytics.models.utils.loss import RTDETRDetectionLoss

        self.criterion = RTDETRDetectionLoss(nc=80, use_vfl=True)  # VFL + L1 + GIoU, appariement hongrois

    def preprocess(self, x):
        """Redimensionnement direct en 640x640 (protocole RT-DETR), différentiable."""
        h, w = x.shape[-2:]
        y = F.interpolate(x, size=(self.imgsz, self.imgsz), mode="bilinear", align_corners=False)
        return y, SimpleNamespace(h=h, w=w)

    def raw_forward(self, xin):
        return self.net(xin)

    def postprocess(self, out, meta):
        dec_bboxes, dec_scores = out[1][0], out[1][1]  # [L,1,Q,4] cxcywh normalisé, [L,1,Q,nc] logits
        return _topk_postprocess(dec_bboxes[-1, 0], dec_scores[-1, 0].sigmoid(), meta)

    def loss(self, x, boxes_xyxy, labels):
        xin, meta = self.preprocess(x)
        out = self.net(xin)
        dec_bboxes, dec_scores, enc_bboxes, enc_scores, _ = out[1]  # mode eval : pas de requêtes de débruitage
        targets = {"cls": torch.as_tensor(labels, dtype=torch.long, device=DEVICE), "bboxes": _xyxy_to_cxcywhn(boxes_xyxy, meta),
                   "batch_idx": torch.zeros(len(labels), dtype=torch.long, device=DEVICE), "gt_groups": [len(labels)]}
        # même composition que RTDETRDetectionModel.loss : sortie encodeur + 6 couches de décodeur
        losses = self.criterion((torch.cat([enc_bboxes.unsqueeze(0), dec_bboxes]),
                                 torch.cat([enc_scores.unsqueeze(0), dec_scores])), targets)
        return sum(losses.values())


def _xyxy_to_cxcywhn(boxes_xyxy, meta) -> torch.Tensor:
    b = torch.as_tensor(boxes_xyxy, dtype=torch.float32, device=DEVICE).reshape(-1, 4)
    return torch.stack([(b[:, 0] + b[:, 2]) / 2 / meta.w, (b[:, 1] + b[:, 3]) / 2 / meta.h,
                        (b[:, 2] - b[:, 0]) / meta.w, (b[:, 3] - b[:, 1]) / meta.h], 1)


def _topk_postprocess(boxes, scores, meta):
    """Post-traitement RT-DETR officiel : top-300 sur (requêtes x classes), sans NMS."""
    nc = scores.shape[1]
    flat = scores.flatten()
    top, idx = flat.topk(min(MAX_DET, flat.numel()))
    q, cls = idx // nc, idx % nc
    b = boxes[q]
    xyxy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    xyxy = xyxy * torch.tensor([meta.w, meta.h, meta.w, meta.h], dtype=xyxy.dtype, device=xyxy.device)
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp(0, meta.w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp(0, meta.h)
    keep = top >= CONF_MIN
    return xyxy[keep].cpu().numpy(), top[keep].cpu().numpy(), cls[keep].cpu().numpy().astype(int)


# ----------------------------------------------------------------------------------------
# RT-DETR (implémentation PyTorch officielle, lyuwenyu/RT-DETR)
# ----------------------------------------------------------------------------------------
_RTDETR_SRC = THIRD_PARTY / "RT-DETR/rtdetr_pytorch"
_RTDETR_CFG = {"rtdetr_r18": "rtdetr_r18vd_6x_coco.yml", "rtdetr_r50": "rtdetr_r50vd_6x_coco.yml"}
_RTDETR_W = {"rtdetr_r18": "rtdetr_r18vd_dec3_6x_coco_from_paddle.pth", "rtdetr_r50": "rtdetr_r50vd_6x_coco_from_paddle.pth"}


def _import_rtdetr():
    """Importe uniquement les modules modèle du dépôt officiel.

    Le paquet `src.data` du dépôt dépend d'une ancienne API torchvision (datapoints) ; on enregistre
    donc un paquet `src` vide pour éviter l'exécution de son __init__ et on n'importe que le nécessaire.
    """
    if "src" not in sys.modules:
        if not _RTDETR_SRC.exists():
            raise FileNotFoundError("Cloner https://github.com/lyuwenyu/RT-DETR dans third_party/ (voir README).")
        pkg = types.ModuleType("src")
        pkg.__path__ = [str(_RTDETR_SRC / "src")]
        sys.modules["src"] = pkg
        nn_pkg = types.ModuleType("src.nn")
        nn_pkg.__path__ = [str(_RTDETR_SRC / "src/nn")]
        sys.modules["src.nn"] = nn_pkg
        bb_pkg = types.ModuleType("src.nn.backbone")
        bb_pkg.__path__ = [str(_RTDETR_SRC / "src/nn/backbone")]
        sys.modules["src.nn.backbone"] = bb_pkg
        import src.nn.backbone.presnet  # noqa: F401
        import src.zoo.rtdetr  # noqa: F401
    from src.core import YAMLConfig

    return YAMLConfig


class RTDetrDetector(Detector):
    family = "Transformer"

    def __init__(self, name: str):
        YAMLConfig = _import_rtdetr()
        self.name = name
        cfg = YAMLConfig(str(_RTDETR_SRC / "configs/rtdetr" / _RTDETR_CFG[name]), PResNet={"pretrained": False})
        ckpt = torch.load(WEIGHTS / _RTDETR_W[name], map_location="cpu", weights_only=True)  # tenseurs uniquement, pas de pickle arbitraire
        state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
        self.net = cfg.model
        self.net.load_state_dict(state)
        self.net.eval().to(DEVICE)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.criterion = cfg.criterion.to(DEVICE)  # VFL + L1 + GIoU avec appariement hongrois

    def preprocess(self, x):
        """Redimensionnement direct en 640x640 (protocole officiel RT-DETR), différentiable."""
        h, w = x.shape[-2:]
        y = F.interpolate(x, size=(self.imgsz, self.imgsz), mode="bilinear", align_corners=False)
        return y, SimpleNamespace(h=h, w=w)

    def raw_forward(self, xin):
        return self.net(xin)

    def postprocess(self, out, meta):
        return _topk_postprocess(out["pred_boxes"][0], out["pred_logits"][0].sigmoid(), meta)

    def loss(self, x, boxes_xyxy, labels):
        xin, meta = self.preprocess(x)
        out = self.net(xin)
        cxcywh = _xyxy_to_cxcywhn(boxes_xyxy, meta)
        targets = [{"labels": torch.as_tensor(labels, dtype=torch.long, device=DEVICE), "boxes": cxcywh}]
        losses = self.criterion({"pred_logits": out["pred_logits"], "pred_boxes": out["pred_boxes"]}, targets)
        return sum(v for v in losses.values())

    def candidate_scores(self, x):
        return self.net(self.preprocess(x)[0])["pred_logits"][0].sigmoid().max(1).values

    @torch.no_grad()
    def neck_features(self, img):
        xin, _ = self.preprocess(to_tensor(img))
        return [f.detach().cpu() for f in self.net.encoder(self.net.backbone(xin))]


# ----------------------------------------------------------------------------------------
# Détecteurs torchvision : Faster R-CNN (deux étapes) et RetinaNet (une étape), poids COCO officiels
# ----------------------------------------------------------------------------------------
_INV91 = None


def _to80(labels91: torch.Tensor):
    """Identifiants de catégorie COCO (1..90) -> indices 0..79 ; renvoie (masque des classes connues, indices)."""
    global _INV91
    if _INV91 is None:
        _INV91 = torch.full((92,), -1, dtype=torch.long)
        _INV91[torch.tensor(COCO80_TO_91)] = torch.arange(80)
    idx = _INV91[labels91.cpu().long().clamp(0, 91)]
    return idx >= 0, idx


def _to91(labels80) -> list[int]:
    return [COCO80_TO_91[int(i)] for i in labels80]


class TorchvisionDetector(Detector):
    """Le redimensionnement (côté court 800 px) et la normalisation sont faits par le modèle lui-même, de façon
    différentiable : l'entrée est l'image en pleine résolution, comme pour les autres détecteurs."""
    _BUILD = {"fasterrcnn_r50": ("fasterrcnn_resnet50_fpn", "CNN 2 étapes"),
              "fasterrcnn_mnv3": ("fasterrcnn_mobilenet_v3_large_fpn", "CNN 2 étapes"),
              "retinanet_r50": ("retinanet_resnet50_fpn", "CNN 1 étape")}
    family = "CNN"

    def __init__(self, name: str, weights=None, imgsz=None):
        import torchvision.models.detection as tvd

        torch.hub.set_dir(str(WEIGHTS / "torch_hub"))  # poids lus dans weights/torch_hub/checkpoints (téléchargés sinon)
        fn, self.group = self._BUILD[name]
        kw = ({"score_thresh": CONF_MIN, "detections_per_img": MAX_DET} if name.startswith("retinanet")
              else {"box_score_thresh": CONF_MIN, "box_detections_per_img": MAX_DET})
        self.name = name
        self.net = getattr(tvd, fn)(weights="COCO_V1", **kw)
        if weights:  # modèle affiné : mêmes couches (tête à 91 classes conservée), poids remplacés
            self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.net.eval().to(DEVICE)
        for p in self.net.parameters():
            p.requires_grad_(False)

    def preprocess(self, x):
        return x, SimpleNamespace(h=x.shape[-2], w=x.shape[-1])

    def raw_forward(self, xin):
        return self.net([xin[0]])[0]

    def postprocess(self, out, meta):
        keep, idx = _to80(out["labels"])
        return (out["boxes"].detach().cpu()[keep].numpy(), out["scores"].detach().cpu()[keep].numpy(),
                idx[keep].numpy().astype(int))

    def candidate_scores(self, x):
        return self.net([x[0]])[0]["scores"]

    def loss(self, x, boxes_xyxy, labels):
        """Somme des pertes d'entraînement (RPN + tête pour Faster R-CNN ; classification + régression pour RetinaNet)."""
        target = {"boxes": torch.as_tensor(boxes_xyxy, dtype=torch.float32, device=DEVICE).reshape(-1, 4),
                  "labels": torch.as_tensor(_to91(labels), dtype=torch.long, device=DEVICE)}
        self.net.train()  # les BatchNorm sont gelées (FrozenBatchNorm2d) : seul le calcul des pertes change
        try:
            losses = self.net([x[0]], [target])
        finally:
            self.net.eval()
        return sum(losses.values())

    @torch.no_grad()
    def neck_features(self, img):
        images, _ = self.net.transform([to_tensor(img)[0]])
        feats = list(self.net.backbone(images.tensors).values())
        if self.name == "fasterrcnn_r50":      # niveaux FPN de pas 4, 8, 16, 32, 64
            sel = feats[1:4]
        elif self.name == "retinanet_r50":     # P3, P4, P5 (+ P6, P7)
            sel = feats[:3]
        else:                                  # MobileNetV3-FPN : deux niveaux seulement (pas 16 et 32)
            sel = [None, feats[0], feats[1]]
        return [None if f is None else f.detach().cpu() for f in sel]


# ----------------------------------------------------------------------------------------
# DETR-R50 (implémentation officielle facebookresearch/detr, poids COCO officiels)
# ----------------------------------------------------------------------------------------
_DETR_SRC = THIRD_PARTY / "detr"
_IMAGENET_MEAN, _IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _normalize(x):
    mean = torch.tensor(_IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def _import_detr():
    if not _DETR_SRC.exists():
        raise FileNotFoundError("Code DETR absent : lancer python scripts/setup_data.py")
    import torchvision

    real = torchvision.__version__
    sys.path.insert(0, str(_DETR_SRC))
    try:
        # util/misc.py compare la version de torchvision par ses 3 premiers caractères ("0.2" pour 0.29) et tente
        # alors d'importer des fonctions supprimées depuis longtemps : on présente une version non ambiguë.
        torchvision.__version__ = "0.99.0"
        import models.backbone as detr_backbone
        from hubconf import _make_detr
        from models.detr import SetCriterion
        from models.matcher import HungarianMatcher
    finally:
        torchvision.__version__ = real
        sys.path.remove(str(_DETR_SRC))
    detr_backbone.is_main_process = lambda: False  # pas de téléchargement des poids ImageNet du backbone
    return _make_detr, SetCriterion, HungarianMatcher


class DetrDetector(Detector):
    family = "Transformer"
    group = "Transformer"

    def __init__(self, name: str):
        make, SetCriterion, HungarianMatcher = _import_detr()
        self.name = name
        self.net = make("resnet50", num_classes=91)
        ckpt = torch.load(WEIGHTS / "detr-r50-e632da11.pth", map_location="cpu", weights_only=True)
        self.net.load_state_dict(ckpt["model"])
        self.net.eval().to(DEVICE)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.weights = {"loss_ce": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0}
        self.criterion = SetCriterion(91, HungarianMatcher(cost_class=1, cost_bbox=5, cost_giou=2), self.weights,
                                      eos_coef=0.1, losses=["labels", "boxes"]).to(DEVICE)

    def preprocess(self, x):
        """Protocole officiel : côté court à 800 px (côté long plafonné à 1333), normalisation ImageNet."""
        h, w = x.shape[-2:]
        r = min(800 / min(h, w), 1333 / max(h, w))
        y = F.interpolate(x, size=(round(h * r), round(w * r)), mode="bilinear", align_corners=False)
        return _normalize(y), SimpleNamespace(h=h, w=w)

    def _nested(self, xin):
        """Lot d'une image sans remplissage (le constructeur d'origine modifie des vues en place, ce qu'autograd refuse)."""
        from util.misc import NestedTensor

        return NestedTensor(xin, torch.zeros(xin.shape[0], *xin.shape[-2:], dtype=torch.bool, device=xin.device))

    def raw_forward(self, xin):
        return self.net(self._nested(xin))

    def postprocess(self, out, meta):
        prob = out["pred_logits"][0].softmax(-1)[:, :-1]  # dernière colonne : « pas d'objet »
        scores, labels = prob.max(-1)
        b = out["pred_boxes"][0]
        xyxy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        xyxy = xyxy * torch.tensor([meta.w, meta.h, meta.w, meta.h], dtype=xyxy.dtype, device=xyxy.device)
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp(0, meta.w)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp(0, meta.h)
        known, idx = _to80(labels)
        keep = known & (scores.cpu() >= CONF_MIN)
        return xyxy.detach().cpu()[keep].numpy(), scores.detach().cpu()[keep].numpy(), idx[keep].numpy().astype(int)

    def candidate_scores(self, x):
        return self.raw_forward(self.preprocess(x)[0])["pred_logits"][0].softmax(-1)[:, :-1].max(-1).values

    def loss(self, x, boxes_xyxy, labels):
        xin, meta = self.preprocess(x)
        out = self.raw_forward(xin)
        targets = [{"labels": torch.as_tensor(_to91(labels), dtype=torch.long, device=DEVICE),
                    "boxes": _xyxy_to_cxcywhn(boxes_xyxy, meta)}]
        losses = self.criterion({"pred_logits": out["pred_logits"], "pred_boxes": out["pred_boxes"]}, targets)
        return sum(losses[k] * w for k, w in self.weights.items())

    @torch.no_grad()
    def neck_features(self, img):
        """Sortie de l'encodeur Transformer (pas 32) : seule échelle disponible, rangée au niveau P5."""
        xin, _ = self.preprocess(to_tensor(img))
        feats, pos = self.net.backbone(self._nested(xin))
        src, mask = feats[-1].decompose()
        _, memory = self.net.transformer(self.net.input_proj(src), mask, self.net.query_embed.weight, pos[-1])
        return [None, None, memory.detach().cpu()]


# ----------------------------------------------------------------------------------------
# RF-DETR Base (paquet `rfdetr` de Roboflow, backbone DINOv2, poids COCO officiels)
# ----------------------------------------------------------------------------------------
class RFDetrDetector(Detector):
    family = "Transformer"
    group = "Transformer"

    def __init__(self, name: str):
        from rfdetr import RFDETRBase

        self.name = name
        wrapper = RFDETRBase(pretrain_weights=str(WEIGHTS / "rf-detr-base-coco.pth"), device=DEVICE)
        self.res = int(wrapper.model.resolution)
        self.net = wrapper.model.model.float().eval().to(DEVICE)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.criterion = None
        try:  # perte d'entraînement officielle (appariement hongrois) ; à défaut, voir loss()
            from rfdetr.models.lwdetr import build_criterion_from_config

            # group_detr=1 : en évaluation le modèle n'émet qu'un groupe de 300 requêtes
            cfg = wrapper.model_config.model_copy(update={"group_detr": 1})
            crit, _ = build_criterion_from_config(cfg, wrapper.get_train_config(dataset_dir="."))
            crit.group_detr = 1
            self.criterion = crit.to(DEVICE).eval()
        except Exception as e:  # noqa: BLE001
            print(f"[rfdetr] perte d'entraînement indisponible ({type(e).__name__}: {e}) — objectif de suppression utilisé")

    def preprocess(self, x):
        """Redimensionnement direct à la résolution du modèle (560 × 560), sans anticrénelage, normalisation ImageNet."""
        h, w = x.shape[-2:]
        y = F.interpolate(x, size=(self.res, self.res), mode="bilinear", align_corners=False)
        return _normalize(y), SimpleNamespace(h=h, w=w)

    def raw_forward(self, xin):
        from rfdetr.utilities.tensors import NestedTensor  # lot d'une image sans remplissage (voir DetrDetector._nested)

        return self.net(NestedTensor(xin, torch.zeros(xin.shape[0], *xin.shape[-2:], dtype=torch.bool, device=xin.device)))

    def postprocess(self, out, meta):
        logits = out["pred_logits"][0]
        boxes, scores, cls91 = _topk_raw(out["pred_boxes"][0], logits.sigmoid(), meta)
        known, idx = _to80(cls91)
        keep = known & (scores.cpu() >= CONF_MIN)
        return boxes.detach().cpu()[keep].numpy(), scores.detach().cpu()[keep].numpy(), idx[keep].numpy().astype(int)

    def candidate_scores(self, x):
        return self.raw_forward(self.preprocess(x)[0])["pred_logits"][0].sigmoid().max(1).values

    def loss(self, x, boxes_xyxy, labels):
        xin, meta = self.preprocess(x)
        out = self.raw_forward(xin)
        if self.criterion is None:  # repli : l'attaque maximise l'opposé de la confiance totale
            return -out["pred_logits"][0].sigmoid().max(1).values.sum()
        targets = [{"labels": torch.as_tensor(_to91(labels), dtype=torch.long, device=DEVICE),
                    "boxes": _xyxy_to_cxcywhn(boxes_xyxy, meta)}]
        main = {"pred_logits": out["pred_logits"], "pred_boxes": out["pred_boxes"]}
        losses = self.criterion(main, targets)
        wd = self.criterion.weight_dict
        return sum(v * wd[k] for k, v in losses.items() if k in wd)

    @torch.no_grad()
    def neck_features(self, img):
        """Sortie du projecteur (une seule échelle, pas 16) : rangée au niveau P4."""
        xin, _ = self.preprocess(to_tensor(img))
        try:
            from rfdetr.utilities.tensors import nested_tensor_from_tensor_list

            feats = self.net.backbone(nested_tensor_from_tensor_list(list(xin)))[0]
            return [None, feats[0].tensors.detach().cpu(), None]
        except Exception:  # noqa: BLE001
            return [None, None, None]


def _topk_raw(boxes, scores, meta):
    """Top-300 sur (requêtes x classes) ; renvoie boîtes xyxy en pixels, scores et indices de classe bruts."""
    nc = scores.shape[1]
    flat = scores.flatten()
    top, idx = flat.topk(min(MAX_DET, flat.numel()))
    q, cls = idx // nc, idx % nc
    b = boxes[q]
    xyxy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    xyxy = xyxy * torch.tensor([meta.w, meta.h, meta.w, meta.h], dtype=xyxy.dtype, device=xyxy.device)
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp(0, meta.w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp(0, meta.h)
    return xyxy, top, cls


def load_detector(model_id: str, weights=None, imgsz=None) -> Detector:
    """`model_id` = architecture, éventuellement suivie de '__variante' pour un modèle affiné (poids dans `weights`)."""
    name = model_id.split("__")[0]
    if name.startswith("yolo"):
        det = YoloDetector(name, weights, imgsz)
    elif name in TorchvisionDetector._BUILD:
        det = TorchvisionDetector(name, weights)
    elif name == "detr_r50":
        det = DetrDetector(name)
    elif name == "rfdetr_base":
        det = RFDetrDetector(name)
    elif name.startswith("rtdetr_l"):
        det = UltraRTDetrDetector(name, weights, imgsz)
    else:
        det = RTDetrDetector(name)  # rtdetr_r18 / rtdetr_r50 : dépôt officiel
    det.name = model_id
    return det
