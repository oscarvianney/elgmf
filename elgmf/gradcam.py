"""
ELGMF - Module 5 : Grad-CAM et focus score
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
import torchvision.transforms as T
from elgmf.dataset import get_val_transform
from elgmf.config import *


# -- Grad-CAM ------------------------------------------------------------------

class GradCAM:
    """Grad-CAM standard pour CNN PyTorch."""

    def __init__(self, model, backbone_name):
        self.model         = model
        self.backbone_name = backbone_name
        self.gradients     = None
        self.activations   = None
        self._register_hooks()

    def _get_target_layer(self):
        bn = self.backbone_name
        if bn == "mobilenet_v2":
            return self.model.features[-1]
        elif bn == "efficientnet_b0":
            return self.model.features[-1]
        elif bn == "squeezenet1_0":
            return self.model.features[-1]
        raise ValueError(f"Unknown backbone: {bn}")

    def _register_hooks(self):
        layer = self._get_target_layer()

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self._handles = [layer.register_forward_hook(forward_hook),
                         layer.register_full_backward_hook(backward_hook)]

    def remove(self):
        """Detach the hooks (several GradCAM objects on one model would otherwise pile up hooks)."""
        for h in getattr(self, "_handles", []):
            h.remove()
        self._handles = []

    def generate(self, img_tensor, class_idx=None):
        """
        Genere la carte Grad-CAM pour img_tensor.
        img_tensor : (1, 3, H, W)
        Retourne : numpy array (H, W) normalise [0, 1]
        """
        self.model.eval()
        img_tensor = img_tensor.requires_grad_(True)

        output = self.model(img_tensor)
        if self.backbone_name == "squeezenet1_0":
            output = output.view(output.size(0), -1)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward()

        # Global average pooling des gradients
        gradients   = self.gradients[0]          # (C, h, w)
        activations = self.activations[0]        # (C, h, w)

        weights = gradients.mean(dim=(1, 2))     # (C,)
        cam = (weights[:, None, None] * activations).sum(dim=0)
        cam = F.relu(cam)

        # Resize vers IMG_SIZE
        cam = cam.unsqueeze(0).unsqueeze(0)
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE),
                            mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        # Normalisation min-max
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam, class_idx


class GradCAMPlusPlus(GradCAM):
    """GradCAM++ - approximation plus legere."""

    def generate(self, img_tensor, class_idx=None):
        self.model.eval()
        img_tensor = img_tensor.requires_grad_(True)
        output = self.model(img_tensor)
        if self.backbone_name == "squeezenet1_0":
            output = output.view(output.size(0), -1)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward()

        gradients   = self.gradients[0]
        activations = self.activations[0]

        # GradCAM++ weighting
        alpha_num   = gradients ** 2
        alpha_denom = 2 * gradients**2 + \
                      (activations * gradients**3).sum(dim=(1,2),
                       keepdim=True) + 1e-7
        alpha   = alpha_num / alpha_denom
        weights = (alpha * F.relu(gradients)).mean(dim=(1, 2))
        cam = (weights[:, None, None] * activations).sum(dim=0)
        cam = F.relu(cam)

        cam = cam.unsqueeze(0).unsqueeze(0)
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE),
                            mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        c_min, c_max = cam.min(), cam.max()
        if c_max - c_min > 1e-8:
            cam = (cam - c_min) / (c_max - c_min)
        else:
            cam = np.zeros_like(cam)
        return cam, class_idx


# -- Focus score ----------------------------------------------------------------

def compute_focus_score(cam, eps=GRAD_CAM_EPS):
    """
    R_i(x) = max(A) / (mean(A) + eps)
    cam : numpy array [H, W] normalise [0,1]
    """
    max_val  = cam.max()
    mean_val = cam.mean()
    return float(max_val / (mean_val + eps))


def compute_focus_scores_batch(model, backbone_name, paths, device=None,
                               method='gradcam', batch_size=1,
                               class_indices=None, return_pred=False):
    """
    Calcule les focus scores Grad-CAM pour un ensemble d'images.
    Retourne array de focus scores.

    class_indices : None (default, paper) = Grad-CAM of the class predicted by the softmax head of the
                    CNN; otherwise one class index per image (used to test the SVM-class variant).
    return_pred   : if True, also return the class index used for each image.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    transform = get_val_transform()

    if method == 'gradcam':
        cam_obj = GradCAM(model, backbone_name)
    else:
        cam_obj = GradCAMPlusPlus(model, backbone_name)

    scores, used = [], []
    t0 = time.time()
    try:
        for i, path in enumerate(paths):
            try:
                img = Image.open(path).convert("RGB")
                tensor = transform(img).unsqueeze(0).to(device)
                cls = None if class_indices is None else int(class_indices[i])
                cam, pred_cls = cam_obj.generate(tensor, cls)
                score  = compute_focus_score(cam)
                scores.append(score)
                used.append(int(pred_cls))
            except Exception as e:
                scores.append(1.0)  # valeur neutre en cas d'erreur
                used.append(-1)
            if (i+1) % 100 == 0:
                print(f"    GradCAM progress: {i+1}/{len(paths)}")
    finally:
        cam_obj.remove()

    elapsed = time.time() - t0
    print(f"  Focus scores: {len(scores)} images, {elapsed:.1f}s "
          f"({elapsed/max(len(paths),1)*1000:.1f}ms/img)")
    if return_pred:
        return np.array(scores, dtype=np.float32), np.array(used, dtype=np.int64)
    return np.array(scores, dtype=np.float32)


def compute_focus_scores_for_fold(cnn_models, all_paths, fold_dict,
                                  fold_idx, device=None,
                                  method='gradcam', force=False):
    """
    Calcule et cache les focus scores pour tous les experts CNN et tous les splits.
    Retourne dict: {backbone_name: {split: array}}
    """
    results = {}
    for bname, model in cnn_models.items():
        results[bname] = {}
        for split in ['val_calib', 'val_tune', 'test']:
            idx   = fold_dict[split]
            paths = all_paths[idx]
            cache = os.path.join(FEAT_DIR,
                    f"focus_{bname}_{method}_{split}_fold{fold_idx}.npy")

            if not force and os.path.exists(cache):
                scores = np.load(cache)
                print(f"  [Cache] Focus {bname} {split}: {len(scores)} scores")
            else:
                print(f"  Computing focus scores: {bname} {split}...")
                scores = compute_focus_scores_batch(
                    model, bname, paths, device=device, method=method)
                np.save(cache, scores)

            results[bname][split] = scores

    return results


def compute_r0(focus_scores_dict, split='val_calib'):
    """
    Calcule r0 = moyenne des focus scores CNN sur val_calib.
    focus_scores_dict : {backbone: {split: array}}
    """
    all_scores = []
    for bname, splits in focus_scores_dict.items():
        if split in splits:
            all_scores.extend(splits[split].tolist())
    r0 = float(np.mean(all_scores)) if all_scores else 1.0
    print(f"  r0 computed on {split}: {r0:.4f}")
    return r0


# -- Visualisation Grad-CAM ----------------------------------------------------

def visualize_gradcam_cases(cases, cnn_models, all_paths, all_labels,
                            class_names, fold_idx, device=None,
                            save_dir=FIG_DIR, row_labels=None,
                            elgmf_decisions=None, elgmf_conf=None,
                            theta=None, expert_preds=None, expert_focus=None):
    """
    Figure 6 : visualisation qualitative Grad-CAM pour quelques cas.
    cases            : liste d indices de test
    cnn_models       : dict {backbone: model}
    row_labels       : labels de ligne ex. ['Correct','Misclassified','Rejected']
    elgmf_decisions  : array de decisions ELGMF sur le test set (-1 = rejet)
    elgmf_conf       : array de confiances fusionnees Conf(x)
    theta            : seuil de rejet theta*
    expert_preds     : dict {backbone: array} classe predite par l'expert SVM construit sur ce reseau, pour chaque
                       image de test. Si fourni, c'est cette classe qui est affichee sous le panneau (l'expert que
                       ELGMF fusionne) et non la classe de la tete softmax du reseau (celle que Grad-CAM explique).
    expert_focus     : dict {backbone: array} score de focus R_i de chaque image de test (valeurs du cache, celles
                       qu'ELGMF utilise). Si fourni, il remplace la valeur recalculee ici.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(save_dir, exist_ok=True)
    n_cases   = len(cases)
    n_experts = len(cnn_models)
    transform = get_val_transform()

    # Taille de figure augmentee pour lisibilite
    fig, axes = plt.subplots(n_cases, n_experts + 1,
                             figsize=(5 * (n_experts + 1), 4.5 * n_cases))
    if n_cases == 1:
        axes = axes[np.newaxis, :]

    # Noms courts des experts pour les titres
    expert_short = {
        'mobilenet_v2':    'MobileNetV2',
        'efficientnet_b0': 'EfficientNet-B0',
        'squeezenet1_0':   'SqueezeNet 1.0',
    }

    # Titres de colonnes (une seule fois, sur la premiere ligne)
    axes[0, 0].set_title('Input image', fontsize=11, fontweight='bold', pad=6)
    for col, bname in enumerate(cnn_models.keys(), start=1):
        axes[0, col].set_title(expert_short.get(bname, bname),
                               fontsize=11, fontweight='bold', pad=6)

    for row, img_idx in enumerate(cases):
        path       = all_paths[img_idx]
        true_label = all_labels[img_idx]
        img_orig   = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        img_arr    = np.array(img_orig) / 255.0

        # Label de ligne a gauche si fourni
        if row_labels and row < len(row_labels):
            axes[row, 0].set_ylabel(row_labels[row],
                                    fontsize=12, fontweight='bold',
                                    rotation=90, va='center')

        # Image originale
        axes[row, 0].imshow(img_orig)

        # Ligne 1 : vraie classe
        axes[row, 0].text(0.5, -0.04,
                          f'True: {class_names[true_label]}',
                          transform=axes[row, 0].transAxes,
                          ha='center', va='top', fontsize=10,
                          color='#1F4E79', fontweight='bold')

        # Ligne 2 : decision ELGMF si fournie
        if elgmf_decisions is not None and elgmf_conf is not None:
            dec  = elgmf_decisions[img_idx]
            conf = elgmf_conf[img_idx]
            if dec == -1:
                status_txt   = 'ELGMF: REJECTED'
                status_color = '#C0392B'
            else:
                pred_name    = class_names[dec]
                is_right     = (dec == true_label)
                mark         = u'✓' if is_right else u'✗'
                status_txt   = f'ELGMF: {mark} {pred_name}'
                status_color = '#1E5631' if is_right else '#C0392B'
            th_str = f'  Conf={conf:.3f}' + (f' < {theta:.3f}' if (dec == -1 and theta) else
                                              f' > {theta:.3f}' if theta else '')
            axes[row, 0].text(0.5, -0.13,
                              status_txt + th_str,
                              transform=axes[row, 0].transAxes,
                              ha='center', va='top', fontsize=9.5,
                              color=status_color, fontweight='bold')

        axes[row, 0].axis('off')

        for col, (bname, model) in enumerate(cnn_models.items(), start=1):
            model_d = model.to(device)
            cam_obj = GradCAM(model_d, bname)
            tensor  = transform(img_orig).unsqueeze(0).to(device)

            try:
                cam, pred_cls = cam_obj.generate(tensor)
                heatmap = cm.jet(cam)[:, :, :3]
                overlay = 0.5 * img_arr + 0.5 * heatmap
                overlay = np.clip(overlay, 0, 1)
                focus   = compute_focus_score(cam)
                if expert_focus is not None and bname in expert_focus:
                    focus = float(expert_focus[bname][img_idx])
                if expert_preds is not None and bname in expert_preds:
                    pred_cls = int(expert_preds[bname][img_idx])

                axes[row, col].imshow(overlay)

                # Couleur de la prediction : rouge si faux, vert si correct
                is_correct = (pred_cls == true_label)
                pred_color = '#1E5631' if is_correct else '#C0392B'
                pred_symbol = u'\u2713' if is_correct else u'\u2717'

                # Texte en bas de chaque panneau
                axes[row, col].text(
                    0.5, -0.04,
                    f'{pred_symbol} Pred: {class_names[pred_cls]}  '
                    f'$R_i$={focus:.2f}',
                    transform=axes[row, col].transAxes,
                    ha='center', va='top', fontsize=9.5,
                    color=pred_color, fontweight='bold')

            except Exception as e:
                axes[row, col].text(0.5, 0.5, f'Error: {str(e)[:30]}',
                                    ha='center', va='center', fontsize=9,
                                    transform=axes[row, col].transAxes)
            axes[row, col].axis('off')

    # Pas de suptitle : le titre sera fourni par le caption LaTeX
    plt.tight_layout(rect=[0.07, 0.0, 1, 1])
    path_out = os.path.join(save_dir, f'fig6_gradcam_fold{fold_idx}.pdf')
    plt.savefig(path_out, dpi=300, bbox_inches='tight')
    path_png = path_out.replace('.pdf', '.png')
    plt.savefig(path_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [Figure 6] Saved: {path_out}")
    return path_out
