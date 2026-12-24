"""
ELGMF - Module 3 : CNN fine-tuning et extraction d'embeddings
"""

import os, time, copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torchvision.models as tvm
from elgmf.dataset import (BrainMRIDataset, get_train_transform, get_val_transform,
                     get_dataloader)
from elgmf.config import *



# -- Helper poids pre-entraines ------------------------------------------------

def _safe_weights(weights_cls):
    """
    Charge les poids ImageNet pre-entraines.
    PyTorch gere automatiquement le cache local (~/.cache/torch/hub/checkpoints/).
    Si les poids sont deja en cache, aucune connexion reseau n'est necessaire.
    Si le telechargement echoue, initialisation aleatoire avec avertissement.
    """
    try:
        return weights_cls.DEFAULT
    except Exception as e:
        print(f"  [WARN] Impossible de charger les poids ImageNet : {e}")
        print("  [WARN] Initialisation aleatoire. Les performances seront degradees.")
        print("  [WARN] Verifiez votre connexion internet ou pre-telechargez les poids.")
        return None

# -- Construction des modeles ---------------------------------------------------

def seed_everything(seed):
    """Seed python, numpy and torch (used for the independent members of a deep ensemble)."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_cnn(backbone_name, n_classes, pretrained=True):
    """
    Construit un CNN avec tete de classification pour fine-tuning.
    Retourne (model, feature_dim).
    """
    pretrained = pretrained and PRETRAINED   # ELGMF_PRETRAINED=0 disables the ImageNet download (tests)
    if backbone_name == "mobilenet_v2":
        model = tvm.mobilenet_v2(
            weights=_safe_weights(tvm.MobileNet_V2_Weights) if pretrained else None)
        feat_dim = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(feat_dim, n_classes)
        )
        # Geler tout sauf les 2 derniers blocs + classifier
        for param in model.features[:-4].parameters():
            param.requires_grad = False

    elif backbone_name == "efficientnet_b0":
        model = tvm.efficientnet_b0(
            weights=_safe_weights(tvm.EfficientNet_B0_Weights) if pretrained else None)
        feat_dim = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(feat_dim, n_classes)
        )
        for param in model.features[:-3].parameters():
            param.requires_grad = False

    elif backbone_name == "squeezenet1_0":
        model = tvm.squeezenet1_0(
            weights=_safe_weights(tvm.SqueezeNet1_0_Weights) if pretrained else None)
        feat_dim = 512
        model.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Conv2d(512, n_classes, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        model.num_classes = n_classes
        for name, param in model.named_parameters():
            if 'features.0' in name or 'features.1' in name:
                param.requires_grad = False
        feat_dim = 512
    else:
        raise ValueError(f"Backbone inconnu: {backbone_name}")

    return model, feat_dim


def get_embedding_extractor(model, backbone_name):
    """
    Cree un extracteur d'embeddings a partir du backbone (sans tete).
    Retourne une fonction qui prend un batch de tenseurs et retourne embeddings.
    """
    if backbone_name == "mobilenet_v2":
        extractor = nn.Sequential(
            model.features,
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
    elif backbone_name == "efficientnet_b0":
        extractor = nn.Sequential(
            model.features,
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
    elif backbone_name == "squeezenet1_0":
        extractor = nn.Sequential(
            model.features,
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
    return extractor


# -- Fine-tuning ----------------------------------------------------------------

def finetune_cnn(backbone_name, train_paths, train_labels,
                 val_paths, val_labels, n_classes, fold_idx,
                 device=None, force=False, tag="", seed=None, save_dir=None):
    """
    Fine-tune un CNN sur les donnees d'entrainement.
    Sauvegarde le meilleur modele.
    Retourne le modele fine-tune et les metriques d'entrainement.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # tag / seed / save_dir are only used by the deep-ensemble baseline (independent members);
    # the defaults reproduce the ELGMF experts exactly.
    save_dir = save_dir or MODEL_DIR
    save_path = os.path.join(save_dir,
                             f"cnn_{backbone_name}{tag}_fold{fold_idx}.pth")

    if seed is not None:
        seed_everything(seed)
    model, feat_dim = build_cnn(backbone_name, n_classes)
    model = model.to(device)

    if not force and os.path.exists(save_path):
        print(f"  [Cache] Loading {backbone_name} fold{fold_idx}")
        model.load_state_dict(torch.load(save_path, map_location=device))
        return model, feat_dim, {}

    print(f"  Fine-tuning {backbone_name} fold{fold_idx} on {device}...")

    train_loader = get_dataloader(train_paths, train_labels,
                                  get_train_transform(),
                                  batch_size=FINETUNE_BATCH, shuffle=True)
    val_loader   = get_dataloader(val_paths, val_labels,
                                  get_val_transform(),
                                  batch_size=FINETUNE_BATCH, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=FINETUNE_LR)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=2,
                                  factor=0.5)

    best_acc  = 0.0
    best_wts  = copy.deepcopy(model.state_dict())
    patience_counter = 0
    history = {'train_loss': [], 'val_acc': []}
    t0 = time.time()

    for epoch in range(FINETUNE_EPOCHS):
        # Train
        model.train()
        running_loss = 0.0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            if backbone_name == "squeezenet1_0":
                out = out.view(out.size(0), -1)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # Val
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                out = model(imgs)
                if backbone_name == "squeezenet1_0":
                    out = out.view(out.size(0), -1)
                preds = out.argmax(dim=1)
                correct += (preds == lbls).sum().item()
                total   += lbls.size(0)

        val_acc = correct / total
        scheduler.step(val_acc)
        history['train_loss'].append(running_loss / len(train_loader))
        history['val_acc'].append(val_acc)

        print(f"    Epoch {epoch+1}/{FINETUNE_EPOCHS} | "
              f"loss={running_loss/len(train_loader):.4f} | "
              f"val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= FINETUNE_PATIENCE:
            print(f"    Early stopping at epoch {epoch+1}")
            break

    elapsed = time.time() - t0
    print(f"  Best val acc: {best_acc:.4f} | Time: {elapsed:.1f}s")
    model.load_state_dict(best_wts)
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    history['train_time'] = elapsed
    history['best_val_acc'] = best_acc
    return model, feat_dim, history


# -- Extraction d'embeddings ----------------------------------------------------

def extract_embeddings(model, backbone_name, paths, labels,
                       device=None, batch_size=16):
    """
    Extrait les embeddings CNN pour un ensemble d'images.
    Retourne (embeddings, labels).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    extractor = get_embedding_extractor(model, backbone_name).to(device)
    extractor.eval()

    loader = get_dataloader(paths, labels, get_val_transform(),
                            batch_size=batch_size, shuffle=False)
    all_embs, all_lbls = [], []

    with torch.no_grad():
        for imgs, lbls in loader:
            imgs = imgs.to(device)
            embs = extractor(imgs)
            all_embs.append(embs.cpu().numpy())
            all_lbls.append(lbls.numpy())

    return np.concatenate(all_embs), np.concatenate(all_lbls)


def predict_head_proba(model, backbone_name, paths, device=None, batch_size=32):
    """
    Softmax probabilities of the fine-tuned CNN head (not the SVM), for a list of image paths.
    Returns (probs, logits), both of shape (n, n_classes).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    loader = get_dataloader(paths, np.zeros(len(paths), dtype=int), get_val_transform(),
                            batch_size=batch_size, shuffle=False)
    probs, logits = [], []
    with torch.no_grad():
        for imgs, _ in loader:
            out = model(imgs.to(device))
            if backbone_name == "squeezenet1_0":
                out = out.view(out.size(0), -1)
            logits.append(out.float().cpu().numpy())
            probs.append(torch.softmax(out.float(), dim=1).cpu().numpy())
    return np.concatenate(probs), np.concatenate(logits)


def extract_embeddings_for_fold(backbone_name, model, all_paths, fold_dict,
                                fold_idx, device=None, force=False):
    """
    Extrait les embeddings pour tous les splits d'un fold.
    Gestion du cache.
    """
    results = {}
    for split_name in ['train', 'val_calib', 'val_tune', 'test']:
        idx   = fold_dict[split_name]
        paths = all_paths[idx]
        cache = os.path.join(FEAT_DIR,
                f"emb_{backbone_name}_{split_name}_fold{fold_idx}.npy")

        if not force and os.path.exists(cache):
            embs = np.load(cache)
            print(f"  [Cache] Emb {backbone_name} {split_name}: {embs.shape}")
        else:
            print(f"  Extracting embeddings {backbone_name} {split_name}...")
            embs, _ = extract_embeddings(model, backbone_name, paths,
                                         np.zeros(len(paths), dtype=int),
                                         device=device)
            np.save(cache, embs)
            print(f"  -> shape: {embs.shape}")

        results[split_name] = embs
    return results


if __name__ == "__main__":
    print("=== Test CNN module ===")
    from elgmf.dataset import load_dataset, make_folds
    paths, lbls, cls, _ = load_dataset()
    folds = make_folds(paths, lbls)
    fold = folds[0]
    model, feat_dim, hist = finetune_cnn(
        "mobilenet_v2",
        paths[fold['train']], lbls[fold['train']],
        paths[fold['val_calib']], lbls[fold['val_calib']],
        n_classes=len(cls), fold_idx=0
    )
    print(f"Feature dim: {feat_dim}")
