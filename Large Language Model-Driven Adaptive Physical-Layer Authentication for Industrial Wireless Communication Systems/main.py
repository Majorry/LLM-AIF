# -*- coding: utf-8 -*-

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import random
import time
import argparse
import os
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
import joblib

# 锟斤拷锟斤拷锟皆讹拷锟斤拷模锟斤拷
from data_loader import load_csi_data, preprocess_data
from model import AutoEncoder, SVDD, AdaptiveIsolationForest, init_weights, CSITransformerEncoder
from utils import (
    print_model_complexity, evaluate, save_results,
    save_classifier, load_classifier, load_pretrained_model, plot_tsne
)



# -----------------------------
# 锟皆憋拷锟斤拷锟斤拷训锟斤拷锟斤拷锟斤拷
# -----------------------------
def train_autoencoder(X_train, X_test, epochs, batch_size, learning_rate):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 训锟斤拷锟斤拷锟斤拷锟斤拷准锟斤拷 - 锟斤拷锟斤拷锟窖撅拷锟斤拷 (N, 2, 8188) 锟斤拷状
    X_tensor = torch.FloatTensor(X_train).to(device)
    train_dataset = TensorDataset(X_tensor, X_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 锟斤拷锟皆硷拷锟斤拷锟斤拷准锟斤拷
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    test_dataset = TensorDataset(X_test_tensor, X_test_tensor)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 锟斤拷锟斤拷通锟斤拷锟斤拷为2
    input_channels = X_train.shape[1]

    model = AutoEncoder(input_channels=input_channels).to(device)
    # 锟斤拷印模锟酵革拷锟接讹拷锟斤拷息
    model_complexity = print_model_complexity(model, input_channels=input_channels, input_length=8188)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_loss_history = []
    test_loss_history = []

    for epoch in range(epochs):
        # 训锟斤拷锟阶讹拷
        model.train()
        total_train_loss = 0.0
        for data, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
        avg_train_loss = total_train_loss / len(train_loader)
        train_loss_history.append(avg_train_loss)

        # 锟斤拷锟皆阶段ｏ拷锟斤拷证锟斤拷模锟�
        model.eval()
        total_test_loss = 0.0
        with torch.no_grad():
            for data, targets in test_loader:
                outputs = model(data)
                loss = criterion(outputs, targets)
                total_test_loss += loss.item()
        avg_test_loss = total_test_loss / len(test_loader)
        test_loss_history.append(avg_test_loss)

        print(f"AE Epoch [{epoch + 1}/{epochs}], "
              f"Train Loss: {avg_train_loss:.6f}, "
              f"Test Loss: {avg_test_loss:.6f}")

    return model, train_loss_history, test_loss_history


# -----------------------------
# 锟斤拷锟斤拷锟斤拷取锟斤拷锟斤拷
# -----------------------------
def get_ae_features(model, data):
    """
    锟斤拷取锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷
    锟斤拷锟斤拷: data shape = (N, 2, 8188)
    锟斤拷锟�: features shape = (N, 128, 512) -> 展平为 (N, 128*512)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    with torch.no_grad():
        # 锟斤拷锟斤拷锟窖撅拷锟斤拷 (N, 2, 8188) 锟斤拷状,直锟斤拷转锟斤拷为tensor
        data_tensor = torch.FloatTensor(data).to(device)
        features = model.encode(data_tensor)
        # 展平锟斤拷锟斤拷: (N, C, H, W) -> (N, C*H*W)
        features_flat = features.view(features.size(0), -1)
    return features_flat.cpu().numpy()


# -----------------------------
# Transformer Extractor 训锟斤拷锟斤拷锟斤拷
# -----------------------------
def train_transformer_extractor(X_train, X_test, epochs, batch_size, learning_rate, args):
    """
    训锟斤拷 CSITransformerEncoder (Masked CSI Modeling)
    X_train/X_test shape: (N, 2, 8188)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 训锟斤拷锟斤拷锟阶硷拷锟�
    X_tensor = torch.FloatTensor(X_train).to(device)
    train_dataset = TensorDataset(X_tensor, X_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 锟斤拷锟皆硷拷锟斤拷锟斤拷准锟斤拷
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    test_dataset = TensorDataset(X_test_tensor, X_test_tensor)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 锟斤拷锟斤拷通锟斤拷锟斤拷为2
    input_channels = X_train.shape[1]
    seq_len = X_train.shape[2]

    # 锟斤拷锟斤拷 CSITransformerEncoder
    model = CSITransformerEncoder(
        input_channels=input_channels,
        d_model=args.transformer_dim,
        n_head=args.transformer_heads,
        n_layer=args.transformer_layers,
        seq_len=seq_len,
        mask_ratio=args.mask_ratio
    ).to(device)

    print(f"\n===== CSITransformerEncoder =====")
    print(f"  Input channels: {input_channels}")
    print(f"  Model dim: {args.transformer_dim}")
    print(f"  Attention heads: {args.transformer_heads}")
    print(f"  Layers: {args.transformer_layers}")
    print(f"  Mask ratio: {args.mask_ratio}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"=================================\n")

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_loss_history = []
    test_loss_history = []

    for epoch in range(epochs):
        # 训锟斤拷锟阶讹拷
        model.train()
        total_train_loss = 0.0
        num_batches = 0

        for data, _ in train_loader:
            optimizer.zero_grad()
            recon, loss, mask = model(data, mask_ratio=args.mask_ratio)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
            num_batches += 1

        avg_train_loss = total_train_loss / num_batches
        train_loss_history.append(avg_train_loss)

        # 锟斤拷锟皆阶讹拷
        model.eval()
        total_test_loss = 0.0
        num_test_batches = 0

        with torch.no_grad():
            for data, _ in test_loader:
                recon, test_loss, _ = model(data, mask_ratio=0.0)  # No mask during eval
                total_test_loss += test_loss.item()
                num_test_batches += 1

        avg_test_loss = total_test_loss / num_test_batches
        test_loss_history.append(avg_test_loss)

        print(f"Transformer Epoch [{epoch + 1}/{epochs}], "
              f"Train Loss: {avg_train_loss:.6f}, "
              f"Test Loss: {avg_test_loss:.6f}")

    return model, train_loss_history, test_loss_history


# -----------------------------
# Transformer 锟斤拷锟斤拷取锟斤拷锟斤拷
# -----------------------------
def get_transformer_features(model, data):
    """
    锟斤拷取 Transformer 缂栫爜鍣拷锟斤拷锟�
    锟斤拷锟斤拷: data shape = (N, 2, 8188)
    锟斤拷锟�: features shape = (N, d_model)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    with torch.no_grad():
        data_tensor = torch.FloatTensor(data).to(device)
        features = model.get_features(data_tensor)  # (N, d_model)
    return features.cpu().numpy()


# -----------------------------
# 锟斤拷锟斤拷锟斤拷锟斤拷训锟斤拷/锟斤拷锟斤拷锟斤拷锟斤拷
# -----------------------------
def run_model(args):
    # 锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟�
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # 锟斤拷锟斤拷锟叫讹拷
    if args.range in ['400_oats_82', '400_oats_55', '400_oats_32', '40_oats_55']:
        scenario = 'OATS'
    elif args.range in ['300_aap1_82', '300_aap1_55', '300_aap1_32', '50_aap1_55', '200_aap1_55', '100_aap1_55']:
        scenario = 'AAP1'
    elif args.range in ['300_aap2_55', '300_aap2_32', '300_aap2_82', '50_aap2_55', '200_aap2_55', '100_aap2_55']:
        scenario = 'AAP2'
    elif args.range in ['300_gburg_55', '300_gburg_82', '300_gburg_32']:
        scenario = 'GBurg'
    else:
        raise ValueError(f"未知锟斤拷range: {args.range}")

    # 锟斤拷锟斤拷目录锟斤拷锟侥硷拷锟斤拷锟斤拷
    train_data_dir = f"preprocess/processed_data/{scenario}/{args.count}/train"
    test_data_dir = f"preprocess/processed_data/{scenario}/{args.count}/test"

    if args.channels == 2:
        train_legal_file = f"legal_{args.range}_{args.data_split}_{args.normalization}_channel{args.channels}_{args.two_channel}_{args.idx}.npy"
        train_illegal_file = f"illegal_{args.range}_{args.data_split}_{args.normalization}_channel{args.channels}_{args.two_channel}_{args.idx}.npy"
        test_legal_file = f"legal_{args.range}_{args.data_split}_{args.normalization}_channel{args.channels}_{args.two_channel}_{args.idx}.npy"
        test_illegal_file = f"illegal_{args.range}_{args.data_split}_{args.normalization}_channel{args.channels}_{args.two_channel}_{args.idx}.npy"
    else:
        train_legal_file = f"legal_{args.range}_{args.data_split}_{args.normalization}_channel{args.channels}_{args.third_channel}_{args.idx}.npy"
        train_illegal_file = f"illegal_{args.range}_{args.data_split}_{args.normalization}_channel{args.channels}_{args.third_channel}_{args.idx}.npy"
        test_legal_file = f"legal_{args.range}_{args.data_split}_{args.normalization}_channel{args.channels}_{args.third_channel}_{args.idx}.npy"
        test_illegal_file = f"illegal_{args.range}_{args.data_split}_{args.normalization}_channel{args.channels}_{args.third_channel}_{args.idx}.npy"

    # 锟斤拷锟斤拷锟斤拷锟斤拷
    X_train_legal, _ = load_csi_data(train_data_dir, train_legal_file, train_illegal_file)
    X_train_legal = preprocess_data(X_train_legal)
    X_test_legal, X_test_illegal = load_csi_data(test_data_dir, test_legal_file, test_illegal_file)
    X_test_legal = preprocess_data(X_test_legal)
    X_test_illegal = preprocess_data(X_test_illegal)

    # 锟斤拷印原始锟斤拷锟捷达拷小锟斤拷息
    print(f"训锟斤拷锟斤拷锟较凤拷锟斤拷锟斤拷锟斤拷状: {X_train_legal.shape}")
    print(f"锟斤拷锟皆硷拷锟较凤拷锟斤拷锟斤拷锟斤拷状: {X_test_legal.shape}")
    print(f"锟斤拷锟皆硷拷锟角凤拷锟斤拷锟斤拷锟斤拷状: {X_test_illegal.shape}")


    # 锟斤拷锟斤拷锟斤拷锟皆硷拷锟斤拷签
    y_test = np.concatenate([np.ones(len(X_test_legal)), -np.ones(len(X_test_illegal))])
    X_test_combined = np.concatenate([X_test_legal, X_test_illegal])
    train_loss_history = None
    test_loss_history = None

    # ==========================================
    # [锟斤拷锟斤拷] 1. 训锟斤拷前锟斤拷原始锟斤拷锟捷碉拷 t-SNE 锟斤拷锟接伙拷
    # ==========================================
    # 锟斤拷锟斤拷使锟矫诧拷锟皆硷拷(锟斤拷锟斤拷Normal锟斤拷Abnormal)锟斤拷锟桔诧拷原始锟斤拷锟捷的分诧拷锟斤拷锟�
    # 锟斤拷锟斤拷锟� X_test_combined 锟斤拷状为 (N, 2, 8188)锟斤拷plot_tsne 锟斤拷锟皆讹拷展平锟斤拷锟斤拷
    tsne_save_path_raw = f"results/figures/{args.range}_{args.model}_tsne_raw.png"

    plot_tsne(X_test_combined, y_test,
              save_path=tsne_save_path_raw,
              perplexity=5,  # 锟斤拷 perplexity -> 锟接撅拷锟较革拷锟斤拷散/细锟斤拷
              figsize=(5, 4),  # 小锟斤拷锟斤拷
              point_size=30,  # 锟斤拷锟�
              legend_fontsize=10)

    print("\n========== 锟斤拷锟斤拷AE锟斤拷锟斤拷前锟斤拷原始预锟斤拷锟斤拷锟斤拷锟捷ｏ拷锟斤拷锟斤拷锟街讹拷指锟斤拷 ==========")
    # 1. 锟斤拷植锟斤拷约锟斤拷戏锟�/锟角凤拷锟斤拷锟斤拷锟斤拷AE锟斤拷锟斤拷前锟斤拷原始预锟斤拷锟斤拷锟斤拷锟捷ｏ拷
    # X_test_legal/X_test_illegal 锟斤拷AE锟斤拷锟斤拷前锟斤拷锟斤拷锟斤拷锟斤拷锟捷ｏ拷锟斤拷锟斤拷锟皆わ拷锟斤拷锟�
    X_test_normal = X_test_legal  # 锟较凤拷锟斤拷锟斤拷锟斤拷AE锟斤拷锟斤拷前锟斤拷
    X_test_abnormal = X_test_illegal  # 锟角凤拷锟斤拷锟斤拷锟斤拷AE锟斤拷锟斤拷前锟斤拷

    # 2. 展平锟斤拷维锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷一维锟斤拷值锟斤拷取锟斤拷锟斤拷CSI锟斤拷锟捷ｏ拷(n, channels, length) 锟斤拷 (n, channels*length)锟斤拷
    normal_flat = X_test_normal.reshape(X_test_normal.shape[0], -1)
    abnormal_flat = X_test_abnormal.reshape(X_test_abnormal.shape[0], -1)

    # 3. 锟斤拷取锟皆憋拷锟斤拷值锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷值锟斤拷锟斤拷通锟矫ｏ拷
    normal_scores = np.mean(normal_flat, axis=1)  # 每锟斤拷锟较凤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷值
    abnormal_scores = np.mean(abnormal_flat, axis=1)  # 每锟斤拷锟角凤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷值

    # 4. 锟斤拷锟斤拷KS/Cohen's d/Cliff's 锟侥ｏ拷锟斤拷锟斤拷utils锟叫的硷拷锟斤拷锟竭硷拷锟斤拷
    # 注锟解：锟斤拷确锟斤拷utils.py锟斤拷锟斤拷实锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷未锟斤拷装锟斤拷直锟接革拷锟狡硷拷锟斤拷锟竭硷拷
    from scipy.stats import ks_2samp, mannwhitneyu

    # KS统锟斤拷锟斤拷
    ks_stat, _ = ks_2samp(normal_scores, abnormal_scores)

    # Cohen's d
    n1, n2 = len(normal_scores), len(abnormal_scores)
    mean1, mean2 = np.mean(normal_scores), np.mean(abnormal_scores)
    var1, var2 = np.var(normal_scores, ddof=1), np.var(abnormal_scores, ddof=1)
    sp = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1 + n2 - 2)) if (n1 + n2 - 2) != 0 else 0
    cohens_d = (mean1 - mean2) / sp if sp != 0 else 0

    # Cliff's 锟斤拷
    if n1 * n2 == 0:
        cliffs_delta = 0
    else:
        u_stat, _ = mannwhitneyu(normal_scores, abnormal_scores, alternative='two-sided')
        cliffs_delta = (2 * u_stat / (n1 * n2)) - 1

    # 5. 锟斤拷印AE锟斤拷锟斤拷前锟斤拷指锟斤拷锟斤拷
    print(f"AE锟斤拷锟斤拷前 - KS统锟斤拷锟斤拷: {ks_stat:.4f} (越锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷越强)")
    print(f"AE锟斤拷锟斤拷前 - Cohen's d: {cohens_d:.4f} (>0.8为强锟斤拷锟街讹拷)")
    print(f"AE锟斤拷锟斤拷前 - Cliff's 锟斤拷: {cliffs_delta:.4f} (锟斤拷锟斤拷值越锟斤拷锟斤拷锟街讹拷越强)")


    # 锟皆憋拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷取锟斤拷锟斤拷
    if args.use_autoencoder:
        if args.mode == "train":
            print("训锟斤拷 AE 锟斤拷锟斤拷去锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷取...")
            model, train_loss_history, test_loss_history = train_autoencoder(
                X_train_legal, X_test_legal,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate)
            X_train_model = get_ae_features(model, X_train_legal)
            X_test_legal_model = get_ae_features(model, X_test_legal)
            X_test_illegal_model = get_ae_features(model, X_test_illegal)

            # 锟斤拷锟斤拷模锟斤拷
            os.makedirs("model_pt", exist_ok=True)
            model_save_filename = f"{args.range}_{args.data_split}_{args.normalization}_{args.channels}_ae_{args.model}.pt"
            model_save_path = os.path.join("model_pt", model_save_filename)
            torch.save(model.state_dict(), model_save_path)
            print(f"训锟斤拷锟斤拷锟斤拷锟斤拷模锟斤拷锟窖憋拷锟芥到 {model_save_path}")

        elif args.mode == "test":
            model_save_filename = f"50_aap1_55_{args.data_split}_{args.normalization}_{args.channels}_ae_{args.model}.pt"
            model_save_path = os.path.join("model_pt", model_save_filename)
            model = load_pretrained_model(model_save_path, X_train_legal.shape[1])
            X_train_model = get_ae_features(model, X_train_legal)
            X_test_legal_model = get_ae_features(model, X_test_legal)
            X_test_illegal_model = get_ae_features(model, X_test_illegal)
        else:
            raise ValueError("未知锟斤拷模式锟斤拷锟斤拷选锟斤拷 'train' 锟斤拷 'test'")

        X_test_model = np.concatenate([X_test_legal_model, X_test_illegal_model])
        # ==========================================
        # [锟斤拷锟斤拷] 2. 训锟斤拷锟斤拷潜锟节空硷拷锟斤拷锟斤拷锟斤拷 t-SNE 锟斤拷锟接伙拷
        # ==========================================
        # 锟斤拷锟斤拷锟� X_test_model 锟窖撅拷锟斤拷 get_ae_features 展平锟斤拷锟� (N, 128*512)
        tsne_save_path_latent = f"results/figures/{args.range}_{args.model}_tsne_latent.png"

        plot_tsne(X_test_model, y_test,
                  save_path=tsne_save_path_latent,
                  perplexity=50,  # 锟斤拷 perplexity -> 锟接撅拷锟较革拷锟桔硷拷/锟斤拷锟斤拷
                  figsize=(5, 4),  # 小锟斤拷锟斤拷
                  point_size=30,  # 锟斤拷锟�
                  legend_fontsize=10)

    elif args.use_transformer:
        if args.mode == "train":
            print("训锟斤拷 Transformer 锟斤拷锟斤拷取锟斤拷锟斤拷...")
            model, train_loss_history, test_loss_history = train_transformer_extractor(
                X_train_legal, X_test_legal,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                args=args)

            X_train_model = get_transformer_features(model, X_train_legal)
            X_test_legal_model = get_transformer_features(model, X_test_legal)
            X_test_illegal_model = get_transformer_features(model, X_test_illegal)

            # 锟斤拷锟斤拷模锟斤拷
            os.makedirs("model_pt", exist_ok=True)
            model_save_filename = f"{args.range}_{args.data_split}_{args.normalization}_{args.channels}_transformer_{args.model}_dim{args.transformer_dim}_l{args.transformer_layers}_mask{args.mask_ratio}.pt"
            model_save_path = os.path.join("model_pt", model_save_filename)
            torch.save(model.state_dict(), model_save_path)
            print(f"Trained model saved to {model_save_path}")

        elif args.mode == "test":
            model_save_filename = f"{args.range}_{args.data_split}_{args.normalization}_{args.channels}_transformer_{args.model}_dim{args.transformer_dim}_l{args.transformer_layers}_mask{args.mask_ratio}.pt"
            model_save_path = os.path.join("model_pt", model_save_filename)
            model = CSITransformerEncoder(
                input_channels=X_train_legal.shape[1],
                d_model=args.transformer_dim,
                n_head=args.transformer_heads,
                n_layer=args.transformer_layers,
                seq_len=X_train_legal.shape[2],
                mask_ratio=args.mask_ratio
            ).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
            model.load_state_dict(torch.load(model_save_path, map_location=torch.device("cuda" if torch.cuda.is_available() else "cpu")))
            model.eval()

            X_train_model = get_transformer_features(model, X_train_legal)
            X_test_legal_model = get_transformer_features(model, X_test_legal)
            X_test_illegal_model = get_transformer_features(model, X_test_illegal)
        else:
            raise ValueError("未知锟斤拷模式锟斤拷锟斤拷选锟斤拷 'train' 锟斤拷 'test'")

        X_test_model = np.concatenate([X_test_legal_model, X_test_illegal_model])

        # ==========================================
        # Transformer 潜锟节空� t-SNE 锟斤拷锟接伙拷
        # ==========================================
        tsne_save_path_latent = f"results/figures/{args.range}_{args.model}_tsne_transformer_latent.png"

        plot_tsne(X_test_model, y_test,
                  save_path=tsne_save_path_latent,
                  perplexity=50,
                  figsize=(5, 4),
                  point_size=30,
                  legend_fontsize=10)

    else:
        print("锟斤拷使锟斤拷锟皆憋拷锟斤拷锟斤拷锟斤拷直锟斤拷使锟斤拷原始锟斤拷锟斤拷...")
        X_train_model = X_train_legal
        X_test_model = X_test_combined

    # ============ 模锟斤拷训锟斤拷锟斤拷锟斤拷 ============
    extra_info = {}

    if args.model == "ocs":
        print("使锟斤拷 One-Class SVM 模锟斤拷")
        if len(X_train_model.shape) > 2:
            print(f"展平前锟斤拷锟斤拷锟斤拷状: {X_train_model.shape}")
            X_train_model = X_train_model.reshape(X_train_model.shape[0], -1)
            print(f"展平锟斤拷锟斤拷锟斤拷锟斤拷状: {X_train_model.shape}")

        clf = OneClassSVM(nu=args.svm_nu, kernel="rbf", gamma="scale")
        clf.fit(X_train_model)

    elif args.model == "svdd":
        print("使锟斤拷 SVDD 模锟斤拷")
        clf = SVDD(C=args.svdd_C, kernel="rbf", gamma="scale")
        clf.fit(X_train_model)
        extra_info["svdd_iterations"] = clf.iteration_logs

    elif args.model == "iforest":
        print("使锟斤拷 Isolation Forest 模锟斤拷")
        print(f"锟斤拷锟斤拷锟斤拷锟斤拷: n_estimators={args.if_n_estimators}, "
              f"max_samples={args.if_max_samples}, "
              f"contamination={args.if_contamination}, "
              f"random_state={args.seed}")
        if len(X_train_model.shape) > 2:
            print(f"展平前锟斤拷锟斤拷锟斤拷状: {X_train_model.shape}")
            X_train_model = X_train_model.reshape(X_train_model.shape[0], -1)
            print(f"展平锟斤拷锟斤拷锟斤拷锟斤拷状: {X_train_model.shape}")
        # 锟斤拷准 Isolation Forest 实锟斤拷锟斤拷
        clf = IsolationForest(
            n_estimators=args.if_n_estimators,
            max_samples=args.if_max_samples,
            contamination=args.if_contamination,
            random_state=args.seed,
            n_jobs=-1
        )
        clf.fit(X_train_model)

        # 锟斤拷锟斤拷 Isolation Forest 锟斤拷统锟斤拷锟斤拷息
        extra_info["iforest_threshold"] = clf.threshold_ if hasattr(clf, "threshold_") else None
        extra_info["iforest_score_mean"] = float(np.mean(clf.score_samples(X_train_model)))
        extra_info["iforest_score_std"] = float(np.std(clf.score_samples(X_train_model)))

    elif args.model == "adaiforest":
        print("使锟斤拷 Adaptive Isolation Forest 模锟斤拷")
        print(f"锟斤拷锟斤拷锟斤拷锟斤拷: n_estimators={args.if_n_estimators}, "
              f"max_samples={args.if_max_samples}, "
              f"random_state={args.seed}")

        clf = AdaptiveIsolationForest(
            n_estimators=args.if_n_estimators,
            max_samples=args.if_max_samples,
            random_state=args.seed,
            n_jobs=-1
        )
        clf.fit(X_train_model)

        # 锟斤拷锟斤拷 Isolation Forest 锟斤拷一些统锟斤拷锟斤拷息
        extra_info["adaptive_threshold"] = clf.threshold_

    else:
        raise ValueError("未识锟斤拷锟侥ｏ拷锟窖★拷锟斤拷锟窖★拷锟� 'ocs'锟斤拷'svdd' 锟斤拷 'adaiforest'锟斤拷")

    # 锟斤拷锟斤拷锟斤拷锟斤拷锟侥ｏ拷锟�
    save_classifier(clf, args)

    # 模锟斤拷锟斤拷锟斤拷
    print(f"\n锟斤拷始锟斤拷锟斤拷 {args.model.upper()} 模锟斤拷...")
    if args.model != "adaiforest":
        if len(X_test_model.shape) > 2:
            print(f"展平前锟斤拷锟斤拷锟斤拷状: {X_test_model.shape}")
            X_test_model = X_test_model.reshape(X_test_model.shape[0], -1)
            print(f"展平锟斤拷锟斤拷锟斤拷锟斤拷状: {X_test_model.shape}")
    else:
        print("No flatten!")

    # 锟斤拷锟斤拷预训锟斤拷锟侥凤拷锟斤拷锟斤拷
    clf = load_classifier(args)
    # 锟截硷拷锟睫改ｏ拷锟斤拷锟斤拷model_type锟斤拷args.model锟斤拷
    evaluation_results = evaluate(clf, X_test_model, y_test, model_type=args.model)

    # 保存CSV
    if args.save_csv and args.mode == "train":
        if not args.use_autoencoder and not args.use_transformer:
            train_loss_history = []
            test_loss_history = []
        save_results(train_loss_history, test_loss_history, evaluation_results, args, extra_info=extra_info)


# -----------------------------
# 锟斤拷锟斤拷锟叫诧拷锟斤拷锟斤拷锟斤拷
# -----------------------------
# -----------------------------
# Main entry point
# -----------------------------
if __name__ == "__main__":
    from arguments import parse_args
    args = parse_args()

    # Handle if_max_samples parameter
    if args.if_max_samples != 'auto':
        try:
            args.if_max_samples = int(args.if_max_samples)
        except ValueError:
            print(f"Warning: if_max_samples parameter '{args.if_max_samples}' is invalid, using default 'auto'")
            args.if_max_samples = 'auto'

    run_model(args)