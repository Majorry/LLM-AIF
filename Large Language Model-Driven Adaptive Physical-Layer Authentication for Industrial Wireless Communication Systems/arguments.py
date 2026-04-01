# -*- coding: utf-8 -*-
"""
Shared argument parser for AAIF project.
All scripts should import arguments from this module.
"""
import argparse


def get_parser():
    """Create and return the shared argument parser."""
    parser = argparse.ArgumentParser(
        description="CSI合法/非法识别系统 - 支持AE和Transformer特征提取，结合OC-SVM/SVDD/Isolation Forest认证"
    )

    # Data configuration
    parser.add_argument('--range', type=str,
                        choices=['300_aap1_55', '300_aap1_32', '300_aap1_82', '200_aap1_55', '100_aap1_55',
                                 '50_aap1_55',
                                 '300_aap2_55', '300_aap2_82', '50_aap2_55', '300_aap2_32', '200_aap2_55',
                                 '100_aap2_55',
                                 '300_gburg_55', '300_gburg_82', '300_gburg_32',
                                 '400_oats_55', '400_oats_82', '400_oats_32', '40_oats_55'],
                        default='50_aap1_55', help='数据范围与场景选择')
    parser.add_argument('--data_split', default='4_1', type=str,
                        choices=['random_82', 'random_55', 'random_28', 'sequence', '2_1', '3_1', '4_1', '5_1', '6_1'],
                        help='数据划分方式')
    parser.add_argument('--idx', type=int, default=1, help='数据索引')
    parser.add_argument('--channels', type=int, choices=[2, 3], default=2, help='通道数：2 或 3')
    parser.add_argument('--two_channel', type=str, default='real_imag',
                        choices=['real_imag', 'magnitude_phase'], help='二通道组成选项')
    parser.add_argument('--third_channel', type=str, default='all_magnitude',
                        choices=['magnitude', 'phase', 'all_magnitude', 'all_phase'], help='第三通道选项')
    parser.add_argument('--normalization', type=str, choices=['none', 'minmax', 'standardize'], default='minmax',
                        help='数据归一化方法')

    # Model configuration
    parser.add_argument('--model', type=str, choices=['ocs', 'svdd', 'iforest', 'adaiforest'], default='ocs',
                        help='认证模型选择："ocs"表示One-Class SVM，"svdd"表示SVDD，"iforest"表示Isolation Forest')

    # Feature extractor configuration
    parser.add_argument('--use_autoencoder', action='store_true',
                        help='是否使用自编码器进行去噪并提取特征')
    parser.add_argument('--use_transformer', action='store_true',
                        help='是否使用Transformer特征提取器')

    # Transformer specific arguments
    parser.add_argument('--transformer_dim', type=int, default=256,
                        help='Transformer模型维度')
    parser.add_argument('--transformer_heads', type=int, default=8,
                        help='Transformer attention头数')
    parser.add_argument('--transformer_layers', type=int, default=6,
                        help='Transformer Encoder层数')
    parser.add_argument('--mask_ratio', type=float, default=0.15,
                        help='CSI Mask比例 (0.0-1.0)')

    # Training configuration
    parser.add_argument('--save_csv', action='store_true', help='是否保存loss历史记录和评估结果为CSV文件')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--count', type=int, help='用户对数量')
    parser.add_argument('--batch_size', type=int, default=32, help='训练批次大小')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='学习率')

    # OC-SVM parameters
    parser.add_argument('--svm_nu', type=float, default=0.9, help='One-Class SVM的nu参数')

    # SVDD parameters
    parser.add_argument('--svdd_C', type=float, default=0.1, help='SVDD中的C参数')

    # Isolation Forest parameters
    parser.add_argument('--if_contamination', type=float, default=0.5,
                        help='Isolation Forest污染比例')
    parser.add_argument('--if_n_estimators', type=int, default=100,
                        help='Isolation Forest的树的数量')
    parser.add_argument('--if_max_samples', type=str, default='auto',
                        help='Isolation Forest每棵树的最大样本数，可以是整数或"auto"')

    # Other parameters
    parser.add_argument('--pca_components', type=int, default=2, help='使用PCA时降维的目标维度（通常为2）')
    parser.add_argument('--seed', type=int, default=42, help='随机种子，保证实验结果可复现')
    parser.add_argument('--mode', type=str, choices=['train', 'test'], default='train',
                        help='模式选择：train 训练 / test 测试')

    return parser


def parse_args():
    """Parse arguments using the shared parser."""
    return get_parser().parse_args()
