"""Legacy experimental helpers. Call explicitly with your own paths."""

import logging
import os

import librosa
import numpy as np
from scipy.stats import pearsonr


def compute_mfcc(y, sr, n_fft, hop_length, n_mfcc):
    """
    计算音频的 MFCC（梅尔频率倒谱系数）
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mfcc=n_mfcc)
    # 归一化 MFCC
    mfcc = (mfcc - mfcc.min()) / (mfcc.max() - mfcc.min() + 1e-10)
    return mfcc


def calculate_kl_divergence(p, q, eps=1e-10):
    """
    计算两个概率分布之间的 KL 散度
    """
    # 将输入归一化为概率分布
    p = (p + eps) / (np.sum(p) + eps)
    q = (q + eps) / (np.sum(q) + eps)
    # 计算 KL 散度
    return np.sum(p * np.log(p / q))


def calculate_pearson_correlation(p, q):
    """
    计算两个信号之间的皮尔逊相关系数
    """
    return pearsonr(p.flatten(), q.flatten())[0]


def load_and_process_audio(wav_path, sr, n_fft, hop_length, n_mfcc):
    """
    加载音频文件并生成归一化的 MFCC
    """
    # 加载音频
    y, _ = librosa.load(wav_path, sr=sr)
    # 计算 MFCC
    mfcc = compute_mfcc(y, sr, n_fft=n_fft, hop_length=hop_length, n_mfcc=n_mfcc)
    return mfcc


def process_audio_files(folder_path, n_fft, hop_length, n_mfcc, target_sample_rate):
    """
    处理文件夹中的所有gt和gen音频文件，并计算每一组的 KL 散度和皮尔逊相关系数
    """
    # 获取文件夹中的所有gt和gen文件，并按文件名中的数字排序
    gt_files = sorted(
        [f for f in os.listdir(folder_path) if f.endswith("_gt.wav")], key=lambda x: int(x.split("_")[0])
    )
    gen_files = sorted(
        [f for f in os.listdir(folder_path) if f.endswith("_gen.wav")], key=lambda x: int(x.split("_")[0])
    )

    # 如果没有文件，提前退出
    if not gt_files or not gen_files:
        logging.warning("No GT or Gen files found in the folder.")
        return

    all_kl_divergence = []
    all_pearson_corr = []

    # 分组文件，按文件名中的序号区分
    for gt_file in gt_files:
        file_id = gt_file.split("_")[0]  # 获取文件序号
        gen_file = f"{file_id}_gen.wav"  # 构造gen文件名
        if gen_file in gen_files:  # 确保gen文件存在
            gt_file_path = os.path.join(folder_path, gt_file)
            gen_file_path = os.path.join(folder_path, gen_file)

            # 加载并处理音频
            gt_mfcc = load_and_process_audio(gt_file_path, target_sample_rate, n_fft, hop_length, n_mfcc)
            gen_mfcc = load_and_process_audio(gen_file_path, target_sample_rate, n_fft, hop_length, n_mfcc)

            # 计算 KL 散度
            kl_divergence = calculate_kl_divergence(gt_mfcc, gen_mfcc)
            logging.info(f"Group {file_id}: KL Divergence = {kl_divergence:.4f}")
            print(f"Group {file_id}: KL Divergence = {kl_divergence:.4f}")
            all_kl_divergence.append(kl_divergence)

            # 计算皮尔逊相关系数
            pearson_corr = calculate_pearson_correlation(gt_mfcc, gen_mfcc)
            logging.info(f"Group {file_id}: Pearson Correlation = {pearson_corr:.4f}")
            print(f"Group {file_id}: Pearson Correlation = {pearson_corr:.4f}")
            all_pearson_corr.append(pearson_corr)
        else:
            logging.warning(f"Gen file {gen_file} not found for GT file {gt_file}")

    # 计算所有文件的平均 KL 散度和皮尔逊相关系数
    if all_kl_divergence:
        average_kl_divergence = np.mean(all_kl_divergence)
        print(f"Average KL Divergence for all groups: {average_kl_divergence:.4f}")
        logging.info(f"Average KL Divergence for all groups: {average_kl_divergence:.4f}")

    if all_pearson_corr:
        average_pearson_corr = np.mean(all_pearson_corr)
        print(f"Average Pearson Correlation for all groups: {average_pearson_corr:.4f}")
        logging.info(f"Average Pearson Correlation for all groups: {average_pearson_corr:.4f}")


n_fft = 1024

hop_length = 256

n_mfcc = 13

target_sample_rate = 24000
