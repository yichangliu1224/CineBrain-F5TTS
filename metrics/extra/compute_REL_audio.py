"""Legacy experimental helpers. Call explicitly with your own paths."""

import logging
import os

import librosa
import numpy as np
from scipy.stats import pearsonr


def load_audio_files(gt_file_path, gen_file_path):
    """
    加载gt和gen音频文件
    """
    gt_audio, _ = librosa.load(gt_file_path, sr=None)
    gen_audio, _ = librosa.load(gen_file_path, sr=None)
    return gt_audio, gen_audio


def normalize_min_max(audio):
    """
    归一化音频信号到 [0, 1] 范围
    """
    return (audio - np.min(audio)) / (np.max(audio) - np.min(audio))


def calculate_pearson_correlation(y1, y2):
    """
    计算两个音频信号之间的皮尔逊相关系数
    """
    # 确保两个信号长度一致
    min_len = min(len(y1), len(y2))
    y1 = y1[:min_len]
    y2 = y2[:min_len]
    # 计算皮尔逊相关系数
    return pearsonr(y1, y2)[0]


def process_audio_files(folder_path):
    """
    处理文件夹中的所有gt和gen音频文件，并计算每一组的皮尔逊相关系数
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

    all_pearson = []

    # 分组文件，按文件名中的序号区分
    for gt_file in gt_files:
        file_id = gt_file.split("_")[0]  # 获取文件序号
        gen_file = f"{file_id}_gen.wav"  # 构造gen文件名
        if gen_file in gen_files:  # 确保gen文件存在
            gt_file_path = os.path.join(folder_path, gt_file)
            gen_file_path = os.path.join(folder_path, gen_file)

            # 加载音频
            gt_audio, gen_audio = load_audio_files(gt_file_path, gen_file_path)
            gt_audio = normalize_min_max(gt_audio)
            gen_audio = normalize_min_max(gen_audio)

            # 计算每一组皮尔逊相关系数
            pearson_corr = calculate_pearson_correlation(gt_audio, gen_audio)
            logging.info(f"Group {file_id}: Pearson Correlation = {pearson_corr:.4f}")
            print(f"Group {file_id}: Pearson Correlation = {pearson_corr:.4f}")
            all_pearson.append(pearson_corr)
        else:
            logging.warning(f"Gen file {gen_file} not found for GT file {gt_file}")

    # 计算所有文件的平均皮尔逊相关系数
    if all_pearson:
        average_pearson = np.mean(all_pearson)
        print(f"Average Pearson Correlation for all groups: {average_pearson:.4f}")
        logging.info(f"Average Pearson Correlation for all groups: {average_pearson:.4f}")
