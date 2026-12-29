"""Legacy experimental helpers. Call explicitly with your own paths."""

import logging
import os

import librosa
import numpy as np


def compute_psnr(gt_audio, gen_audio):
    """
    计算单一音频对的PSNR
    """
    # 确保信号是同样的长度
    min_len = min(len(gt_audio), len(gen_audio))
    gt_audio = gt_audio[:min_len]
    gen_audio = gen_audio[:min_len]

    # 计算均方误差（MSE）
    mse = np.mean((gt_audio - gen_audio) ** 2)

    # 计算最大值（信号已经标准化到 [-1, 1]）
    max_val = 1.0  # 标准化信号的最大值

    # 计算PSNR
    if mse == 0:
        return float("inf")  # 没有误差，PSNR趋向无穷大
    psnr = 10 * np.log10((max_val**2) / mse)

    return psnr


def load_audio_files(gt_file_path, gen_file_path):
    """
    加载gt和gen音频文件
    """
    gt_audio, _ = librosa.load(gt_file_path, sr=None)
    gen_audio, _ = librosa.load(gen_file_path, sr=None)

    return gt_audio, gen_audio


def process_audio_files(folder_path):
    """
    处理文件夹中的所有gt和gen音频文件，并计算每一组的PSNR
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

    all_psnr = []

    # 分组文件，按文件名中的序号区分
    for gt_file in gt_files:
        file_id = gt_file.split("_")[0]  # 获取文件序号
        gen_file = f"{file_id}_gen.wav"  # 构造gen文件名
        if gen_file in gen_files:  # 确保gen文件存在
            gt_file_path = os.path.join(folder_path, gt_file)
            gen_file_path = os.path.join(folder_path, gen_file)

            # 加载音频
            gt_audio, gen_audio = load_audio_files(gt_file_path, gen_file_path)
            # gt_audio = gt_audio / np.max(np.abs(gt_audio))
            # gen_audio = gen_audio / np.max(np.abs(gen_audio))
            gt_audio = normalize_min_max(gt_audio)
            gen_audio = normalize_min_max(gen_audio)

            # 计算每一组PSNR并打印、记录日志
            psnr_value = compute_psnr(gt_audio, gen_audio)
            logging.info(f"Group {file_id}: PSNR = {psnr_value:.2f} dB")
            print(f"Group {file_id}: PSNR = {psnr_value:.2f} dB")
            all_psnr.append(psnr_value)
        else:
            logging.warning(f"Gen file {gen_file} not found for GT file {gt_file}")

    # 计算所有文件的平均PSNR
    if all_psnr:
        average_psnr = np.mean(all_psnr)
        print(f"Average PSNR for all groups: {average_psnr:.2f} dB")
        logging.info(f"Average PSNR for all groups: {average_psnr:.2f} dB")


def normalize_neg_pos(data):
    data_min = np.min(data)
    data_max = np.max(data)
    return 2 * ((data - data_min) / (data_max - data_min)) - 1


def normalize_min_max(data):
    data_min = np.min(data)
    data_max = np.max(data)
    return (data - data_min) / (data_max - data_min)
