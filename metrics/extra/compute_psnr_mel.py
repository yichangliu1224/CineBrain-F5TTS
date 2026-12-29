"""Legacy experimental helpers. Call explicitly with your own paths."""

import logging
import os

import librosa
import numpy as np


def compute_mel_spectrogram(y, sr, n_fft, hop_length, win_length, n_mels):
    """
    计算音频的 Mel 频谱图（线性刻度）
    """
    mel_spectrogram = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, win_length=win_length, n_mels=n_mels
    )
    return mel_spectrogram


def normalize_mel_spectrogram(mel):
    """
    将 Mel 频谱图归一化到 [0, 255] 范围，并转换为 uint8 类型（反向映射）
    """
    # Min-Max 归一化到 [0, 1]
    mel_normalized = (mel.max() - mel) / (mel.max() - mel.min())
    # 缩放到 [0, 255] 并转换为 uint8
    mel_normalized = (mel_normalized * 255).astype(np.uint8)
    return mel_normalized


def compute_psnr(mel_gt, mel_gen):
    """
    计算两个 Mel 频谱图之间的 PSNR
    """
    # 确保两个 Mel 频谱图的形状一致
    min_len = min(mel_gt.shape[1], mel_gen.shape[1])
    mel_gt = mel_gt[:, :min_len]
    mel_gen = mel_gen[:, :min_len]

    # 计算均方误差 (MSE)
    mse = np.mean((mel_gt - mel_gen) ** 2)

    # 计算 PSNR
    max_val = np.max(mel_gt)  # 使用参考信号的最大值
    # max_val = 255  # 最大值映射为 255
    if mse == 0:
        return float("inf")  # 没有误差，PSNR 趋向无穷大
    psnr = 10 * np.log10((max_val**2) / mse)

    return psnr


def load_audio_files(gt_file_path, gen_file_path, target_sample_rate):
    """
    加载gt和gen音频文件
    """
    gt_audio, _ = librosa.load(gt_file_path, sr=target_sample_rate)
    gen_audio, _ = librosa.load(gen_file_path, sr=target_sample_rate)
    return gt_audio, gen_audio


def process_audio_files(folder_path):
    """
    处理文件夹中的所有gt和gen音频文件，并计算每一组的Mel PSNR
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

    # 参数设置
    n_fft = 1024
    hop_length = 256
    win_length = 1024
    n_mel_channels = 100
    target_sample_rate = 24000

    all_psnr = []

    # 分组文件，按文件名中的序号区分
    for gt_file in gt_files:
        file_id = gt_file.split("_")[0]  # 获取文件序号
        gen_file = f"{file_id}_gen.wav"  # 构造gen文件名
        if gen_file in gen_files:  # 确保gen文件存在
            gt_file_path = os.path.join(folder_path, gt_file)
            gen_file_path = os.path.join(folder_path, gen_file)

            # 加载音频
            gt_audio, gen_audio = load_audio_files(gt_file_path, gen_file_path, target_sample_rate)

            # 计算 Mel 频谱图
            mel_gt = compute_mel_spectrogram(
                gt_audio, target_sample_rate, n_fft, hop_length, win_length, n_mel_channels
            )
            mel_gen = compute_mel_spectrogram(
                gen_audio, target_sample_rate, n_fft, hop_length, win_length, n_mel_channels
            )

            # # 归一化 Mel 频谱图到 [-1, 1]
            # mel_gt = normalize_mel_spectrogram(mel_gt)
            # mel_gen = normalize_mel_spectrogram(mel_gen)

            # 归一化 Mel 频谱图到 [0, 255]
            # mel_gt = normalize_mel_spectrogram(mel_gt)
            # mel_gen = normalize_mel_spectrogram(mel_gen)

            # 计算每一组PSNR并打印、记录日志
            psnr_value = compute_psnr(mel_gt, mel_gen)
            logging.info(f"Group {file_id}: Mel PSNR = {psnr_value:.2f} dB")
            print(f"Group {file_id}: Mel PSNR = {psnr_value:.2f} dB")
            all_psnr.append(psnr_value)
        else:
            logging.warning(f"Gen file {gen_file} not found for GT file {gt_file}")

    # 计算所有文件的平均PSNR
    if all_psnr:
        average_psnr = np.mean(all_psnr)
        print(f"Average Mel PSNR for all groups: {average_psnr:.2f} dB")
        logging.info(f"Average Mel PSNR for all groups: {average_psnr:.2f} dB")
