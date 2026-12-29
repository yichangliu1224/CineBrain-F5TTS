"""Legacy experimental helpers. Call explicitly with your own paths."""

import os

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error


def compute_mel_spectrogram(y, sr, n_fft, hop_length, win_length, n_mels):
    # 计算Mel频谱图
    mel_spectrogram = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, win_length=win_length, n_mels=n_mels
    )
    # 转换为对数刻度（dB）
    mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)
    # 归一化处理
    mel_spectrogram_db = normalize_min_max(mel_spectrogram_db)  # 使用 Min-Max 归一化
    return mel_spectrogram_db


def normalize_min_max(data):
    data_min = np.min(data)
    data_max = np.max(data)
    return (data - data_min) / (data_max - data_min)


def calculate_rmse(mel1, mel2):
    # 确保两个Mel频谱图的形状相同
    if mel1.shape != mel2.shape:
        raise ValueError("两个Mel频谱图的形状不一致！")
    # 计算均方误差（MSE）
    mse = mean_squared_error(mel1.flatten(), mel2.flatten())
    # 计算均方根误差（RMSE）
    rmse = np.sqrt(mse)
    return rmse


def save_mel_spectrogram(mel, sr, hop_length, output_path, title=None):
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mel, sr=sr, hop_length=hop_length, x_axis="time", y_axis="mel")
    plt.colorbar(format="%+2.0f dB")
    plt.title(title if title else "Mel Spectrogram")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def batch_process(
    input_folder,
    output_folder,
    output_prefix="result",
    subfolder="sub0001",
    n_fft=1024,
    hop_length=256,
    win_length=1024,
    n_mels=100,
    target_sample_rate=24000,
):
    # 创建子文件夹路径
    subfolder_path = os.path.join(output_folder, subfolder)
    os.makedirs(subfolder_path, exist_ok=True)

    # 用于保存所有 RMSE 结果
    rmse_results = []

    # 遍历输入文件夹中的所有文件
    for filename in os.listdir(input_folder):
        if filename.endswith("_gen.wav"):  # 找到生成文件
            # 获取对应的参考文件
            prefix = filename.split("_gen.wav")[0]
            gt_filename = f"{prefix}_gt.wav"
            gen_path = os.path.join(input_folder, filename)
            gt_path = os.path.join(input_folder, gt_filename)

            # 检查参考文件是否存在
            if not os.path.exists(gt_path):
                print(f"警告：未找到与 {filename} 对应的参考文件 {gt_filename}，跳过该文件。")
                continue

            # 加载生成音频文件
            y_gen, sr_gen = librosa.load(gen_path, sr=target_sample_rate)
            # 加载参考音频文件
            y_gt, sr_gt = librosa.load(gt_path, sr=target_sample_rate)

            # 计算生成音频的Mel频谱图
            mel_gen = compute_mel_spectrogram(y_gen, sr_gen, n_fft, hop_length, win_length, n_mels)
            # 计算参考音频的Mel频谱图
            mel_gt = compute_mel_spectrogram(y_gt, sr_gt, n_fft, hop_length, win_length, n_mels)

            # 计算RMSE
            rmse = calculate_rmse(mel_gt, mel_gen)
            rmse_results.append((prefix, rmse))

            # 保存Mel频谱图
            save_mel_spectrogram(
                mel_gen,
                sr_gen,
                hop_length,
                os.path.join(subfolder_path, f"{prefix}_gen_mel.png"),
                title=f"Grountruth Mel Spectrogram ({prefix})",
            )
            save_mel_spectrogram(
                mel_gt,
                sr_gt,
                hop_length,
                os.path.join(subfolder_path, f"{prefix}_gt_mel.png"),
                title=f"Reference Mel Spectrogram ({prefix})",
            )

            print(f"处理完成：{prefix}，RMSE: {rmse:.4f}")

    # 保存 RMSE 结果到文件
    result_file = os.path.join(subfolder_path, f"{output_prefix}_rmse_results.txt")
    with open(result_file, "w") as f:
        for prefix, rmse in rmse_results:
            f.write(f"{prefix}: {rmse:.4f}\n")

        # 计算并保存所有 RMSE 的均值
        if rmse_results:
            mean_rmse = np.mean([rmse for _, rmse in rmse_results])
            f.write(f"Mean RMSE: {mean_rmse:.4f}\n")
            print(f"Mean RMSE: {mean_rmse:.4f}\n")
        else:
            f.write("未找到有效的文件对，无法计算平均 RMSE。\n")
            print("未找到有效的文件对，无法计算平均 RMSE。\n")

    print(f"所有文件处理完成，结果已保存到 {subfolder_path}。")
