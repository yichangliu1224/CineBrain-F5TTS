"""Legacy experimental helpers. Call explicitly with your own paths."""

import os
from concurrent.futures import ProcessPoolExecutor

import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T
from sklearn.metrics import mean_squared_error

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_mel_spectrogram(y, sr, n_fft, hop_length, win_length, n_mels):
    # 使用torchaudio的MelSpectrogram，并将其迁移到正确的设备
    mel_transform = T.MelSpectrogram(
        sample_rate=sr, n_fft=n_fft, hop_length=hop_length, win_length=win_length, n_mels=n_mels
    ).to(device)  # 将MelSpectrogram迁移到设备上

    # 将音频数据转为tensor并移动到GPU
    y_tensor = torch.tensor(y).to(device)

    # 计算Mel频谱图
    mel_spectrogram = mel_transform(y_tensor)

    # 转换为对数刻度（dB）
    mel_spectrogram_db = T.AmplitudeToDB()(mel_spectrogram)

    return mel_spectrogram_db.cpu().numpy()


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


def process_single_file(
    filename, input_folder, output_folder, subfolder, n_fft, hop_length, win_length, n_mels, target_sample_rate
):
    # 获取生成音频文件的路径和参考音频文件路径
    prefix = filename.split("_gen.wav")[0]
    gen_path = os.path.join(input_folder, filename)
    gt_filename = f"{prefix}_gt.wav"
    gt_path = os.path.join(input_folder, gt_filename)

    # 检查参考文件是否存在
    if not os.path.exists(gt_path):
        print(f"警告：未找到与 {filename} 对应的参考文件 {gt_filename}，跳过该文件。")
        return None

    # 加载生成音频文件
    y_gen, sr_gen = torchaudio.load(gen_path, normalize=True)
    y_gen = y_gen.mean(dim=0).numpy()  # 只使用单声道音频

    # 加载参考音频文件
    y_gt, sr_gt = torchaudio.load(gt_path, normalize=True)
    y_gt = y_gt.mean(dim=0).numpy()

    # 计算生成音频的Mel频谱图
    mel_gen = compute_mel_spectrogram(y_gen, sr_gen, n_fft, hop_length, win_length, n_mels)
    # 计算参考音频的Mel频谱图
    mel_gt = compute_mel_spectrogram(y_gt, sr_gt, n_fft, hop_length, win_length, n_mels)

    # 计算RMSE
    rmse = calculate_rmse(mel_gt, mel_gen)

    # 保存Mel频谱图
    subfolder_path = os.path.join(output_folder, subfolder)
    os.makedirs(subfolder_path, exist_ok=True)

    save_mel_spectrogram(
        mel_gen,
        sr_gen,
        hop_length,
        os.path.join(subfolder_path, f"{prefix}_gen_mel.png"),
        title=f"Generated Mel Spectrogram ({prefix})",
    )
    save_mel_spectrogram(
        mel_gt,
        sr_gt,
        hop_length,
        os.path.join(subfolder_path, f"{prefix}_gt_mel.png"),
        title=f"Reference Mel Spectrogram ({prefix})",
    )

    print(f"处理完成：{prefix}，RMSE: {rmse:.4f}")
    return (prefix, rmse)


def batch_process(
    input_folder,
    output_folder,
    subfolder="sub0001",
    n_fft=1024,
    hop_length=256,
    win_length=1024,
    n_mels=100,
    target_sample_rate=24000,
):
    # 用于保存所有 RMSE 结果
    rmse_results = []

    # 获取所有生成音频文件
    gen_files = [f for f in os.listdir(input_folder) if f.endswith("_gen.wav")]

    # 使用多进程批量处理文件
    with ProcessPoolExecutor() as executor:
        futures = []
        for filename in gen_files:
            futures.append(
                executor.submit(
                    process_single_file,
                    filename,
                    input_folder,
                    output_folder,
                    subfolder,
                    n_fft,
                    hop_length,
                    win_length,
                    n_mels,
                    target_sample_rate,
                )
            )

        for future in futures:
            result = future.result()
            if result:
                prefix, rmse = result
                rmse_results.append((prefix, rmse))

    # 保存 RMSE 结果到文件
    result_file = os.path.join(output_folder, subfolder, "rmse_results.txt")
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

    print(f"所有文件处理完成，结果已保存到 {os.path.join(output_folder, subfolder)}。")
