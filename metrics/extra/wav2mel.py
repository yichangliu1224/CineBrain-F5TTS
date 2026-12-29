import os

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


def plot_training_samples(input_folder, output_folder):
    """Render paired update_<step>_{ref,gen}.wav previews from a trainer."""
    # 创建输出文件夹（如果不存在）
    os.makedirs(output_folder, exist_ok=True)

    # 计算Mel频谱图的参数
    n_fft = 1024
    hop_length = 256
    win_length = 1024
    n_mel_channels = 100
    target_sample_rate = 24000

    # 获取文件夹中的所有.wav文件
    wav_files = [f for f in os.listdir(input_folder) if f.endswith(".wav")]

    # 按序号分组
    file_groups = {}
    for file in wav_files:
        file_id = file.split("_")[1]  # 提取序号部分
        if file_id not in file_groups:
            file_groups[file_id] = {"ref": None, "gen": None}
        if "ref" in file:
            file_groups[file_id]["ref"] = file
        elif "gen" in file:
            file_groups[file_id]["gen"] = file

    # 遍历每一组文件
    for file_id, files in file_groups.items():
        ref_file = files["ref"]
        gen_file = files["gen"]

        if ref_file is None or gen_file is None:
            print(f"Warning: Missing ref or gen file for ID {file_id}. Skipping...")
            continue

        # 加载参考音频文件
        y1, sr1 = librosa.load(os.path.join(input_folder, ref_file), sr=target_sample_rate)

        # 加载生成音频文件
        y2, sr2 = librosa.load(os.path.join(input_folder, gen_file), sr=target_sample_rate)

        # 计算参考音频的Mel频谱图
        mel_spectrogram_ref = librosa.feature.melspectrogram(
            y=y1, sr=sr1, n_fft=n_fft, hop_length=hop_length, win_length=win_length, n_mels=n_mel_channels
        )
        mel_spectrogram_db_ref = librosa.power_to_db(mel_spectrogram_ref, ref=np.max)

        # 计算生成音频的Mel频谱图
        mel_spectrogram_gen = librosa.feature.melspectrogram(
            y=y2, sr=sr2, n_fft=n_fft, hop_length=hop_length, win_length=win_length, n_mels=n_mel_channels
        )
        mel_spectrogram_db_gen = librosa.power_to_db(mel_spectrogram_gen, ref=np.max)

        # 创建子图，上下排列
        plt.figure(figsize=(10, 8))  # 调整画布大小以适应上下排列

        # 第一个子图：参考音频的Mel频谱图
        plt.subplot(2, 1, 1)  # 2行1列，第1个子图
        librosa.display.specshow(
            mel_spectrogram_db_ref, sr=sr1, hop_length=hop_length, x_axis="time", y_axis="mel"
        )
        plt.colorbar(format="%+2.0f dB")
        plt.title("Mel Spectrogram - ref Audio")

        # 第二个子图：生成音频的Mel频谱图
        plt.subplot(2, 1, 2)  # 2行1列，第2个子图
        librosa.display.specshow(
            mel_spectrogram_db_gen, sr=sr2, hop_length=hop_length, x_axis="time", y_axis="mel"
        )
        plt.colorbar(format="%+2.0f dB")
        plt.title("Mel Spectrogram - gen Audio")

        # 调整布局
        plt.tight_layout()

        # 保存图像
        output_filename = f"update_{file_id}_mel.png"  # 名称修改
        output_path = os.path.join(output_folder, output_filename)
        plt.savefig(output_path)
        plt.close()

        print(f"Saved Mel spectrogram for ID {file_id} to {output_path}")
