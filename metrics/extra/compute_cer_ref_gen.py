"""Historical only. This file called wer() despite its CER name. Use metrics.get_metrics for CER."""

import logging
import os

from jiwer import wer


def compute_cer(ref_text, gen_text):
    """
    计算单一文本对的CER
    """
    return wer(ref_text, gen_text)


def compute_average_cer(dataset):
    total_cer = 0
    num_samples = len(dataset)

    for ref_text, gen_text in dataset:
        cer = compute_cer(ref_text, gen_text)
        total_cer += cer

    # 计算平均CER
    average_cer = total_cer / num_samples
    return average_cer


def load_text_files(ref_file_path, gen_file_path):
    """
    从文件中加载参考文本和生成文本，合并换行符为一个空格
    """
    with open(ref_file_path, "r") as f:
        ref_text = " ".join(f.read().splitlines())
    with open(gen_file_path, "r") as f:
        gen_text = " ".join(f.read().splitlines())
    return ref_text, gen_text


def extract_number_from_filename(filename):
    """
    从文件名中提取数字部分
    """
    # 去掉文件扩展名，提取纯数字部分
    return int("".join(filter(str.isdigit, filename)))


def process_files(ref_folder_path, gen_folder_path):
    """
    处理两个文件夹中的ref和gen文件，并计算每一组的CER
    """
    # 获取文件夹中的所有ref和gen文件
    ref_files = [f for f in os.listdir(ref_folder_path) if f.endswith(".txt")]
    gen_files = [f for f in os.listdir(gen_folder_path) if f.endswith(".txt")]

    # 按文件名中的数字部分排序
    ref_files.sort(key=extract_number_from_filename)
    gen_files.sort(key=extract_number_from_filename)

    all_cer = []
    all_texts = []

    # 确保ref和gen文件数量一致
    if len(ref_files) != len(gen_files):
        logging.error("The number of ref files and gen files do not match!")
        print("The number of ref files and gen files do not match!")
        return

    # 按顺序一一对应处理文件
    for ref_file, gen_file in zip(ref_files, gen_files):
        ref_file_path = os.path.join(ref_folder_path, ref_file)
        gen_file_path = os.path.join(gen_folder_path, gen_file)

        # 加载文本并合并
        ref_text, gen_text = load_text_files(ref_file_path, gen_file_path)

        # 计算每一组CER并打印、记录日志
        cer = compute_cer(ref_text, gen_text)
        ref_file_id = extract_number_from_filename(ref_file)  # 获取ref文件的数字部分
        gen_file_id = extract_number_from_filename(gen_file)  # 获取gen文件的数字部分
        logging.info(f"Ref {ref_file_id} vs Gen {gen_file_id}: CER = {cer}")
        print(f"Ref {ref_file_id} vs Gen {gen_file_id}: CER = {cer}")
        all_cer.append(cer)

        # 将每组文本添加到all_texts用于计算整体平均CER
        all_texts.append((ref_text, gen_text))

    # 计算每一组的平均CER
    if all_cer:
        average_cer = sum(all_cer) / len(all_cer)
        print(f"Average CER for all groups: {average_cer}")
        logging.info(f"Average CER for all groups: {average_cer}")

    # 计算整个训练集的平均CER
    average_txt_cer = compute_average_cer(all_texts)
    print(f"Average CER for all texts: {average_txt_cer}")
    logging.info(f"Average CER for all texts: {average_txt_cer}")
