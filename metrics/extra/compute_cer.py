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


def process_files(folder_path):
    """
    处理文件夹中的所有ref和gen文件，并计算每一组的CER
    """
    # 获取文件夹中的所有ref和gen文件
    ref_files = [f for f in os.listdir(folder_path) if f.endswith("_ref.txt")]
    gen_files = [f for f in os.listdir(folder_path) if f.endswith("_gen.txt")]

    all_cer = []
    all_texts = []

    # 分组文件，按文件名中的序号区分
    for ref_file in ref_files:
        file_id = ref_file.split("_")[1]  # 获取文件序号
        gen_file = f"update_{file_id}_gen.txt"  # 构造gen文件名
        if gen_file in gen_files:  # 确保gen文件存在
            ref_file_path = os.path.join(folder_path, ref_file)
            gen_file_path = os.path.join(folder_path, gen_file)

            # 加载文本并合并
            ref_text, gen_text = load_text_files(ref_file_path, gen_file_path)

            # 计算每一组CER并打印、记录日志
            cer = compute_cer(ref_text, gen_text)
            logging.info(f"Group {file_id}: CER = {cer}")
            print(f"Group {file_id}: CER = {cer}")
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
