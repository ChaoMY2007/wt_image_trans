#!/usr/bin/env python
# _*_coding:utf-8 _*_
# @Time: 2026/7/25
# @Theme: Preprocess Paderborn Dataset → WT Images for NIFD-Net

import os
import numpy as np
import scipy.io as sio
import pywt
import cv2
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import shutil

# ==================== 配置参数 ====================
CONFIG = {
    'data_root': './Paderborn_Dataset',  # Paderborn 原始数据根目录
    'output_root': './Paderborn_WT_Images',  # 输出图像根目录
    'modality': 'NCS',  # 'NCS' 使用电流信号, 'SVS' 使用振动信号
    'signal_length': 1024,  # 每个样本长度（论文使用 1024）
    'img_size': 32,  # 输出图像尺寸
    'test_size': 0.33,  # 测试集比例
    'random_state': 42,  # 随机种子
    'wavelet': 'morl',  # 小波类型
    'scales': 32,  # 尺度数（输出图像高度）
}


# ==================== 1. 读取 Paderborn .mat 文件 ====================
def load_paderborn_mat(file_path):
    """
    读取 Paderborn 数据集 .mat 文件
    返回: (振动信号, 电流信号, 转速, 扭矩, 力)
    """
    data = sio.loadmat(file_path)

    # Paderborn 数据集的典型字段名
    vibration = data.get('vibration', None)
    current = data.get('current', None)
    speed = data.get('speed', None)
    torque = data.get('torque', None)
    force = data.get('force', None)

    # 如果字段名不同，尝试常见变体
    if vibration is None:
        vibration = data.get('Y', None)
    if current is None:
        current = data.get('X', None)

    return vibration, current, speed, torque, force


def sliding_window_segment(signal, window_length=1024, overlap=0):
    """
    滑窗分段
    signal: 1D 数组
    window_length: 窗口长度
    overlap: 重叠点数
    """
    step = window_length - overlap
    segments = []
    for i in range(0, len(signal) - window_length + 1, step):
        segments.append(signal[i:i + window_length])
    return np.array(segments)


# ==================== 2. WT 转换为图像 ====================
def signal_to_wt_image(signal, img_size=(32, 32), wavelet='morl', scales=32):
    """
    将 1D 信号转换为 WT 时频图
    返回: RGB 图像 (H, W, 3) 或灰度图 (H, W)
    """
    # 小波变换
    coeffs, freqs = pywt.cwt(signal, scales=range(1, scales + 1), wavelet=wavelet)

    # 取幅值
    wt_img = np.abs(coeffs)

    # 归一化到 0-255
    wt_img = (wt_img - wt_img.min()) / (wt_img.max() - wt_img.min() + 1e-8) * 255
    wt_img = wt_img.astype(np.uint8)

    # 缩放到指定尺寸
    wt_img_resized = cv2.resize(wt_img, img_size, interpolation=cv2.INTER_AREA)

    # 转为 RGB（伪彩色），符合论文描述 "saved as RGB images"
    wt_img_rgb = cv2.applyColorMap(wt_img_resized, cv2.COLORMAP_JET)

    return wt_img_rgb


# ==================== 3. 主处理流程 ====================
def main():
    # 创建输出目录
    output_root = CONFIG['output_root']
    train_dir = os.path.join(output_root, 'train')
    test_dir = os.path.join(output_root, 'test')

    for d in [train_dir, test_dir]:
        os.makedirs(d, exist_ok=True)

    # 获取所有 .mat 文件
    data_root = CONFIG['data_root']
    mat_files = [f for f in os.listdir(data_root) if f.endswith('.mat')]

    # 读取故障标签映射（Paderborn 官方命名规则）
    # 例如: K001 是正常, K002 是内圈故障等
    # 你需要根据实际数据集的命名建立映射表
    label_map = get_label_map()  # 见下方函数

    all_segments = []
    all_labels = []
    all_file_names = []

    print(f"正在处理 {len(mat_files)} 个 .mat 文件...")

    for mat_file in tqdm(mat_files):
        file_path = os.path.join(data_root, mat_file)

        try:
            vibration, current, speed, torque, force = load_paderborn_mat(file_path)
        except Exception as e:
            print(f"读取失败: {mat_file}, 错误: {e}")
            continue

        # 选择模态
        if CONFIG['modality'] == 'NCS':
            signal = current
        else:  # SVS
            signal = vibration

        if signal is None or len(signal) == 0:
            print(f"信号为空: {mat_file}")
            continue

        # 获取标签
        label = get_label_from_filename(mat_file, label_map)
        if label is None:
            print(f"无法识别标签: {mat_file}")
            continue

        # 滑窗分段
        segments = sliding_window_segment(signal, CONFIG['signal_length'])

        for seg in segments:
            all_segments.append(seg)
            all_labels.append(label)
            all_file_names.append(mat_file.replace('.mat', ''))

    print(f"共生成 {len(all_segments)} 个样本")

    # ==================== 4. Train/Test 划分 ====================
    X_train, X_test, y_train, y_test, names_train, names_test = train_test_split(
        all_segments, all_labels, all_file_names,
        test_size=CONFIG['test_size'],
        random_state=CONFIG['random_state'],
        stratify=all_labels
    )

    print(f"训练集: {len(X_train)}, 测试集: {len(X_test)}")

    # ==================== 5. 转换为图像并保存 ====================
    save_images(X_train, y_train, train_dir, 'train')
    save_images(X_test, y_test, test_dir, 'test')

    print("预处理完成！")


def save_images(segments, labels, save_dir, mode):
    """
    将 segments 转换为 WT 图像并保存
    """
    for idx, (seg, label) in enumerate(tqdm(zip(segments, labels), desc=f'保存 {mode} 集')):
        # 生成 WT 图像
        wt_img = signal_to_wt_image(
            seg,
            img_size=(CONFIG['img_size'], CONFIG['img_size']),
            wavelet=CONFIG['wavelet'],
            scales=CONFIG['scales']
        )

        # 文件名: 类别_索引.png
        filename = f'class_{label}_{mode}_{idx:06d}.png'
        filepath = os.path.join(save_dir, filename)
        cv2.imwrite(filepath, wt_img)


# ==================== 6. 标签映射（根据 Paderborn 官方命名） ====================
def get_label_map():
    """
    根据 Paderborn 数据集命名规则建立标签映射
    需要根据实际数据调整！

    Paderborn 命名规则示例:
    - K001: 正常 (Healthy)
    - K002: 内圈故障 (Inner Race Fault)
    - K003: 外圈故障 (Outer Race Fault)
    - K004: 滚动体故障 (Ball Fault)
    """
    # 这是一个示例映射，你需要根据实际数据集调整
    label_map = {
        'K001': 0,  # Normal
        'K002': 1,  # Inner Race Fault
        'K003': 2,  # Outer Race Fault
        # ... 添加更多映射
    }
    return label_map


def get_label_from_filename(filename, label_map):
    """
    从文件名中提取标签
    """
    # Paderborn 文件名通常包含 "K00X" 或类似编码
    # 例如: "K001_1_1.mat" → "K001"
    for key in label_map.keys():
        if key in filename:
            return label_map[key]
    return None


# ==================== 7. 可选：检查生成图像 ====================
def visualize_sample(image_path):
    """
    可视化生成的 WT 图像（用于调试）
    """
    import matplotlib.pyplot as plt
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(img_rgb)
    plt.axis('off')
    plt.show()


if __name__ == '__main__':
    main()