"""
gaze_mapper.py - 屏幕注视点映射器

实现从眼球特征到屏幕坐标的映射：
1. GazeCalibrator - 采集标定点，拟合映射模型
2. GazeMapper - 实时将眼球特征映射为屏幕注视点

标定原理：
    用户依次注视屏幕上 N 个已知位置（默认 9 点），
    系统在每个位置采集多帧眼球特征数据（归一化瞳孔位置），
    然后用多项式回归拟合从眼球特征到屏幕坐标的映射函数。

映射公式（2阶多项式）：
    screen_x = a0 + a1*gx + a2*gy + a3*gx*gy + a4*gx^2 + a5*gy^2
    screen_y = b0 + b1*gx + b2*gy + b3*gx*gy + b4*gx^2 + b5*gy^2

使用方法：
    # 标定
    calibrator = GazeCalibrator(screen_w=1920, screen_h=1080)
    calibrator.start_point(0)           # 开始采集第 0 个标定点
    calibrator.collect(gaze_point)       # 采集一帧数据
    calibrator.end_point()              # 结束当前点
    # ... 重复所有点
    mapper = calibrator.build_mapper()   # 拟合并返回映射器

    # 实时映射
    screen_point = mapper.map(gaze_point)  # (sx, sy) 屏幕像素坐标
"""

import time
import numpy as np
from collections import deque


class GazeCalibrator:
    """
    标定器：采集标定点数据，拟合眼球特征 → 屏幕坐标映射。

    标定流程：
        1. 在屏幕上依次显示 N 个标定点
        2. 用户注视每个点，系统采集眼球特征
        3. 所有点采集完毕后，拟合映射模型
    """

    def __init__(self, screen_w=1920, screen_h=1080,
                 cal_points=None, collect_per_point=30,
                 poly_degree=2):
        """
        Args:
            screen_w: 屏幕宽度（像素）
            screen_h: 屏幕高度（像素）
            cal_points: 标定点屏幕坐标列表，默认 9 点（3x3 网格）
            collect_per_point: 每个标定点采集的帧数
            poly_degree: 多项式阶数（1=线性，2=二次）
        """
        self.screen_w = screen_w
        self.screen_h = screen_h

        # 默认 9 点标定（3x3 网格，边距 10%）
        if cal_points is None:
            margin_x = screen_w * 0.1
            margin_y = screen_h * 0.1
            inner_w = screen_w - 2 * margin_x
            inner_h = screen_h - 2 * margin_y
            self.cal_points = [
                (margin_x + inner_w * col / 2, margin_y + inner_h * row / 2)
                for row in range(3) for col in range(3)
            ]
        else:
            self.cal_points = cal_points

        self.collect_per_point = collect_per_point
        self.poly_degree = poly_degree

        # 标定数据：每个标定点对应的眼球特征列表
        self.cal_data = {i: [] for i in range(len(self.cal_points))}
        self.current_point_idx = None
        self.collecting = False
        self.collected_count = 0

        # 用于丢弃前几帧（眼睛移动到新点后需要稳定）
        self._warmup_frames = 5
        self._warmup_buffer = deque(maxlen=self._warmup_frames)

    def start_point(self, point_idx):
        """
        开始采集某个标定点。

        Args:
            point_idx: 标定点索引
        """
        self.current_point_idx = point_idx
        self.collecting = True
        self.collected_count = 0
        self._warmup_buffer.clear()
        print(f"[CAL] 注视点 {point_idx + 1}/{len(self.cal_points)}: "
              f"({self.cal_points[point_idx][0]:.0f}, "
              f"{self.cal_points[point_idx][1]:.0f})")

    def collect(self, gaze_point):
        """
        采集一帧眼球特征数据。

        前 warmup_frames 帧会被丢弃（让眼睛稳定到新位置）。

        Args:
            gaze_point: (gx, gy) 眼球特征归一化坐标

        Returns:
            int: 已采集的有效帧数（不含 warmup）
        """
        if not self.collecting or self.current_point_idx is None:
            return 0

        self._warmup_buffer.append(gaze_point)

        if len(self._warmup_buffer) < self._warmup_frames:
            return 0

        # 丢弃最旧的 warmup 帧，使用最新的
        self.cal_data[self.current_point_idx].append(gaze_point)
        self.collected_count += 1
        return self.collected_count

    def end_point(self):
        """结束当前标定点的采集"""
        n = len(self.cal_data[self.current_point_idx])
        self.collecting = False
        self.current_point_idx = None
        return n

    def build_mapper(self):
        """
        用已采集的标定数据拟合映射模型。

        Returns:
            GazeMapper: 映射器实例
        """
        # 合并所有标定数据
        features = []
        targets_x = []
        targets_y = []

        for idx, gaze_list in self.cal_data.items():
            if len(gaze_list) == 0:
                print(f"[WARN] 标定点 {idx} 无数据，跳过")
                continue
            sx, sy = self.cal_points[idx]
            for gx, gy in gaze_list:
                features.append([gx, gy])
                targets_x.append(sx)
                targets_y.append(sy)

        if len(features) < 10:
            raise ValueError(f"标定数据不足（需要至少 10 帧，实际 {len(features)} 帧）。"
                             "请确保每个点采集足够多的数据。")

        X = np.array(features)
        y_x = np.array(targets_x)
        y_y = np.array(targets_y)

        # 构造多项式特征
        X_poly = self._polynomial_features(X)

        # 最小二乘拟合
        # screen_x = X_poly @ coef_x
        coef_x, res_x, rank_x, sv_x = np.linalg.lstsq(X_poly, y_x, rcond=None)
        coef_y, res_y, rank_y, sv_y = np.linalg.lstsq(X_poly, y_y, rcond=None)

        # 计算拟合误差（RMSE，像素）
        pred_x = X_poly @ coef_x
        pred_y = X_poly @ coef_y
        rmse_x = np.sqrt(np.mean((pred_x - y_x) ** 2))
        rmse_y = np.sqrt(np.mean((pred_y - y_y) ** 2))
        rmse = np.sqrt(rmse_x ** 2 + rmse_y ** 2)

        print(f"[CAL] 标定完成: {len(features)} 帧数据")
        print(f"[CAL] 拟合 RMSE: {rmse:.1f}px (X={rmse_x:.1f}, Y={rmse_y:.1f})")

        if rmse > 150:
            print("[WARN] 拟合误差较大，建议重新标定（保持头部稳定、正视屏幕）")

        return GazeMapper(
            coef_x=coef_x, coef_y=coef_y,
            poly_degree=self.poly_degree,
            screen_w=self.screen_w, screen_h=self.screen_h,
            rmse=rmse
        )

    def _polynomial_features(self, X):
        """
        从原始特征构造多项式特征矩阵。

        2阶: [1, gx, gy, gx*gy, gx^2, gy^2]
        1阶: [1, gx, gy]
        """
        gx = X[:, 0]
        gy = X[:, 1]
        ones = np.ones(len(gx))

        if self.poly_degree >= 2:
            return np.column_stack([
                ones, gx, gy, gx * gy, gx ** 2, gy ** 2
            ])
        else:
            return np.column_stack([ones, gx, gy])


class GazeMapper:
    """
    映射器：将眼球特征归一化坐标映射为屏幕像素坐标。

    由 GazeCalibrator.build_mapper() 创建。
    """

    def __init__(self, coef_x, coef_y, poly_degree, screen_w, screen_h, rmse=0):
        self.coef_x = coef_x
        self.coef_y = coef_y
        self.poly_degree = poly_degree
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.rmse = rmse

    def map(self, gaze_point):
        """
        将眼球特征坐标映射为屏幕像素坐标。

        Args:
            gaze_point: (gx, gy) 归一化眼球特征坐标

        Returns:
            (sx, sy) 屏幕像素坐标
        """
        gx, gy = gaze_point

        if self.poly_degree >= 2:
            features = np.array([1, gx, gy, gx * gy, gx ** 2, gy ** 2])
        else:
            features = np.array([1, gx, gy])

        sx = float(features @ self.coef_x)
        sy = float(features @ self.coef_y)

        # 限制在屏幕范围内
        sx = max(0, min(self.screen_w, sx))
        sy = max(0, min(self.screen_h, sy))

        return (sx, sy)

    def map_normalized(self, gaze_point):
        """
        映射到归一化屏幕坐标 (0~1)。

        Args:
            gaze_point: (gx, gy) 归一化眼球特征坐标

        Returns:
            (nx, ny) 归一化屏幕坐标 (0~1)
        """
        sx, sy = self.map(gaze_point)
        return (sx / self.screen_w, sy / self.screen_h)
