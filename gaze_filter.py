"""
gaze_filter.py - 注视坐标后处理

包含：
1. MedianFilter    - 中值滤波（去除突发跳变/噪声）
2. EMASmoother     - 双重指数加权移动平均坐标平滑
3. IDTFixationDetector - I-DT 离散度阈值注视检测器（低灵敏度）
"""

import time
import numpy as np
from collections import deque


class MedianFilter:
    """滑动窗口中值滤波器，用于去除突发跳变噪声"""

    def __init__(self, window_size=5):
        """
        Args:
            window_size: 窗口大小（奇数），推荐 3~7
        """
        self.window_size = max(5, window_size if window_size % 2 == 1 else window_size + 1)
        self.buffer_x = deque(maxlen=self.window_size)
        self.buffer_y = deque(maxlen=self.window_size)

    def update(self, point):
        """
        Args:
            point: (x, y) 原始坐标
        Returns:
            (x, y) 中值滤波后坐标
        """
        self.buffer_x.append(point[0])
        self.buffer_y.append(point[1])

        mx = float(np.median(list(self.buffer_x)))
        my = float(np.median(list(self.buffer_y)))
        return (mx, my)

    def reset(self):
        self.buffer_x.clear()
        self.buffer_y.clear()


class EMASmoother:
    """双重指数加权移动平均（EMA）坐标平滑器"""

    def __init__(self, alpha=0.1, beta=0.05):
        """
        Args:
            alpha: 第一层 EMA 平滑系数（快响应层）
                   推荐值：0.1~0.2（越低越平滑）
            beta:  第二层 EMA 平滑系数（慢趋势层）
                   推荐值：0.05~0.1（更低 = 更稳定）
        """
        self.alpha = alpha
        self.beta = beta
        self.fast = None      # 第一层（快）
        self.slow = None      # 第二层（慢）
        self.initialized = False

    def update(self, point):
        """
        输入原始坐标，返回双重平滑后坐标。

        双重 EMA：原始 → fast(alpha) → slow(beta)
        当输入突变时，fast 响应较快但 slow 不动，输出偏向 slow，抑制跳变。

        Args:
            point: (x, y) 元组

        Returns:
            (x, y) 平滑后坐标
        """
        raw = np.array(point, dtype=np.float64)

        if not self.initialized:
            self.fast = raw.copy()
            self.slow = raw.copy()
            self.initialized = True
            return tuple(self.slow)

        # 第一层 EMA（快速跟踪）
        self.fast = self.alpha * raw + (1 - self.alpha) * self.fast
        # 第二层 EMA（慢速趋势）
        self.slow = self.beta * self.fast + (1 - self.beta) * self.slow

        return tuple(self.slow)

    def reset(self):
        self.fast = None
        self.slow = None
        self.initialized = False


class IDTFixationDetector:
    """
    I-DT（I-Dispersion Threshold）注视检测器

    原理：滑动时间窗口内，所有注视坐标点的离散度
    （max(x) - min(x) + max(y) - min(y)）低于阈值
    则判定为注视（fixation），否则为扫视（saccade）。

    注意：已移除眨眼检测，仅保留注视/扫视两态。
    """

    def __init__(self, window_duration=0.35, dispersion_threshold=0.08):
        """
        Args:
            window_duration: 滑动窗口时长（秒），推荐 0.3~0.5
            dispersion_threshold: 离散度阈值（归一化坐标），推荐 0.06~0.12
                值越大 → 注视越容易被识别（灵敏度更低，抗抖动更强）
        """
        self.window_duration = window_duration
        self.dispersion_threshold = dispersion_threshold
        self.points = deque()  # 存储 (timestamp, x, y)
        self.current_event = "saccade"
        self.fixation_start_time = None
        self.last_fixation_center = None

    def update(self, point, timestamp=None):
        """
        输入一个注视坐标点，返回当前注视事件状态。

        Args:
            point: (x, y) 归一化坐标
            timestamp: 时间戳（秒），默认为当前时间

        Returns:
            dict:
                - "event": "fixation" | "saccade"
                - "dispersion": 当前窗口离散度值
                - "duration": 当前事件持续时间（秒）
                - "center": 当前注视中心点 (x, y)（仅 fixation 时有效）
        """
        if timestamp is None:
            timestamp = time.time()

        self.points.append((timestamp, point[0], point[1]))

        # 移除窗口外的旧点
        cutoff = timestamp - self.window_duration
        while self.points and self.points[0][0] < cutoff:
            self.points.popleft()

        if len(self.points) < 3:
            return self._make_result("saccade", 0.0, 0.0, None)

        # 计算离散度
        coords = np.array([(p[1], p[2]) for p in self.points])
        dispersion = float(
            (coords[:, 0].max() - coords[:, 0].min()) +
            (coords[:, 1].max() - coords[:, 1].min())
        )

        # 判定事件（阈值较大 = 注视更容易判定 = 灵敏度更低）
        if dispersion < self.dispersion_threshold:
            # 注视
            center = (
                float(coords[:, 0].mean()),
                float(coords[:, 1].mean()),
            )
            if self.current_event != "fixation":
                self.current_event = "fixation"
                self.fixation_start_time = timestamp
            duration = timestamp - self.fixation_start_time if self.fixation_start_time else 0
            self.last_fixation_center = center
            return self._make_result("fixation", dispersion, duration, center)
        else:
            # 扫视
            self.current_event = "saccade"
            self.fixation_start_time = None
            return self._make_result("saccade", dispersion, 0.0, None)

    @staticmethod
    def _make_result(event, dispersion, duration, center):
        return {
            "event": event,
            "dispersion": dispersion,
            "duration": duration,
            "center": center,
        }

    def reset(self):
        self.points.clear()
        self.current_event = "saccade"
        self.fixation_start_time = None
        self.last_fixation_center = None
