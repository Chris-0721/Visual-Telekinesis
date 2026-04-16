"""
eye_detection.py - 虹膜检测与注视坐标估算

基于 MediaPipe Tasks API（FaceLandmarker）提取虹膜关键点，
计算瞳孔相对于眼眶的归一化位置，估算注视方向坐标。

注意：MediaPipe >= 0.10.31 移除了旧版 solutions API，
改用 Tasks API，需先下载 face_landmarker.task 模型文件。
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ---- 面部关键点索引（478 点模型）----

# 左眼虹膜中心点（最后一个维度是 z 深度，取 [0] 和 [1]）
LEFT_IRIS_CENTER = 468
RIGHT_IRIS_CENTER = 473

# 左眼眼眶角点
LEFT_EYE_LEFT = 33
LEFT_EYE_RIGHT = 133
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145

# 右眼眼眶角点
RIGHT_EYE_LEFT = 362
RIGHT_EYE_RIGHT = 263
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374


class IrisDetector:
    """虹膜检测器：基于 MediaPipe Tasks API (FaceLandmarker)"""

    def __init__(self, model_path="face_landmarker.task", num_faces=1):
        """
        Args:
            model_path: face_landmarker.task 模型文件路径
            num_faces: 最大检测人脸数
        """
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=num_faces,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame, timestamp_ms=None):
        """
        检测单帧图像中的虹膜位置与注视坐标。

        Args:
            frame: BGR 图像 (numpy.ndarray)
            timestamp_ms: 帧时间戳（毫秒），用于 VIDEO 模式（需递增）

        Returns:
            dict or None:
                - "left_pupil": (x, y) 左瞳孔像素坐标
                - "right_pupil": (x, y) 右瞳孔像素坐标
                - "left_gaze": (gx, gy) 左眼注视归一化坐标 (0~1)
                - "right_gaze": (gx, gy) 右眼注视归一化坐标 (0~1)
                - "avg_gaze": (gx, gy) 双眼平均注视坐标
        """
        import time
        if timestamp_ms is None:
            timestamp_ms = int(time.time() * 1000)

        # BGR → RGB，转为 MediaPipe Image
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        results = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        if not results.face_landmarks or len(results.face_landmarks) == 0:
            return None

        landmarks = results.face_landmarks[0]
        h, w = frame.shape[:2]

        def to_px(idx):
            """landmark 索引 → 像素坐标"""
            lm = landmarks[idx]
            return (lm.x * w, lm.y * h)

        # 提取瞳孔中心像素坐标
        left_pupil = to_px(LEFT_IRIS_CENTER)
        right_pupil = to_px(RIGHT_IRIS_CENTER)

        # 计算左眼注视坐标
        left_gaze = self._calc_eye_gaze(
            landmarks, LEFT_IRIS_CENTER,
            LEFT_EYE_LEFT, LEFT_EYE_RIGHT,
            LEFT_EYE_TOP, LEFT_EYE_BOTTOM,
        )

        # 计算右眼注视坐标
        right_gaze = self._calc_eye_gaze(
            landmarks, RIGHT_IRIS_CENTER,
            RIGHT_EYE_LEFT, RIGHT_EYE_RIGHT,
            RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM,
        )

        # 双眼平均
        avg_gaze = (
            (left_gaze[0] + right_gaze[0]) / 2,
            (left_gaze[1] + right_gaze[1]) / 2,
        )

        return {
            "left_pupil": left_pupil,
            "right_pupil": right_pupil,
            "left_gaze": left_gaze,
            "right_gaze": right_gaze,
            "avg_gaze": avg_gaze,
        }

    @staticmethod
    def _calc_eye_gaze(landmarks, iris_idx, eye_l, eye_r, eye_t, eye_b):
        """
        计算单眼注视归一化坐标。

        原理：瞳孔中心在眼眶边界框中的相对位置，
        映射到 [0, 1] × [0, 1] 坐标系。
        摄像头画面镜像，x 方向翻转。
        """
        iris = landmarks[iris_idx]
        el = landmarks[eye_l]
        er = landmarks[eye_r]
        et = landmarks[eye_t]
        eb = landmarks[eye_b]

        eye_w = er.x - el.x
        eye_h = eb.y - et.y

        if abs(eye_w) < 1e-6 or abs(eye_h) < 1e-6:
            return (0.5, 0.5)

        gx = (iris.x - el.x) / eye_w
        gy = (iris.y - et.y) / eye_h

        gx = max(0.0, min(1.0, gx))
        gy = max(0.0, min(1.0, gy))

        # 镜像翻转 x
        gx = 1.0 - gx

        return (gx, gy)

    def close(self):
        self.landmarker.close()
