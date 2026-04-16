"""
gaze_tracker.py - 屏幕注视点追踪（透明桌面覆盖 + 标定流程）

功能：
1. 标定模式：在屏幕上依次显示 9 个点，采集眼球特征，拟合映射模型
2. 追踪模式：透明全屏覆盖层，在正常桌面上方显示注视光标
3. 支持标定数据持久化（保存/加载）
4. 按 'c' 可随时重新标定

使用方法：
    python gaze_tracker.py                  # 默认摄像头
    python gaze_tracker.py --cam 1          # 外接 USB 摄像头

按键（追踪模式）：
    'q' / ESC    退出
    'r'          重置后处理状态
    'c'          重新标定
    's'          保存当前标定数据
    '+'/'-'      调节光标大小
"""

import argparse
import os
import sys
import time
import ctypes

import cv2
import numpy as np

from eye_detection import IrisDetector
from gaze_filter import MedianFilter, EMASmoother, IDTFixationDetector
from gaze_mapper import GazeCalibrator, GazeMapper

CAL_FILE = "gaze_calibration.npy"


# ── 工具函数 ────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="屏幕注视点追踪（透明覆盖）")
    parser.add_argument("--cam", type=int, default=0, help="摄像头设备索引")
    parser.add_argument("--alpha", type=float, default=0.15, help="EMA 平滑系数（第一层）")
    parser.add_argument("--beta", type=float, default=0.08, help="EMA 平滑系数（第二层）")
    parser.add_argument("--threshold", type=float, default=0.08, help="I-DT 离散度阈值（越大越不灵敏）")
    parser.add_argument("--window", type=float, default=0.35, help="I-DT 窗口时长/秒")
    parser.add_argument("--median", type=int, default=5, help="中值滤波窗口大小")
    parser.add_argument("--width", type=int, default=640, help="摄像头宽度")
    parser.add_argument("--height", type=int, default=480, help="摄像头高度")
    parser.add_argument("--load", type=str, default=None, help="加载标定文件路径")
    parser.add_argument("--collect", type=int, default=40, help="每个标定点采集帧数")
    parser.add_argument("--screen-w", type=int, default=None, help="手动指定屏幕宽度")
    parser.add_argument("--screen-h", type=int, default=None, help="手动指定屏幕高度")
    return parser.parse_args()


def get_screen_size():
    """获取当前主显示器分辨率"""
    try:
        user32 = ctypes.windll.user32
        return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    except Exception:
        return 1920, 1080


def save_calibration(mapper, filepath=CAL_FILE):
    """保存标定模型到文件"""
    data = {
        "coef_x": mapper.coef_x,
        "coef_y": mapper.coef_y,
        "poly_degree": mapper.poly_degree,
        "screen_w": mapper.screen_w,
        "screen_h": mapper.screen_h,
        "rmse": mapper.rmse,
    }
    np.save(filepath, data, allow_pickle=True)
    print(f"[CAL] 标定数据已保存到 {filepath}")


def load_calibration(filepath):
    """从文件加载标定模型"""
    if not os.path.exists(filepath):
        return None
    try:
        data = np.load(filepath, allow_pickle=True).item()
        mapper = GazeMapper(
            coef_x=data["coef_x"],
            coef_y=data["coef_y"],
            poly_degree=data["poly_degree"],
            screen_w=data["screen_w"],
            screen_h=data["screen_h"],
            rmse=data.get("rmse", 0),
        )
        print(f"[CAL] 已加载标定数据: {filepath} (RMSE={mapper.rmse:.1f}px)")
        return mapper
    except Exception as e:
        print(f"[WARN] 加载标定文件失败: {e}")
        return None


def run_calibration(cap, detector, screen_w, screen_h, collect_per_point,
                    alpha=0.15, beta=0.08):
    """
    运行标定流程。

    Returns:
        GazeMapper or None
    """
    calibrator = GazeCalibrator(
        screen_w=screen_w, screen_h=screen_h,
        collect_per_point=collect_per_point,
        poly_degree=2,
    )

    smoother = EMASmoother(alpha=alpha, beta=beta)
    n_points = len(calibrator.cal_points)
    point_display_time = 2.5
    transition_time = 0.5

    # 先销毁所有 OpenCV 窗口，避免冲突
    cv2.destroyAllWindows()

    try:
        for p_idx in range(n_points):
            sx, sy = calibrator.cal_points[p_idx]

            # 每个点创建新窗口
            win_name = "Calibration"
            cv2.namedWindow(win_name, cv2.WND_PROP_FULLSCREEN)
            cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN)

            start_time = time.time()
            calibrator.start_point(p_idx)

            while True:
                elapsed = time.time() - start_time

                cal_frame = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)

                # 网格
                for gx in range(0, screen_w, 100):
                    cv2.line(cal_frame, (gx, 0), (gx, screen_h), (40, 40, 40), 1)
                for gy in range(0, screen_h, 100):
                    cv2.line(cal_frame, (0, gy), (screen_w, gy), (40, 40, 40), 1)

                # 标定点
                for i in range(n_points):
                    px, py = calibrator.cal_points[i]
                    if i < p_idx:
                        cv2.circle(cal_frame, (int(px), int(py)), 20,
                                   (0, 200, 0), -1)
                        cv2.circle(cal_frame, (int(px), int(py)), 20,
                                   (0, 255, 0), 2)
                    elif i == p_idx:
                        pulse = 15 + 10 * np.sin(elapsed * 4)
                        cv2.circle(cal_frame, (int(px), int(py)), 25,
                                   (0, 0, 100), -1)
                        cv2.circle(cal_frame, (int(px), int(py)),
                                   int(pulse), (0, 0, 255), -1)
                        cv2.circle(cal_frame, (int(px), int(py)), 8,
                                   (255, 255, 255), -1)
                    else:
                        cv2.circle(cal_frame, (int(px), int(py)), 15,
                                   (80, 80, 80), -1)

                cv2.putText(cal_frame, f"Point {p_idx + 1}/{n_points}",
                            (int(sx) - 60, int(sy) - 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (200, 200, 200), 2, cv2.LINE_AA)

                bar_w, bar_h = 100, 8
                bar_x, bar_y = int(sx) - bar_w // 2, int(sy) + 45
                progress = min(1.0, elapsed / point_display_time)
                cv2.rectangle(cal_frame, (bar_x, bar_y),
                              (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
                cv2.rectangle(cal_frame, (bar_x, bar_y),
                              (bar_x + int(bar_w * progress), bar_y + bar_h),
                              (0, 200, 0), -1)
                cv2.putText(cal_frame,
                            f"Samples: {calibrator.collected_count}/{collect_per_point}",
                            (bar_x, bar_y + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (180, 180, 180), 1, cv2.LINE_AA)

                cv2.imshow(win_name, cal_frame)

                ret, frame = cap.read()
                if ret:
                    frame = cv2.flip(frame, 1)
                    result = detector.detect(frame)
                    if result:
                        smoothed = smoother.update(result["avg_gaze"])
                        calibrator.collect(smoothed)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    cv2.destroyAllWindows()
                    return None
                if key == ord(' '):
                    break
                if elapsed >= point_display_time and \
                        calibrator.collected_count >= collect_per_point * 0.6:
                    break

            n_collected = calibrator.end_point()
            print(f"[CAL] 点 {p_idx + 1}: 采集 {n_collected} 帧")

            cv2.destroyAllWindows()

            # 过渡
            if p_idx < n_points - 1:
                trans_name = "Cal_Trans"
                cv2.namedWindow(trans_name, cv2.WND_PROP_FULLSCREEN)
                cv2.setWindowProperty(trans_name, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN)
                trans_start = time.time()
                while time.time() - trans_start < transition_time:
                    trans_frame = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
                    cv2.putText(trans_frame, "Get ready for next point...",
                                (screen_w // 2 - 250, screen_h // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                                (150, 150, 150), 2, cv2.LINE_AA)
                    cv2.imshow(trans_name, trans_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q') or key == 27:
                        cv2.destroyAllWindows()
                        return None
                cv2.destroyAllWindows()

    except KeyboardInterrupt:
        cv2.destroyAllWindows()
        return None

    cv2.destroyAllWindows()
    print("[CAL] 正在拟合映射模型...")
    mapper = calibrator.build_mapper()
    return mapper


# ── 追踪界面（OpenCV 全屏窗口）──────────────────────────────────

def run_tracking(cap, detector, mapper, args):
    """
    运行实时注视点追踪。

    使用 OpenCV 全屏窗口显示注视光标和桌面背景画面，
    同时用小窗口显示摄像头预览。

    Returns:
        str: "quit" 或 "recalibrate"
    """
    screen_w = mapper.screen_w
    screen_h = mapper.screen_h

    # 注视窗口（大窗口覆盖屏幕，非 FULLSCREEN 以保证按键可用）
    gaze_window = "Gaze Tracker"
    cv2.namedWindow(gaze_window, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(gaze_window, cv2.WND_PROP_TOPMOST, 1)
    cv2.resizeWindow(gaze_window, screen_w, screen_h - 60)
    # 移到左上角（留出标题栏空间）
    cv2.moveWindow(gaze_window, 0, 0)
    print(f"[DEBUG] 注视窗口已创建 ({screen_w}x{screen_h - 60})")

    # 摄像头预览（小窗口）
    cam_window = "Gaze Tracker - Camera"
    cv2.namedWindow(cam_window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(cam_window, 320, 240)
    # 移动小窗口到角落
    cv2.moveWindow(cam_window, screen_w - 340, 20)
    print(f"[DEBUG] 摄像头窗口已创建")

    median_filter = MedianFilter(window_size=args.median)
    smoother = EMASmoother(alpha=args.alpha, beta=args.beta)
    fixation_detector = IDTFixationDetector(
        window_duration=args.window,
        dispersion_threshold=args.threshold,
    )

    smoothed_gaze = None
    screen_point = None
    trail = []
    max_trail = 40
    cursor_radius = 15
    fps = 0
    frame_count = 0
    fps_timer = time.time()

    print("[INFO] 追踪模式已启动")
    print("[INFO] 'q' 退出 | 'c' 重新标定 | 's' 保存标定 | "
          "'+'/'-' 调节光标 | 'r' 重置")

    while True:
        # ── 采集 & 检测 ──
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        result = detector.detect(frame)
        event_info = None

        if result is not None:
            # 绘制瞳孔标记
            for key in ("left_pupil", "right_pupil"):
                px, py = result[key]
                cv2.circle(frame, (int(px), int(py)), 5, (0, 255, 255), -1)

            smoothed_gaze = median_filter.update(result["avg_gaze"])
            smoothed_gaze = smoother.update(smoothed_gaze)
            screen_point = mapper.map(smoothed_gaze)
            event_info = fixation_detector.update(smoothed_gaze)

            trail.append((int(screen_point[0]), int(screen_point[1])))
            if len(trail) > max_trail:
                trail.pop(0)
        else:
            smoothed_gaze = None
            screen_point = None

        # FPS
        frame_count += 1
        now = time.time()
        if now - fps_timer >= 1.0:
            fps = frame_count / (now - fps_timer)
            frame_count = 0
            fps_timer = now

        # ── 绘制全屏注视画面 ──
        gaze_frame = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)

        if screen_point is not None:
            spx, spy = int(screen_point[0]), int(screen_point[1])

            # 绘制轨迹
            if len(trail) > 1:
                for i in range(1, len(trail)):
                    x0, y0 = trail[i - 1]
                    x1, y1 = trail[i]
                    cv2.line(gaze_frame, (x0, y0), (x1, y1),
                             (255, 150, 50), 2)

            # 绘制光标
            r = cursor_radius
            if event_info and event_info["event"] == "fixation":
                # 注视：大圆 + 十字线
                cv2.circle(gaze_frame, (spx, spy), r + 5, (0, 200, 0), -1)
                cv2.circle(gaze_frame, (spx, spy), r, (0, 220, 0), -1)
                cv2.circle(gaze_frame, (spx, spy), r, (0, 255, 0), 2)
                cv2.circle(gaze_frame, (spx, spy), 3, (255, 255, 255), -1)
                # 十字线
                ll = 40
                cv2.line(gaze_frame, (spx - ll, spy), (spx - r - 3, spy),
                         (0, 200, 0), 1)
                cv2.line(gaze_frame, (spx + r + 3, spy), (spx + ll, spy),
                         (0, 200, 0), 1)
                cv2.line(gaze_frame, (spx, spy - ll), (spx, spy - r - 3),
                         (0, 200, 0), 1)
                cv2.line(gaze_frame, (spx, spy + r + 3), (spx, spy + ll),
                         (0, 200, 0), 1)
            else:
                # 扫视：小点
                cv2.circle(gaze_frame, (spx, spy), 8, (255, 150, 50), -1)
                cv2.circle(gaze_frame, (spx, spy), 8, (255, 255, 255), 1)
                cv2.circle(gaze_frame, (spx, spy), 2, (255, 255, 255), -1)

            # 坐标文字
            coord_text = f"({spx}, {spy})"
            cv2.putText(gaze_frame, coord_text, (spx + 18, spy - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (200, 200, 200), 1, cv2.LINE_AA)

        # 状态指示
        if event_info and event_info["event"] == "fixation":
            status = "FIXATION"
            scolor = (0, 220, 0)
        else:
            status = "TRACKING"
            scolor = (255, 150, 50)
        cv2.putText(gaze_frame, f"● {status}", (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, scolor, 2, cv2.LINE_AA)

        # FPS & 信息
        cv2.putText(gaze_frame, f"FPS: {fps:.1f}", (15, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1,
                    cv2.LINE_AA)
        if screen_point is not None:
            cv2.putText(gaze_frame,
                        f"Screen: ({screen_point[0]:.0f}, {screen_point[1]:.0f})",
                        (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (150, 150, 150), 1, cv2.LINE_AA)
        if event_info and event_info["event"] == "fixation":
            cv2.putText(gaze_frame,
                        f"FIXATION {event_info['duration']:.2f}s",
                        (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (0, 220, 0), 1, cv2.LINE_AA)

        # 底部按键提示
        cv2.putText(gaze_frame, "q:quit  c:recal  s:save  r:reset  +/-:size",
                    (15, screen_h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (100, 100, 100), 1, cv2.LINE_AA)

        cv2.imshow(gaze_window, gaze_frame)

        # ── 摄像头预览 ──
        if smoothed_gaze:
            gx, gy = smoothed_gaze
            cv2.putText(frame, f"FPS: {fps:.1f}", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(frame, f"Gaze: ({gx:.3f}, {gy:.3f})", (8, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (200, 200, 200), 1, cv2.LINE_AA)

        cv2.imshow(cam_window, frame)

        # ── 按键处理 ──
        # 设置较短的等待时间，但足够捕获按键
        key = cv2.waitKey(30) & 0xFF
        if key != 0 and key != 255:
            print(f"[KEY] 捕获按键: {key} ({chr(key) if 32 <= key <= 126 else 'N/A'})")
        if key == ord('q') or key == 27:
            cv2.destroyWindow(gaze_window)
            cv2.destroyWindow(cam_window)
            return "quit"
        elif key == ord('c'):
            cv2.destroyWindow(gaze_window)
            cv2.destroyWindow(cam_window)
            return "recalibrate"
        elif key == ord('r'):
            trail.clear()
        elif key == ord('s'):
            save_calibration(mapper)
        elif key in (ord('+'), ord('=')):
            cursor_radius = min(40, cursor_radius + 3)
        elif key == ord('-'):
            cursor_radius = max(5, cursor_radius - 3)


# ── 主函数 ──────────────────────────────────────────────────────

def main():
    args = parse_args()

    screen_w = args.screen_w or get_screen_size()[0]
    screen_h = args.screen_h or get_screen_size()[1]
    print(f"[INFO] 屏幕分辨率: {screen_w}x{screen_h}")

    # 初始化摄像头
    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print(f"[ERROR] 无法打开摄像头 (index={args.cam})")
        print("  提示：外接 USB 摄像头可能需要 index=1，试试 --cam 1")
        return

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] 摄像头已打开: {actual_w}x{actual_h}")

    # 初始化检测器
    detector = IrisDetector()
    print("[INFO] MediaPipe 模型已加载")

    # 加载标定
    cal_path = args.load if args.load else CAL_FILE
    mapper = load_calibration(cal_path)

    if mapper is None:
        print()
        print("=" * 50)
        print("  首次使用需要标定")
        print("  屏幕上将显示 9 个红色标定点")
        print("  请依次注视每个点，保持头部稳定")
        print("  按 空格 可跳过当前点")
        print("  按 ESC/q 取消")
        print("=" * 50)
        print()

        input("按 Enter 开始标定...")

        mapper = run_calibration(cap, detector, screen_w, screen_h,
                                 collect_per_point=args.collect,
                                 alpha=args.alpha, beta=args.beta)
        if mapper is None:
            print("[INFO] 标定已取消")
            cap.release()
            detector.close()
            return

        save_calibration(mapper)

    # 追踪循环（支持重新标定）
    while True:
        action = run_tracking(cap, detector, mapper, args)

        if action == "quit":
            break
        elif action == "recalibrate":
            print()
            print("[INFO] 重新标定...")

            # 删除旧标定文件
            if os.path.exists(CAL_FILE):
                os.remove(CAL_FILE)
                print(f"[INFO] 已删除旧标定文件")

            # 销毁所有 OpenCV 窗口
            cv2.destroyAllWindows()

            mapper = run_calibration(cap, detector, screen_w, screen_h,
                                     collect_per_point=args.collect,
                                     alpha=args.alpha, beta=args.beta)
            if mapper is None:
                print("[INFO] 标定已取消，退出")
                break
            save_calibration(mapper)

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("[INFO] 已退出")


if __name__ == "__main__":
    main()
