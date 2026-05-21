import sys
import cv2
import time
import argparse
import os
import numpy as np
import threading
from queue import Queue, Empty, Full
from datetime import datetime

try:
    import websocket
except ImportError:
    print("❌ 缺少 websocket-client 库")
    print("请运行: pip install websocket-client")
    sys.exit(1)

try:
    import torch
    from ultralytics import YOLO
    from PIL import Image as PILImage
    from PIL import ImageDraw, ImageFont
    print("✅ 检测模型库加载成功")
except ImportError as e:
    print(f"⚠️  检测模型库导入失败: {e}")
    print("请先运行: pip install ultralytics pillow")
    sys.exit(1)


class NightPatrolSystem:
    def __init__(self, args):
        self.args = args
        self.running = True

        self.person_conf = args.person_conf
        self.thermal_enabled = args.enable_thermal
        self.simulate_thermal = args.simulate_thermal

        self.cap = None

        self.image_data_folder = "night_patrol_data"
        os.makedirs(self.image_data_folder, exist_ok=True)

        self.alert_cooldown = 3.0
        self.last_person_alert_time = 0
        self.last_thermal_alert_time = 0
        self.person_alert_active = False
        self.thermal_alert_active = False

        self.upload_queue = Queue()
        self.video_queue = Queue(maxsize=4)

        self.server_url = self.args.server_url
        self._upload_ws = None
        self._video_ws = None

        self.video_stream_quality = 55
        self.video_stream_width = 640
        self.upload_image_width = 800

        if self.server_url:
            print(f"🌐 WebSocket上传已启用: 目标 {self.server_url}")

        if self.thermal_enabled:
            print(f"🔥 热成像高温检测已启用")
            if self.simulate_thermal:
                print("⚠️  [模拟模式] 热成像数据将由算法模拟生成")
        else:
            print("🔥 热成像高温检测: 已关闭 (使用 --enable-thermal 开启)")

        self.init_models()
        self.setup_windows_font()
        self.start_threads()

    def init_models(self):
        has_cuda = torch.cuda.is_available()
        device = 'cuda:0' if has_cuda else 'cpu'
        print(f"🔄 正在加载人员检测模型 (目标设备: {device})...")

        if not os.path.exists(self.args.person_model):
            print(f"❌ 人员检测模型文件缺失: {self.args.person_model}")
            sys.exit(1)

        try:
            self.person_model = YOLO(self.args.person_model)
            self.person_model.to(device)
            print(f"✅ 人员检测模型加载成功: {self.args.person_model}")
        except Exception as e:
            print(f"❌ 人员检测模型加载失败: {e}")
            sys.exit(1)

    def setup_windows_font(self):
        font_paths = [
            "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/arial.ttf"
        ]
        self.font = ImageFont.load_default()
        self.font_small = ImageFont.load_default()
        for path in font_paths:
            if os.path.exists(path):
                try:
                    self.font = ImageFont.truetype(path, 24)
                    self.font_small = ImageFont.truetype(path, 16)
                    break
                except:
                    continue

    def start_threads(self):
        if self.server_url:
            threading.Thread(target=self.upload_worker, daemon=True).start()
            threading.Thread(target=self.video_stream_worker, daemon=True).start()

    def _connect_ws(self, ws_attr, timeout):
        if not self.server_url:
            return None
        ws = getattr(self, ws_attr, None)

        if ws:
            try:
                if ws.connected:
                    return ws
            except:
                pass

        try:
            ws = websocket.create_connection(self.server_url, timeout=timeout)
            setattr(self, ws_attr, ws)
            return ws
        except Exception as e:
            print(f"❌ [{ws_attr}] WebSocket 连接失败: {e}")
            setattr(self, ws_attr, None)
            return None

    def _close_ws(self, ws_attr):
        ws = getattr(self, ws_attr, None)
        if not ws:
            return
        try:
            ws.close()
        except:
            pass
        setattr(self, ws_attr, None)

    def _send_payload(self, payload, ws_attr, timeout, allow_drop=False):
        if not self.server_url:
            return False

        import json
        data_str = json.dumps(payload)

        attempts = 3 if not allow_drop else 1

        for attempt in range(attempts):
            ws = self._connect_ws(ws_attr, timeout)
            if not ws:
                if not allow_drop:
                    time.sleep(0.3)
                continue
            try:
                ws.send(data_str)
                return True
            except Exception as e:
                if not allow_drop:
                    print(f"⚠️ [{payload.get('type', 'payload')}] WS发送失败: {e}")
                self._close_ws(ws_attr)
                if not allow_drop:
                    time.sleep(0.2)
        return False

    def image_to_base64(self, img_np, quality=80, resize_width=None):
        if img_np is None:
            return ""

        import base64
        try:
            target_img = img_np
            if resize_width and img_np.shape[1] > resize_width:
                ratio = resize_width / img_np.shape[1]
                dim = (resize_width, int(img_np.shape[0] * ratio))
                target_img = cv2.resize(img_np, dim, interpolation=cv2.INTER_AREA)

            _, buffer = cv2.imencode('.jpg', target_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            b64_str = base64.b64encode(buffer).decode('utf-8')
            return b64_str
        except Exception as e:
            print(f"⚠️ 图片转Base64失败: {e}")
            return ""

    def video_stream_worker(self):
        while self.running:
            try:
                frame = self.video_queue.get(timeout=0.01)
            except Empty:
                continue

            try:
                video_b64 = self.image_to_base64(
                    frame,
                    quality=self.video_stream_quality,
                    resize_width=self.video_stream_width
                )

                payload = {
                    "type": "realvideo",
                    "timestamp": str(datetime.now().strftime('%Y-%m-%d %H:%M:%S')),
                    "image_base64": video_b64
                }

                self._send_payload(payload, '_video_ws', timeout=0.5, allow_drop=True)

            except Exception as e:
                print(f"❌ 视频流线程错误: {e}")
            finally:
                self.video_queue.task_done()

    def upload_worker(self):
        while self.running:
            try:
                data_pack = self.upload_queue.get(timeout=1.0)
            except Empty:
                continue

            try:
                raw_b64 = self.image_to_base64(data_pack['raw_img'], quality=70, resize_width=self.upload_image_width)
                inf_b64 = self.image_to_base64(data_pack['inf_img'], quality=70, resize_width=self.upload_image_width)

                payload = {
                    "type": "nightAlert",
                    "alert_type": data_pack['alert_type'],
                    "timestamp": str(data_pack['timestamp']),
                    "person_count": str(data_pack['person_count']),
                    "thermal_count": str(data_pack['thermal_count']),
                    "image_raw_base64": raw_b64,
                    "image_inf_base64": inf_b64
                }

                sent = self._send_payload(payload, '_upload_ws', timeout=5.0, allow_drop=False)
                if sent:
                    print(f"🚀 [上传成功] 夜间巡检告警已发送 ({data_pack['alert_type']})")
                else:
                    print(f"❌ [上传失败] 稍后重试")
                    self.upload_queue.put(data_pack)
            except Exception as e:
                print(f"❌ 上传线程内部错误: {e}")
            finally:
                self.upload_queue.task_done()

    def simulate_thermal_detection(self, frame):
        """
        模拟热成像高温物体检测
        实际部署时替换为热成像相机数据源和处理逻辑
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        blurred = cv2.GaussianBlur(gray, (21, 21), 0)
        thresh = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            51, -15
        )

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        hotspots = []
        h, w = frame.shape[:2]
        min_area = (w * h) * 0.005

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect_ratio = max(bw, bh) / (min(bw, bh) + 1)
            if aspect_ratio > 4:
                continue
            hotspots.append([x, y, x + bw, y + bh, area])

        hotspots.sort(key=lambda h: h[4], reverse=True)
        return hotspots[:3]

    def run(self):
        if self.args.video_path:
            if not os.path.exists(self.args.video_path):
                print(f"❌ 视频文件不存在: {self.args.video_path}")
                return
            self.cap = cv2.VideoCapture(self.args.video_path)
        else:
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            real_fps = self.cap.get(cv2.CAP_PROP_FPS)
            print(f"📷 摄像头初始化: 请求 30 FPS | 实际获取 {real_fps} FPS")

        if not self.cap.isOpened():
            print("❌ 无法打开视频源")
            return

        print("\n" + "=" * 60)
        print("  🌙 夜间巡检系统已启动")
        print("  [q] 退出  [s] 手动截图  [t] 切换热成像检测")
        print("=" * 60 + "\n")

        while self.cap.isOpened() and self.running:
            start_time = time.time()
            ret, frame = self.cap.read()
            if not ret:
                if self.args.video_loop:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    break

            processed_frame, has_alert = self.process_frame(frame)

            if has_alert:
                self.save_alert_data(frame, processed_frame, has_alert)

            if self.server_url:
                try:
                    self.video_queue.put_nowait(processed_frame.copy())
                except Full:
                    pass

            fps = 1.0 / (time.time() - start_time + 0.001)
            cv2.putText(processed_frame, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            self.draw_status_bar(processed_frame)

            if not self.args.no_display:
                cv2.imshow('Night Patrol Detection System', processed_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.running = False
                break
            elif key == ord('s'):
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                save_path = os.path.join(self.image_data_folder, f"screenshot_{ts}.jpg")
                cv2.imwrite(save_path, frame)
                print(f"📸 手动截图已保存: screenshot_{ts}.jpg")
            elif key == ord('t'):
                self.thermal_enabled = not self.thermal_enabled
                status = "开启" if self.thermal_enabled else "关闭"
                print(f"🔥 热成像检测已{status}")
                if self.thermal_enabled and not self.simulate_thermal:
                    print("⚠️  提示: 当前无真实热成像相机，可配合 --simulate-thermal 使用模拟模式")

        self.cleanup()

    def process_frame(self, frame):
        now = time.time()
        person_detections = []
        thermal_detections = []

        results = self.person_model(frame, verbose=False, conf=self.person_conf)

        for res in results:
            for box in res.boxes:
                cls_id = int(box.cls[0])
                cls_name = res.names[cls_id]
                conf = float(box.conf[0])

                if cls_name.lower() != 'person':
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                h, w = frame.shape[:2]
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)

                person_detections.append({
                    'type': 'person',
                    'bbox': [x1, y1, x2, y2],
                    'conf': conf
                })

        if person_detections:
            if now - self.last_person_alert_time > self.alert_cooldown:
                self.last_person_alert_time = now
                print(f"🚨 [人员告警] 检测到 {len(person_detections)} 名闯入人员!")

        if self.thermal_enabled:
            thermal_detections = self.detect_thermal_anomalies(frame, now)

        has_alert = len(person_detections) > 0 or len(thermal_detections) > 0

        self.person_alert_active = len(person_detections) > 0
        self.thermal_alert_active = len(thermal_detections) > 0

        return self.draw_detections(frame, person_detections, thermal_detections), has_alert

    def detect_thermal_anomalies(self, frame, now):
        thermal_detections = []

        if self.simulate_thermal:
            hotspots = self.simulate_thermal_detection(frame)
            for h in hotspots[:3]:
                thermal_detections.append({
                    'type': 'thermal',
                    'bbox': [h[0], h[1], h[2], h[3]],
                    'conf': min(0.95, h[4] / 50000.0)
                })
        else:
            # TODO: 接入真实热成像相机数据
            # 此处预留给热成像相机SDK调用
            pass

        if thermal_detections and now - self.last_thermal_alert_time > self.alert_cooldown:
            self.last_thermal_alert_time = now
            mode = "[模拟]" if self.simulate_thermal else ""
            print(f"🔥 [高温告警{mode}] 检测到 {len(thermal_detections)} 处可疑高温区域!")

        return thermal_detections

    def draw_detections(self, frame, person_detections, thermal_detections):
        img_pil = PILImage.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)

        # 绘制人员检测框 - 红色
        for det in person_detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['conf']

            draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)

            label = f"INTRUDER {conf:.2f}"
            tb = draw.textbbox((0, 0), label, font=self.font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]

            # 红色背景标签
            draw.rectangle([x1, y1 - th - 8, x1 + tw + 8, y1], fill=(200, 0, 0))
            draw.text((x1 + 4, y1 - th - 6), label, font=self.font, fill=(255, 255, 255))

            # 警告图标 (感叹号)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            draw.text((cx - 8, cy - 10), "⚠", font=self.font, fill=(255, 255, 0))

        # 绘制热成像高温区域 - 橙色
        for det in thermal_detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['conf']

            draw.rectangle([x1, y1, x2, y2], outline=(255, 140, 0), width=3)

            label = f"HOTSPOT {conf:.2f}"
            tb = draw.textbbox((0, 0), label, font=self.font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]

            draw.rectangle([x1, y2, x1 + tw + 8, y2 + th + 8], fill=(255, 100, 0))
            draw.text((x1 + 4, y2 + 4), label, font=self.font, fill=(255, 255, 255))

        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    def draw_status_bar(self, frame):
        h, w = frame.shape[:2]

        bar_y = h - 45
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, bar_y), (w, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

        # 系统名称
        cv2.putText(frame, "NIGHT PATROL", (10, bar_y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        # 人员检测状态
        person_color = (0, 0, 255) if self.person_alert_active else (100, 100, 100)
        person_status = "ALERT" if self.person_alert_active else "OK"
        cv2.putText(frame, f"Intruder: {person_status}", (200, bar_y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, person_color, 2)

        # 热成像状态
        if self.thermal_enabled:
            t_color = (0, 140, 255) if self.thermal_alert_active else (100, 100, 100)
            t_status = "ALERT" if self.thermal_alert_active else "OK"
            mode = "(Sim)" if self.simulate_thermal else ""
            cv2.putText(frame, f"Thermal {mode}: {t_status}", (420, bar_y + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, t_color, 2)
        else:
            cv2.putText(frame, "Thermal: OFF", (420, bar_y + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 2)

    def save_alert_data(self, raw_frame, inf_frame, has_alert):
        ts_pretty = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        ts_file = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{ts_file}"

        txt_path = os.path.join(self.image_data_folder, f"alert_{base_name}.txt")
        try:
            with open(txt_path, "w", encoding='utf-8') as f:
                f.write(f"=== 夜间巡检告警记录 ===\n")
                f.write(f"时间: {ts_pretty}\n")
                f.write(f"人员告警: {'是' if self.person_alert_active else '否'}\n")
                f.write(f"高温告警: {'是' if self.thermal_alert_active else '否'}\n")
        except:
            pass

        img_sub = os.path.join(self.image_data_folder, f"alert_{base_name}")
        os.makedirs(img_sub, exist_ok=True)
        try:
            cv2.imwrite(os.path.join(img_sub, "raw.jpg"), raw_frame)
            cv2.imwrite(os.path.join(img_sub, "inference.jpg"), inf_frame)
        except:
            pass

        if self.server_url:
            alert_types = []
            if self.person_alert_active:
                alert_types.append("person")
            if self.thermal_alert_active:
                alert_types.append("thermal")

            self.upload_queue.put({
                'alert_type': ','.join(alert_types),
                'timestamp': ts_pretty,
                'person_count': '1' if self.person_alert_active else '0',
                'thermal_count': '1' if self.thermal_alert_active else '0',
                'raw_img': raw_frame,
                'inf_img': inf_frame
            })

    def cleanup(self):
        print("💾 正在保存剩余数据...")
        self.running = False
        if self.cap:
            self.cap.release()
        self._close_ws('_video_ws')
        self._close_ws('_upload_ws')
        cv2.destroyAllWindows()
        print("✅ 夜间巡检系统已退出")


def parse_args():
    parser = argparse.ArgumentParser(description="夜间巡检目标检测系统")

    parser.add_argument('--person-model', type=str, default='models/yolov8s.pt',
                        help='人员检测模型路径')
    parser.add_argument('--person-conf', type=float, default=0.3,
                        help='人员检测置信度阈值')

    parser.add_argument('--enable-thermal', action='store_true',
                        help='开启热成像高温物体检测')
    parser.add_argument('--simulate-thermal', action='store_true',
                        help='模拟热成像数据 (用于测试，无需真实热成像相机)')

    parser.add_argument('--video-path', type=str, default=None,
                        help='视频文件路径 (不指定则使用摄像头)')
    parser.add_argument('--video-loop', action='store_true',
                        help='视频循环播放')

    parser.add_argument('--no-display', action='store_true',
                        help='不显示窗口 (无头模式)')

    parser.add_argument('--server-url', type=str, default=None,
                        help='WebSocket服务器地址')

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    system = NightPatrolSystem(args)
    system.run()