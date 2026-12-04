import cv2
import numpy as np
from ultralytics import YOLO


class Yolo:
    def __init__(self, model_name="yolov8n.pt", conf_threshold=0.5, target_cls=0):
        """
        YOLOv8 による人物検出クラス
        arUco クラスと同じインターフェース (detect / get_state) を持つ
        :param model_name: 使用する YOLO モデル (初回は自動ダウンロード)
        :param conf_threshold: 検出とみなす信頼度のしきい値
        :param target_cls: 追跡対象のクラスID (COCO の 0 = person)
        """
        print(f"YOLO モデルを読み込み中: {model_name} ...")
        self.model = YOLO(model_name)
        self.conf_threshold = conf_threshold
        self.target_cls = target_cls

    def detect(self, image, draw=True):
        """
        画像から人物を検出し、最も大きいバウンディングボックスの中心座標と面積を返す
        :param image: 入力画像 (BGR形式)
        :param draw: バウンディングボックスを描画するかどうか
        :return: (centers, area, output_img)
                 centers: [cx, cy] (未検出時は [])
                 area: バウンディングボックス面積 (未検出時は None)
                 output_img: 描画済み画像 (BGR)
        """
        if image is None or image.size == 0:
            print("⚠️ detect() に空の画像が渡されました。")
            return [], None, image

        # 対象クラスのみ推論
        results = self.model(image, classes=[self.target_cls],
                             conf=self.conf_threshold, verbose=False)
        boxes = results[0].boxes

        output_img = image.copy()
        if boxes is None or len(boxes) == 0:
            return [], None, output_img

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])

        # 面積最大 (= 最も近いと考えられる) 人物を選択
        best = int(np.argmax(areas))
        x1, y1, x2, y2 = xyxy[best]
        area = float(areas[best])
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        centers = [cx, cy]

        if draw:
            cv2.rectangle(output_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.circle(output_img, (cx, cy), 5, (0, 0, 255), -1)
            label = f"Person: {confs[best]:.2f}"
            cv2.putText(output_img, label, (int(x1), max(int(y1) - 10, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        return centers, area, output_img

    def get_state(self, obs, a=np.array([0.0, 0.0], dtype=np.float32)):
        """
        検出座標と前回の行動から状態ベクトルを作成 (arUco.get_state と同じ)
        :return: [diff_x/960, diff_y/720, prev_yaw, prev_z]
        """
        agent_pos = np.array(obs, dtype=np.float32)
        target_pos = np.array([480, 360], dtype=np.float32)

        s_x, s_y = target_pos - agent_pos
        s_x, s_y = s_x / 960, s_y / 720
        state = np.array([s_x, s_y], dtype=np.float32)
        state = np.hstack((state, a))
        return state
