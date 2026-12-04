from djitellopy import Tello 
import time
import cv2   
import threading
from collections import deque
import queue
import numpy as np
from aruco import arUco
from yolo import Yolo
from TD3 import TD3

# 検出器の切り替え: "aruco" または "yolo"
DETECTOR = "yolo"


def image_thread(image_queue):
    scale = 30
    area = None

    # ─────────────────────────────────────────
    # [ここから新規追加] 行動状態の初期値と前後移動しきい値・速度の設定
    # ─────────────────────────────────────────
    a = np.array([0.0, 0.0], dtype=np.float32)  # UnboundLocalError 防止のため、ループ外で初期化
    
    if DETECTOR == "yolo":
        # 人物のバウンディングボックスはマーカーより大きいため別のしきい値 (要調整)
        AREA_MIN = 60000       # 人物が遠い場合の面積しきい値 -> 前進
        AREA_MAX = 150000      # 人物が近い場合の面積しきい値 -> 後退
    else:
        AREA_MIN = 20000       # マーカーが遠い場合の面積しきい値 -> 前進
        AREA_MAX = 50000       # マーカーが近い場合の面積しきい値 -> 後退
    SPEED_FORWARD = 15     # 前進ピッチ速度 (Tello SDK用: 15)
    SPEED_BACKWARD = -15   # 後退ピッチ速度 (Tello SDK用: -15)
    # ─────────────────────────────────────────

    while True:
        try:

            # tellloから最新の画像を非同期で取得
            img = me.get_frame_read().frame
            if img is None:
                print("フレーム取得に失敗しました。スキップします。")
                time.sleep(0.1) # 少し待ってからリトライ
                continue # このループの残りの処理をスキップして次に進む
            stream_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            centers, area, output_img = detector.detect(stream_bgr)
            # キューが満杯なら一番古い画像を破棄
            if image_queue.full():
                image_queue.get()
            # 最新の画像をキューに追加
            image_queue.put(output_img)
            #prin("success")
            
            # 状態取得
            norm_a = np.array([0.0, 0.0], dtype=np.float32)
            MARGIN = 50
            pitch = 0
            
            if len(centers) > 0:
                x, y = centers
                if (480 - MARGIN) < x < (480+MARGIN) and (360-MARGIN) < y < (360+MARGIN):
                    a = norm_a
                    status = "Centered"
                else:
                    s = detector.get_state(centers, a)
                    a = agent.action(s)
                    status = "Tracking"
                
                # 面積 (area) に基づき前進・後退・停止を判定
                box_area = area if area is not None else 0
                if box_area < AREA_MIN:
                    pitch = SPEED_FORWARD
                    status += " | Forward"
                elif box_area > AREA_MAX:
                    pitch = SPEED_BACKWARD
                    status += " | Backward"
                else:
                    pitch = 0
                    status += " | Stop"
            else:
                a = norm_a
                pitch = 0
                status = "Nodetect"
                
            yaw, z = a
            yaw = - int(scale * yaw)
            z = int(scale * z)
            print(f"Status: {status} | pitch={pitch}, yaw={yaw}, z={z}, area={area}")
            
            # send_rc_control(roll, pitch, throttle, yaw)
            me.send_rc_control(0, pitch, z, yaw)
            # 取得間隔を調整（例: 0.03秒 = 約33fps）
            
            time.sleep(1/30)
        except Exception as e:
            print("Error:", e)
            
        
def main():
    print(me.get_battery())
    me.takeoff()
    time.sleep(1)
    image_queue = queue.Queue(maxsize=1) # 4フレームを保持
    thread = threading.Thread(target=image_thread, args=(image_queue,))
    thread.daemon = True # メインスレッド終了時にスレッドも終了
    thread.start()
    print("thread on")
    while True:
        
        if not image_queue.empty():
            frame = image_queue.get()
            cv2.imshow("Tello", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    me.land()
    me.streamoff()
    cv2.destroyAllWindows()
if __name__ == "__main__":
    me = Tello()
    me.connect()
    me.streamon()
    agent = TD3()
    detector = Yolo("yolov8n.pt") if DETECTOR == "yolo" else arUco()
    try :
        agent.load("actor_target_eps10000.pth", "critic_target_eps10000.pth")
        print("ロード成功")
    except Exception as e:
        print("モデル読み込みエラー",e)

    main()