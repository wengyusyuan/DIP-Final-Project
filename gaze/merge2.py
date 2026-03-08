import cv2
import numpy as np
import time
import os

# ==========================================
# 0. 引入 GazeTracking
# ==========================================
try:
    from gaze_tracking import GazeTracking
    GAZE_AVAILABLE = True
    print("成功載入 GazeTracking 模組")
except ImportError:
    print("警告：找不到 gaze_tracking 模組，請確保資料夾在同一目錄下。")
    GAZE_AVAILABLE = False

# ==========================================
# 1. 幾何校正參數讀取
# ==========================================
PARAM_PATH = 'parameters/calib_param.npz'

if not os.path.exists(PARAM_PATH):
    # 為了不讓程式崩潰，這裡僅做提示，若無檔案則設為 None
    print(f"提示：找不到幾何參數 {PARAM_PATH}，略過幾何校正。")
    GEOMETRY_READY = False
    mtx, dist = None, None
else:
    data = np.load(PARAM_PATH)
    mtx = data['mtx']
    dist = data['dist']
    GEOMETRY_READY = True
    print("已載入幾何校正參數")

# ==========================================
# 2. 你的 ScientificISP (保持原樣)
# ==========================================
class ScientificISP:
    def __init__(self):
        self.ccm_matrix = np.array([
            [ 1.439, -0.352, -0.055],
            [-0.153,  1.251, -0.183],
            [-0.416,  0.466,  0.793]
        ])
        self.bgr_ccm = self._convert_ccm_to_bgr(self.ccm_matrix)

    def _convert_ccm_to_bgr(self, rgb_ccm):
        bgr = np.zeros((3, 3))
        bgr[0,0], bgr[0,1], bgr[0,2] = rgb_ccm[2,2], rgb_ccm[2,1], rgb_ccm[2,0]
        bgr[1,0], bgr[1,1], bgr[1,2] = rgb_ccm[1,2], rgb_ccm[1,1], rgb_ccm[1,0]
        bgr[2,0], bgr[2,1], bgr[2,2] = rgb_ccm[0,2], rgb_ccm[0,1], rgb_ccm[0,0]
        return bgr

    def process(self, frame, p_value, b_adjust=1.0, r_adjust=1.0):
        img_float = frame.astype(np.float32) / 255.0
        img_linear = cv2.pow(img_float, 2.2)

        b_gain, g_gain, r_gain = self._awb_minkowski(img_linear, p=p_value)

        b_gain *= b_adjust 
        r_gain *= r_adjust 

        img_linear[:, :, 0] *= b_gain
        img_linear[:, :, 1] *= g_gain
        img_linear[:, :, 2] *= r_gain

        img_linear = cv2.transform(img_linear, self.bgr_ccm)

        img_linear = np.clip(img_linear, 0, 1.0)
        img_srgb = cv2.pow(img_linear, 1.0 / 2.2)
        final_frame = (img_srgb * 255).astype(np.uint8)
        
        return final_frame, (b_gain, g_gain, r_gain)

    def _awb_minkowski(self, img_linear, p):
        B, G, R = cv2.split(img_linear)
        R_mean = np.mean(np.power(R, p)) ** (1.0/p)
        G_mean = np.mean(np.power(G, p)) ** (1.0/p)
        B_mean = np.mean(np.power(B, p)) ** (1.0/p)
        
        eps = 1e-6
        b_gain = (G_mean + eps) / (B_mean + eps)
        g_gain = 1.0
        r_gain = (G_mean + eps) / (R_mean + eps)
        return np.clip([b_gain, g_gain, r_gain], 0.5, 4.0)

# ==========================================
# 3. 主程式
# ==========================================
save_flag = False
def mouse_callback(event, x, y, flags, param):
    global save_flag
    if event == cv2.EVENT_LBUTTONDOWN:
        save_flag = True

def run_full_pipeline_with_gaze():
    global save_flag
    
    RESULT_FOLDER = "final_results"
    if not os.path.exists(RESULT_FOLDER):
        os.makedirs(RESULT_FOLDER)

    cap = cv2.VideoCapture(0)
    # camera_id = 0
    # cap = cv2.VideoCapture(camera_id)
    # if not cap.isOpened():
    #     print("無法開啟 camera 0，嘗試開啟 camera 1...")
    #     cap = cv2.VideoCapture(1)
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # 實例化 ISP
    isp = ScientificISP()
    
    # 實例化 GazeTracking
    gaze = None
    if GAZE_AVAILABLE:
        gaze = GazeTracking()

    # 預設參數
    current_p = 6
    algo_name = "Shades of Grey"
    current_b_adjust = 1.0 
    current_r_adjust = 1.0

    window_name = "ISP + Gaze Tracking"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    print("Demo Started")
    print("---------------------------------------")
    print("按 [T/G] 調整藍色 | [Y/H] 調整紅色")
    print("按 [1/2/3] 切換演算法")
    print("按 [Q] 離開")

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        h, w = frame.shape[:2]

        # 為了比較，保留一個原始畫面
        raw_display = frame.copy()
        processed_frame = frame.copy()

        # [Stage 1] 幾何校正 (Undistort)
        if GEOMETRY_READY and mtx is not None:
            newcameramtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w,h), 1, (w,h))
            processed_frame = cv2.undistort(processed_frame, mtx, dist, None, newcameramtx)
            # 這裡是否要裁切視情況而定，如果不裁切視角比較廣，有助於 Gaze Tracking
            x, y, w_roi, h_roi = roi
            processed_frame = processed_frame[y:y+h_roi, x:x+w_roi]
            processed_frame = cv2.resize(processed_frame, (w, h))

        # [Stage 2] 顏色校正 (ISP Process)
        # 這裡會產出顏色漂亮的圖
        processed_frame, gains = isp.process(processed_frame, 
                                            p_value=current_p,
                                            b_adjust=current_b_adjust,
                                            r_adjust=current_r_adjust)

        # [Stage 3] Gaze Tracking (在 ISP 處理後的圖上執行)
        # 用來顯示結果的變數，預設等於處理後的圖
        final_display_frame = processed_frame.copy() 
        
        if gaze is not None:
            # 分析眼睛
            gaze.refresh(processed_frame)
            
            # 取得帶有標記的畫面 (眼睛上的十字)
            # annotated_frame 會回傳畫好的圖，我們以它為基礎
            final_display_frame = gaze.annotated_frame()

            # 判斷方向
            text_gaze = ""
            if gaze.is_blinking():
                text_gaze = "Blinking"
            elif gaze.is_right():
                text_gaze = "Looking Right"
            elif gaze.is_left():
                text_gaze = "Looking Left"
            elif gaze.is_center():
                text_gaze = "Looking Center"
            
            # 取得瞳孔座標 (如果需要做其他應用)
            left_pupil = gaze.pupil_left_coords()
            right_pupil = gaze.pupil_right_coords()

            # 顯示眼動文字
            cv2.putText(final_display_frame, text_gaze, (w - 200, 60), 
                        cv2.FONT_HERSHEY_DUPLEX, 0.9, (147, 58, 31), 2)
            
            if left_pupil and right_pupil:
                cv2.putText(final_display_frame, f"L:{left_pupil} R:{right_pupil}", (w - 250, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # === 疊加 ISP 資訊 UI ===
        # 把原本的文字疊上去
        info_text = f"Algo: {algo_name}"
        cv2.putText(final_display_frame, info_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        gain_text = f"Gains: R:{gains[2]:.2f} B:{gains[0]:.2f}"
        cv2.putText(final_display_frame, gain_text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        adjust_text = f"Adj: B*{current_b_adjust:.1f} R*{current_r_adjust:.1f}"
        cv2.putText(final_display_frame, adjust_text, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # === 組合畫面 (左: Raw, 右: ISP+Gaze) ===
        combined_view = np.hstack((raw_display, final_display_frame))
        cv2.imshow(window_name, combined_view)

        # === 互動控制 ===
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('1'):
            current_p = 1
            algo_name = "Grey World"
        elif key == ord('2'):
            current_p = 6
            algo_name = "Shades of Grey"
        elif key == ord('3'):
            current_p = 50
            algo_name = "Max-RGB"
        elif key == ord('t'): current_b_adjust += 0.1
        elif key == ord('g'): 
            current_b_adjust -= 0.1
            if current_b_adjust < 0.1: current_b_adjust = 0.1
        elif key == ord('y'): current_r_adjust += 0.1
        elif key == ord('h'): 
            current_r_adjust -= 0.1
            if current_r_adjust < 0.1: current_r_adjust = 0.1
            
        # 拍照
        if save_flag:
            timestamp = int(time.time())
            filename = os.path.join(RESULT_FOLDER, f"result_{timestamp}.jpg")
            cv2.imwrite(filename, combined_view)
            print(f"[已儲存] {filename}")
            save_flag = False

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_full_pipeline_with_gaze()