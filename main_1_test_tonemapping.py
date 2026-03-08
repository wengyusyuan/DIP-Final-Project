import cv2
import numpy as np
import os
import sys
import time

# ==========================================
# 0. 外部模組引入 (GazeTracking & Contrib check)
# ==========================================
try:
    from gaze_tracking import GazeTracking
    GAZE_AVAILABLE = True
    print("✅ 成功載入 GazeTracking 模組")
except ImportError:
    print("⚠️ 警告：找不到 gaze_tracking 模組，眼動追蹤功能將被停用。")
    GAZE_AVAILABLE = False

# 檢查是否有 ximgproc (用於導向濾波)
try:
    cv2.ximgproc.guidedFilter 
    GUIDED_FILTER_AVAILABLE = True
except AttributeError:
    print("⚠️ 警告：未安裝 opencv-contrib-python，將跳過導向濾波降噪步驟。")
    GUIDED_FILTER_AVAILABLE = False

    
# ==========================================
# 1. 類別定義：ISP 處理核心
# ==========================================
class BlackLevelCorrector:
    
    def __init__(self, black_level):
        self.black_level = black_level
        self.lut = None
        self._init_lut()

    def _init_lut(self):
        x = np.arange(256).astype(np.float32)
        x_subtracted = x - self.black_level
        scale_factor = 255.0 / (255.0 - self.black_level + 1e-6)
        x_scaled = x_subtracted * scale_factor
        lut = np.clip(x_scaled, 0, 255).astype(np.uint8)
        self.lut = lut.reshape(256, 1)

    def process(self, frame):
        return cv2.LUT(frame, self.lut) 

class AdvancedISP:
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        
        # 參數路徑設定
        self.param_path = 'parameters/cali_parameter_1204.npz'
        self.lsc_path = 'parameters/lens_shading_map_1204rgb.npy'
        
        # CCM 矩陣 (RGB 順序)
        self.ccm_matrix_rgb = np.array([
            [0.834, 0.350, 0.062],
            [-0.264, 1.057, 0.271],
            [-0.163, -0.434, 1.534]
        ])
        
        self.ccm_matrix_bgr = self._convert_ccm_to_bgr(self.ccm_matrix_rgb)
        
        # 初始化 BLC
        self.blc = BlackLevelCorrector(black_level=7)
        
        # 載入校正參數
        self.mtx, self.dist = None, None
        self.newcameramtx = None
        self.roi = None
        self.lsc_map = None
        self.geometry_ready = False
        self._load_parameters()

    def _convert_ccm_to_bgr(self, rgb_ccm):
        bgr = np.zeros((3, 3))
        bgr[0,0], bgr[0,1], bgr[0,2] = rgb_ccm[2,2], rgb_ccm[2,1], rgb_ccm[2,0]
        bgr[1,0], bgr[1,1], bgr[1,2] = rgb_ccm[1,2], rgb_ccm[1,1], rgb_ccm[1,0]
        bgr[2,0], bgr[2,1], bgr[2,2] = rgb_ccm[0,2], rgb_ccm[0,1], rgb_ccm[0,0]
        return bgr

    def _load_parameters(self):
        # 1. 幾何校正參數
        if os.path.exists(self.param_path):
            try:
                data = np.load(self.param_path)
                self.mtx = data['mtx']
                self.dist = data['dist']
                self.newcameramtx, self.roi = cv2.getOptimalNewCameraMatrix(
                    self.mtx, self.dist, (self.width, self.height), 1, (self.width, self.height))
                self.geometry_ready = True
                print("✅ ISP: 已載入幾何校正參數")
            except Exception as e:
                print(f"❌ ISP: 讀取幾何參數失敗: {e}")
        else:
            print(f"⚠️ ISP: 找不到 {self.param_path}，跳過幾何校正")

        # 2. LSC 參數
        if os.path.exists(self.lsc_path):
            try:
                lsc_map = np.load(self.lsc_path)
                if lsc_map.shape[1] == self.width and lsc_map.shape[0] == self.height:
                    self.lsc_map = lsc_map
                    print("✅ ISP: 已載入 Lens Shading Map")
                else:
                    print(f"❌ ISP: LSC Map 尺寸 {lsc_map.shape} 不符")
            except Exception as e:
                print(f"❌ ISP: 讀取 LSC 失敗: {e}")
        else:
            print(f"⚠️ ISP: 找不到 {self.lsc_path}，跳過 LSC")

    def _linearize(self, img_uint8):
        img_float = img_uint8.astype(np.float32) / 255.0
        return cv2.pow(img_float, 2.2)

    def _gamma_correction(self, img_linear):
        # 這裡會做 clip 0~1，如果沒有 Tone Mapping，超過 1 的值就會被截斷 (過曝)
        img_clipped = np.clip(img_linear, 0, 1.0)
        img_gamma = cv2.pow(img_clipped, 1.0 / 2.2)
        return (img_gamma * 255).astype(np.uint8)

    # [修改] 優化版過曝處理 (Tone Mapping + 亮度補償)
    def _tone_mapping(self, img_linear):
        """
        Reinhard Tone Mapping，並加上亮度補償增益。
        原始的 I/(1+I) 會讓畫面整體變暗，這裡乘上一個增益值來拉升中間調亮度。
        """
        # [參數調整] 試著調整這個值 (建議範圍 1.5 ~ 2.5)
        # 值越大，整體畫面越亮，但太高可能會讓高光再次輕微過曝
        brightness_gain = 1.8 
        
        # 1. 確保輸入非負
        img_safe = np.clip(img_linear, 0, None)
        
        # 2. 基本 Reinhard 映射: 壓縮高光 (這步會讓畫面變暗)
        mapped = img_safe / (1.0 + img_safe)
        
        # 3. 額外亮度增益 (解決"太暗"和"咖啡色濾鏡感"的問題)
        mapped_brightened = mapped * brightness_gain
        
        # 4. 確保輸出在 0~1 之間 (避免增益後數值溢出)
        return np.clip(mapped_brightened, 0, 1.0)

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

    def _remove_chroma_noise_guided_float(self, img_linear, radius=8, eps=0.03, saturation=1.2):
        if not GUIDED_FILTER_AVAILABLE: return img_linear
        
        lab = cv2.cvtColor(img_linear, cv2.COLOR_BGR2Lab)
        l, a, b = cv2.split(lab)
        guide = l
        try:
            a_clean = cv2.ximgproc.guidedFilter(guide, a, radius, eps, -1) 
            b_clean = cv2.ximgproc.guidedFilter(guide, b, radius, eps, -1)
            
            a_boost = a_clean * saturation
            b_boost = b_clean * saturation
            
            lab_clean = cv2.merge([l, a_boost, b_boost])
            result = cv2.cvtColor(lab_clean, cv2.COLOR_Lab2BGR)
            return result
        except:
            return img_linear

    # [保持上一步的修改] enable_tone_mapping 參數
    def process_frame(self, frame, p_value=6, b_adjust=1.0, r_adjust=1.0, enable_tone_mapping=True):
        # 1. BLC
        blc_frame = self.blc.process(frame)
        # 2. Linearize
        img_linear = self._linearize(blc_frame)
        # 3. Undistort
        if self.geometry_ready:
            img_linear = cv2.undistort(img_linear, self.mtx, self.dist, None, self.newcameramtx)
            x, y, w_roi, h_roi = self.roi
            img_linear = img_linear[y:y+h_roi, x:x+w_roi]
            img_linear = cv2.resize(img_linear, (self.width, self.height))
        # 4. LSC
        if self.lsc_map is not None:
            img_linear = img_linear / self.lsc_map
        # 5. AWB
        gains = self._awb_minkowski(img_linear, p=p_value)
        gains[0] *= b_adjust
        gains[2] *= r_adjust
        img_linear[:, :, 0] *= gains[0]
        img_linear[:, :, 1] *= gains[1]
        img_linear[:, :, 2] *= gains[2]
        # 6. Denoise
        img_denoised = self._remove_chroma_noise_guided_float(img_linear, radius=8, eps=0.03, saturation=1.2)
        # 7. CCM
        img_ccm = cv2.transform(img_denoised, self.ccm_matrix_bgr)
        
        # --- [核心] 根據參數決定是否進行 Tone Mapping ---
        if enable_tone_mapping:
            # 啟用：先 Tone Mapping (含亮度補償)，再 Gamma
            img_to_gamma = self._tone_mapping(img_ccm)
        else:
            # 停用：直接將線性圖丟給 Gamma (高光會被截斷)
            img_to_gamma = img_ccm

        # 8. Gamma -> Output
        final_output = self._gamma_correction(img_to_gamma)
        
        return final_output, gains

# ==========================================
# 2. 類別定義：防手震 (Zero Latency)
# ==========================================
class ZeroLatencyStabilizer:
    def __init__(self, smooth_alpha=0.12, zoom_scale=1.1):
        self.prev_gray = None
        self.prev_corners = None
        self.trajectory = np.array([0, 0, 0], dtype=np.float32) 
        self.smooth_trajectory = np.array([0, 0, 0], dtype=np.float32) 
        self.alpha = smooth_alpha
        self.scale = zoom_scale

    def process(self, frame):
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if self.prev_gray is None:
            self.prev_gray = curr_gray
            self.prev_corners = cv2.goodFeaturesToTrack(curr_gray, maxCorners=200, qualityLevel=0.01, minDistance=30, blockSize=3)
            return frame

        if self.prev_corners is None or len(self.prev_corners) < 1:
            self.prev_corners = cv2.goodFeaturesToTrack(curr_gray, maxCorners=200, qualityLevel=0.01, minDistance=30, blockSize=3)
            if self.prev_corners is None: return frame
            
        prev_pts = self.prev_corners.astype(np.float32)
        curr_corners, status, err = cv2.calcOpticalFlowPyrLK(self.prev_gray, curr_gray, prev_pts, None)

        if curr_corners is None: 
            self.prev_gray = curr_gray
            return frame

        valid_status = status.ravel() == 1
        good_prev = prev_pts[valid_status]
        good_curr = curr_corners[valid_status]

        if len(good_prev) < 5: 
            self.prev_gray = curr_gray
            self.prev_corners = cv2.goodFeaturesToTrack(curr_gray, maxCorners=200, qualityLevel=0.01, minDistance=30, blockSize=3)
            return frame

        m, _ = cv2.estimateAffinePartial2D(good_prev, good_curr)
        
        if m is not None:
            dx, dy, da = m[0, 2], m[1, 2], np.arctan2(m[1, 0], m[0, 0])
        else:
            dx, dy, da = 0, 0, 0

        self.trajectory += np.array([dx, dy, da], dtype=np.float32)
        diff = self.trajectory - self.smooth_trajectory
        self.smooth_trajectory += self.alpha * diff
        dx_corr, dy_corr, da_corr = self.smooth_trajectory - self.trajectory
        
        h, w = frame.shape[:2]
        m_corr = cv2.getRotationMatrix2D((w//2, h//2), np.degrees(da_corr), 1)
        m_corr[0, 2] += dx_corr
        m_corr[1, 2] += dy_corr

        frame_stabilized = cv2.warpAffine(frame, m_corr, (w, h), borderMode=cv2.BORDER_CONSTANT)

        if self.scale > 1.0:
            frame_stabilized = cv2.warpAffine(frame_stabilized, 
                                              cv2.getRotationMatrix2D((w//2, h//2), 0, self.scale), 
                                              (w, h), 
                                              borderMode=cv2.BORDER_CONSTANT)

        self.prev_gray = curr_gray
        self.prev_corners = good_curr
        
        if len(self.prev_corners) < 50:
             new_corners = cv2.goodFeaturesToTrack(curr_gray, maxCorners=200, qualityLevel=0.01, minDistance=30, blockSize=3)
             if new_corners is not None:
                 self.prev_corners = new_corners

        return frame_stabilized

# ==========================================
# 3. 主程式：整合 ISP + Stabilizer + Gaze
# ==========================================
def main():
    # --- 設定 ---
    W, H = 640, 480
    RESULT_FOLDER = "final_results"
    if not os.path.exists(RESULT_FOLDER):
        os.makedirs(RESULT_FOLDER)

    # --- 初始化硬體 ---
    cap = cv2.VideoCapture(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    
    if not cap.isOpened():
        print("❌ 無法開啟攝影機")
        return

    # --- 初始化模組 ---
    isp = AdvancedISP(width=W, height=H)
    stabilizer = ZeroLatencyStabilizer(smooth_alpha=0.12, zoom_scale=1.1)
    gaze = GazeTracking() if GAZE_AVAILABLE else None

    # --- 狀態變數 ---
    p_value_awb = 6
    b_adjust_val = 1.1
    r_adjust_val = 0.9
    algo_name = "Shades of Grey"
    
    enable_stabilizer = True
    save_flag = False

    window_name = "Tone Mapping Comparison (Brightened)" # 修改視窗名稱
    cv2.namedWindow(window_name)

    def mouse_callback(event, x, y, flags, param):
        nonlocal save_flag
        if event == cv2.EVENT_LBUTTONDOWN:
            save_flag = True
    cv2.setMouseCallback(window_name, mouse_callback)

    print("\n🚀 System Started")
    print("---------------------------------------")
    print("【模式：過曝處理前後對比 (已提升亮度)】")
    print(" 左圖：無 Tone Mapping (高光截斷)")
    print(" 右圖：有 Tone Mapping + 亮度補償")
    print("---------------------------------------")
    print(" [T/G] 調整藍色 | [Y/H] 調整紅色")
    print(" [S] 開關防手震 (僅作用於右圖)")
    print(" [左鍵] 拍照")
    print(" [Q] 離開")
    print("---------------------------------------")

    while True:
        ret, frame = cap.read()
        if not ret: break

        # --- STEP 1: ISP 處理 (產生兩張圖) ---
        
        # 1.A 產生「無」過曝處理的影像 (左圖)
        isp_no_tm, _ = isp.process_frame(frame, 
                                         p_value=p_value_awb,
                                         b_adjust=b_adjust_val,
                                         r_adjust=r_adjust_val,
                                         enable_tone_mapping=False) # 關閉

        # 1.B 產生「有」過曝處理的影像 (右圖 - 最終輸出用)
        # 這裡會使用新的、帶有亮度補償的 _tone_mapping
        isp_with_tm, gains = isp.process_frame(frame, 
                                               p_value=p_value_awb,
                                               b_adjust=b_adjust_val,
                                               r_adjust=r_adjust_val,
                                               enable_tone_mapping=True) # 開啟

        # --- STEP 2: 防手震 (只對右圖處理) ---
        if enable_stabilizer:
            final_frame_right = stabilizer.process(isp_with_tm)
            stab_status = "ON"
        else:
            final_frame_right = isp_with_tm
            stab_status = "OFF"

        # --- STEP 3: Gaze Tracking (只在右圖偵測) ---
        gaze_info = ""
        left_pupil, right_pupil = None, None
        
        display_frame_right = final_frame_right.copy()

        if gaze is not None:
            gaze.refresh(final_frame_right)
            display_frame_right = gaze.annotated_frame()

            if gaze.is_blinking(): gaze_info = "Blinking"
            elif gaze.is_right(): gaze_info = "Looking Right"
            elif gaze.is_left(): gaze_info = "Looking Left"
            elif gaze.is_center(): gaze_info = "Looking Center"
            
            left_pupil = gaze.pupil_left_coords()
            right_pupil = gaze.pupil_right_coords()

        # --- UI 顯示資訊 (加在各自的圖上) ---
        
        # 左圖標示
        display_frame_left = isp_no_tm.copy()
        cv2.putText(display_frame_left, "[Before] No Tone Mapping", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.putText(display_frame_left, "(Highlights Clipped)", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # 右圖標示 (包含原本的 ISP/Gaze 資訊)
        cv2.putText(display_frame_right, "[After] TM + Bright Boost", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(display_frame_right, f"Gains: R:{gains[2]:.2f} B:{gains[0]:.2f}", (20, H-60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(display_frame_right, f"Stab: {stab_status}", (20, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if gaze_info:
            cv2.putText(display_frame_right, gaze_info, (W - 220, 60), cv2.FONT_HERSHEY_DUPLEX, 0.9, (147, 58, 31), 2)

        # --- 顯示合併畫面 ---
        # 左邊：無 Tone Mapping, 右邊：有 Tone Mapping + 防手震 + Gaze
        combined_view = np.hstack((display_frame_left, display_frame_right))
        cv2.imshow(window_name, combined_view)

        # --- 互動控制 ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        # ISP 切換
        elif key == ord('1'): p_value_awb = 1
        elif key == ord('2'): p_value_awb = 6
        elif key == ord('3'): p_value_awb = 50
        elif key == ord('r'):
            b_adjust_val = 1.0
            r_adjust_val = 1.0
            print("🔄 手動增益已重置")
        # 色溫微調
        elif key == ord('t'): b_adjust_val += 0.1
        elif key == ord('g'): b_adjust_val = max(0.1, b_adjust_val - 0.1)
        elif key == ord('y'): r_adjust_val += 0.1
        elif key == ord('h'): r_adjust_val = max(0.1, r_adjust_val - 0.1)
        # 防手震開關
        elif key == ord('s'):
            enable_stabilizer = not enable_stabilizer
            if enable_stabilizer:
                stabilizer = ZeroLatencyStabilizer(smooth_alpha=0.12, zoom_scale=1.1)

        # 拍照
        if save_flag:
            timestamp = int(time.time())
            filename = os.path.join(RESULT_FOLDER, f"comparison_bright_{timestamp}.jpg")
            cv2.imwrite(filename, combined_view)
            print(f"📸 [已儲存比較圖] {filename}")
            save_flag = False

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()