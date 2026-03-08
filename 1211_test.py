import cv2
import numpy as np
import os
import sys
import time
import matplotlib.pyplot as plt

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
        img_normalized = np.maximum(img_linear, 0) # 防止負數 (雖然理論上不會有，但工程上要做保護)
        img_gamma = np.power(img_normalized, 1.0 / 2.2) # 套用 Gamma 公式 ###
        img_gamma = img_gamma * 255.0 # 還原回 0 - 255
        img_output = np.clip(img_gamma, 0, 255).astype(np.uint8) # 因為做了運算，數值可能會超過 255，必須切掉
        return img_output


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
        
    def highlight_compression(self, img_linear, knee_threshold=210, max_output=255):
        """
        高光滾降 (Highlight Roll-off) / 軟膝壓縮 (Soft Knee)
        目的：將超過 knee_threshold 的數值平滑壓縮進 [knee_threshold, max_output] 區間，
            避免直接 Clip 造成的死白，同時保留中間調的對比度。
        
        :param img_linear: 輸入的浮點數影像 (預期會有 > 255 的數值)
        :param knee_threshold: 膝點 (開始壓縮的起始點)，建議 200~230
        :param max_output: 輸出的最大值，通常是 255
        """
        
        # 1. 複製影像，避免修改原始數據
        out = img_linear.copy()
        
        # 2. 建立遮罩：找出需要壓縮的高光區域
        mask = out > knee_threshold
        
        # 3. 核心壓縮算法 (Rational Function / 有理函數)
        # 我們希望輸入 (knee ~ 無限大) -> 映射到輸出 (knee ~ 255)
        # 公式：y = knee + (max - knee) * tanh((x - knee) / (max - knee)) 
        # 或者更簡單的漸近線公式：y = knee + (max - knee) * (x - knee) / ((x - knee) + k)
        
        # 這裡使用類 Tanh 的平滑過渡算法，效果最接近底片高光
        # x_diff 是 "超過膝點多少"
        x_diff = out[mask] - knee_threshold
        
        # 可調整參數 k：控制壓縮的硬度。
        # 理論上最大動態範圍假設為 1024 (給予緩衝)，依此計算斜率
        range_compression = max_output - knee_threshold
        
        # 使用漸近線公式 (Asymptotic compression)
        # 當 x_diff 很大時，輸出會無限接近 range_compression
        # 係數 2.0 可以控制曲線變平的速度
        compressed_val = range_compression * (x_diff) / (x_diff + range_compression * 0.5)
        
        out[mask] = knee_threshold + compressed_val
        
        return out


    def process_frame(self, frame, p_value=6, b_adjust=1.0, r_adjust=1.0):

        # 1. BLC
        blc_frame = self.blc.process(frame)
        blc_dis = blc_frame.copy()
        
        # 2. Linearize
        img_linear = self._linearize(blc_frame)
        
        # 3. 幾何校正 (Undistort)
        if self.geometry_ready:
            img_linear = cv2.undistort(img_linear, self.mtx, self.dist, None, self.newcameramtx)
            # 是否裁切 ROI 可選，這裡為了對齊 LSC Map 先不裁切，或者 resize
            x, y, w_roi, h_roi = self.roi
            img_linear = img_linear[y:y+h_roi, x:x+w_roi]
            img_linear = cv2.resize(img_linear, (self.width, self.height))
        barrel_dis = img_linear.copy()
        barrel_dis = self._gamma_correction(barrel_dis)

        # 4. LSC
        if self.lsc_map is not None:
            img_linear = img_linear / self.lsc_map
        lsc_dis = img_linear.copy()
        lsc_dis = self._gamma_correction(lsc_dis)

        # 5. AWB
        gains = self._awb_minkowski(img_linear, p=p_value)
        # 手動微調
        gains[0] *= b_adjust
        gains[2] *= r_adjust
        
        img_linear[:, :, 0] *= gains[0] # B
        img_linear[:, :, 1] *= gains[1] # G
        img_linear[:, :, 2] *= gains[2] # R

        awb_dis = img_linear.copy()
        awb_dis = self._gamma_correction(awb_dis)
        
        # 6. Chroma Noise Reduction
        img_denoised = self._remove_chroma_noise_guided_float(img_linear, radius=8, eps=0.03, saturation=1.2)
        
        chroma_dis = img_denoised.copy()
        chroma_dis = self._gamma_correction(chroma_dis)

        # 7. CCM
        img_ccm = cv2.transform(img_denoised, self.ccm_matrix_bgr)
        
        ccm_dis = img_ccm.copy()
        ccm_dis = self._gamma_correction(ccm_dis)
        
        img_ccm = self.highlight_compression(img_ccm, knee_threshold=210, max_output=255)   

        # 8. Gamma -> Output
        final_output = self._gamma_correction(img_ccm)

        return final_output, gains, blc_dis, barrel_dis, lsc_dis, awb_dis, chroma_dis, ccm_dis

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


def save_separate_steps(isp_history, titles, root_folder, timestamp):
    """
    將 ISP 歷史紀錄存成 7 張獨立的圖片，並放在專屬資料夾中
    """
    # 1. 建立專屬資料夾 (例如: results/capture_1700001234)
    # 這樣才不會讓你的 results 資料夾亂七八糟
    save_dir = os.path.join(root_folder, f"capture_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)

    print(f"📂 正在儲存 {len(isp_history)} 張圖片至: {save_dir} ...")

    for i, (img, title) in enumerate(zip(isp_history, titles)):
        
        # 2. 準備圖片 (防呆處理)
        save_img = img.copy()
        
        # 如果是 float (0.0-1.0) 或 16-bit，轉回 8-bit (0-255) 才能存成 jpg
        if save_img.dtype != np.uint8:
            save_img = cv2.normalize(save_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # 3. 處理檔名 (讓檔案好排序)
        # title 可能是 "1. BLC"，我們只取後面的文字 "BLC"
        # 檔名範例: step0_Original.jpg, step1_BLC.jpg
        clean_name = title.split('. ')[-1].replace(" ", "_") # 去除空格
        filename = f"step{i}_{clean_name}.jpg"
        full_path = os.path.join(save_dir, filename)

        # 4. 存檔
        cv2.imwrite(full_path, save_img)
    
    print("✅ 所有步驟圖片儲存完畢！")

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
    
    enable_stabilizer = False
    save_flag = False

    window_name = "Integrated System: ISP + Stab + Gaze"
    cv2.namedWindow(window_name)

    def mouse_callback(event, x, y, flags, param):
        nonlocal save_flag
        if event == cv2.EVENT_LBUTTONDOWN:
            save_flag = True
    cv2.setMouseCallback(window_name, mouse_callback)

    print("\n🚀 System Started")
    print("---------------------------------------")
    print("【控制指南】")
    print(" [T/G] 調整藍色 (去黃) | [Y/H] 調整紅色")
    print(" [1/2/3] 切換 AWB 演算法")
    print(" [S] 開關防手震")
    print(" [左鍵] 拍照")
    print(" [Q] 離開")
    print("---------------------------------------")

    while True:
        ret, frame = cap.read()
        if not ret: break

        isp_history = []  # 1. 建立一個空清單來存歷史紀錄
        titles = []       # 2. 建立一個清單存標題

        raw_display = frame.copy() # 保留原始圖供對比

        isp_history.append(raw_display.copy())  # 存入原始影像
        titles.append("0. Original Raw")

        # --- STEP 1: ISP 處理 (色彩與光學校正) ---
        isp_frame, gains, blc_dis, barrel_dis, lsc_dis, awb_dis, chroma_dis, ccm_dis = isp.process_frame(frame, 
                                                                                        p_value=p_value_awb,
                                                                                        b_adjust=b_adjust_val,
                                                                                        r_adjust=r_adjust_val,
                                                                                        )
        
        isp_history.extend([blc_dis, barrel_dis, lsc_dis, awb_dis, chroma_dis, ccm_dis])
        titles.extend(["1. BLC", "2. BDC", "3. LSC", "4. AWB", "5. CNR", "6. CCM"])

        # --- STEP 2: 防手震 (Stabilization) ---
        # 對 ISP 後的圖片進行穩像
        if enable_stabilizer:
            final_frame = stabilizer.process(isp_frame)
            stab_status = "ON"
        else:
            final_frame = isp_frame
            stab_status = "OFF"

        # --- STEP 3: Gaze Tracking (眼動追蹤) ---
        # 在穩定且顏色正確的圖片上進行偵測
        # 注意！！dlib(gaze tracking) requirement: numpy==1.26.4; opencv-contrib-python==4.10.0.84(this version supported numpy 1.26)
        gaze_info = ""
        left_pupil, right_pupil = None, None
        
        display_frame = final_frame.copy()

        if gaze is not None:
            gaze.refresh(final_frame) # 使用處理過的圖進行分析
            display_frame = gaze.annotated_frame() # 取得畫上眼睛標記的圖

            if gaze.is_blinking():
                gaze_info = "Blinking"
            elif gaze.is_right():
                gaze_info = "Looking Right"
            elif gaze.is_left():
                gaze_info = "Looking Left"
            elif gaze.is_center():
                gaze_info = "Looking Center"
            
            left_pupil = gaze.pupil_left_coords()
            right_pupil = gaze.pupil_right_coords()

        # --- UI 顯示資訊 ---
        # 1. ISP 資訊
        cv2.putText(display_frame, f"Algo: {algo_name}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(display_frame, f"Gains: R:{gains[2]:.2f} B:{gains[0]:.2f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(display_frame, f"Adj: B*{b_adjust_val:.1f} R*{r_adjust_val:.1f}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # 2. Stabilizer 資訊
        cv2.putText(display_frame, f"Stab: {stab_status}", (20, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if not enable_stabilizer else (0, 255, 0), 2)

        # 3. Gaze 資訊
        if gaze_info:
            cv2.putText(display_frame, gaze_info, (W - 220, 60), cv2.FONT_HERSHEY_DUPLEX, 0.9, (147, 58, 31), 2)
        if left_pupil and right_pupil:
            cv2.putText(display_frame, f"L:{left_pupil} R:{right_pupil}", (W - 250, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # --- 顯示合併畫面 ---
        # 左邊 Raw, 右邊 Final
        combined_view = np.hstack((raw_display, display_frame))
        cv2.imshow(window_name, combined_view)

        # --- 互動控制 ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        # ISP 切換
        elif key == ord('1'):
            p_value_awb = 1
            algo_name = "Grey World"
        elif key == ord('2'):
            p_value_awb = 6
            algo_name = "Shades of Grey"
        elif key == ord('3'):
            p_value_awb = 50
            algo_name = "Max-RGB"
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
            # 重置穩定器狀態以避免跳變
            if enable_stabilizer:
                stabilizer = ZeroLatencyStabilizer(smooth_alpha=0.12, zoom_scale=1.1)

        # 拍照
        if save_flag:
            timestamp = int(time.time())
            filename = os.path.join(RESULT_FOLDER, f"result_{timestamp}.jpg")
            cv2.imwrite(filename, combined_view)
            print(f"📸 [已儲存] {filename}")
            # 直接把當下的 isp_history 傳進去畫圖
            save_separate_steps(isp_history, titles, RESULT_FOLDER, timestamp)

            save_flag = False

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()