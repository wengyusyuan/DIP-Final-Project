import cv2
import numpy as np
import os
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
        return cv2.LUT(frame, self.lut) #type: ignore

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
            a_clean = cv2.ximgproc.guidedFilter(guide, a, radius, eps, -1) #type: ignore
            b_clean = cv2.ximgproc.guidedFilter(guide, b, radius, eps, -1) #type: ignore
            
            a_boost = a_clean * saturation
            b_boost = b_clean * saturation
            
            lab_clean = cv2.merge([l, a_boost, b_boost])
            result = cv2.cvtColor(lab_clean, cv2.COLOR_Lab2BGR)
            return result
        except:
            return img_linear

    def process_frame(self, frame, p_value=6, b_adjust=1.0, r_adjust=1.0):

        # 1. BLC
        blc_frame = self.blc.process(frame)
        blc_dis = blc_frame.copy()
        
        # 2. Linearize
        img_linear = self._linearize(blc_frame)
        
        # 3. 幾何校正 (Undistort)
        if self.geometry_ready:
            img_linear = cv2.undistort(img_linear, self.mtx, self.dist, None, self.newcameramtx) #type: ignore
            # 是否裁切 ROI 可選，這裡為了對齊 LSC Map 先不裁切，或者 resize
            x, y, w_roi, h_roi = self.roi #type: ignore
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
        curr_corners, status, err = cv2.calcOpticalFlowPyrLK(self.prev_gray, curr_gray, prev_pts, None) # type: ignore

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
            save_img = cv2.normalize(save_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8) #type: ignore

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

import cv2
import numpy as np
import os
import time

# (請保留最上方的 BlackLevelCorrector, AdvancedISP, ZeroLatencyStabilizer 類別定義)
# ... 類別定義區塊 (略) ...

# ==========================================
# 3. 主程式：Final Demo (含滑鼠按鈕版)
# ==========================================
def main():
    # --- 1. 初始化設定 ---
    W, H = 640, 480
    
    # 視窗介面高度定義
    H_INFO = 40   # 資訊條高度
    H_BTN = 60    # 按鈕區高度
    H_TOTAL = H + H_INFO + H_BTN

    cap = cv2.VideoCapture(1) # 若無法開啟請改 0
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0) # 嘗試關閉自動白平衡

    if not cap.isOpened():
        print("❌ 無法開啟攝影機")
        return

    # --- 2. 初始化模組 ---
    isp = AdvancedISP(width=W, height=H)
    stabilizer = ZeroLatencyStabilizer(smooth_alpha=0.12, zoom_scale=1.1)
    gaze = None
    if 'GazeTracking' in globals() and GAZE_AVAILABLE:
        gaze = GazeTracking()

    # --- 3. 狀態變數 ---
    p_value_awb = 6
    algo_name = "Shades of Grey"
    enable_stabilizer = False
    
    # 模式定義 (0: Raw, 1-5: ISP, 6: Final)
    # 為了邏輯順暢，我們重新定義順序：
    # 0: RAW (原始)
    # 1: Barrel (幾何)
    # 2: LSC (光影)
    # 3: AWB (白平衡)
    # 4: CNR (降噪)
    # 5: CCM (色彩)
    # 6: FINAL (最終+延伸)
    current_mode = 6 

    mode_info = {
        0: ("RAW", "Original Input"),
        1: ("Geometry", "Barrel Distortion"),
        2: ("Shading", "Lens Shading (LSC)"),
        3: ("AWB", "Auto White Balance"),
        4: ("CNR", "Chroma Noise Reduction"),
        5: ("CCM", "Color Correction"),
        6: ("FINAL", "Integrated + Extensions")
    }

    # --- 4. 按鈕 UI 設計 ---
    # 定義按鈕列表: (Label, Mode_ID, Color)
    # Mode_ID 為 -1 代表特殊功能 (PREV), -2 代表 (NEXT)
    btn_configs = [
        ("RAW", 0), 
        ("Geometry", 1), 
        ("LSC", 2), 
        ("AWB", 3), 
        ("CNR", 4), 
        ("CCM", 5), 
        ("FINAL", 6)
    ]
    
    # 計算按鈕位置
    total_btns = len(btn_configs) + 2 # +2 是 PREV 和 NEXT
    btn_w = (W * 2) // total_btns
    buttons = [] # 儲存 (x1, y1, x2, y2, label, target_mode)

    # 加入 PREV 按鈕
    buttons.append((0, H + H_INFO, btn_w, H_TOTAL, "< PREV", -1))
    
    # 加入中間的功能按鈕
    for i, (label, mode) in enumerate(btn_configs):
        x1 = (i + 1) * btn_w
        x2 = x1 + btn_w
        buttons.append((x1, H + H_INFO, x2, H_TOTAL, label, mode))
        
    # 加入 NEXT 按鈕
    buttons.append(((total_btns - 1) * btn_w, H + H_INFO, W * 2, H_TOTAL, "NEXT >", -2))

    # --- 5. 滑鼠回呼函式 (控制點擊) ---
    def on_mouse_click(event, x, y, flags, param):
        nonlocal current_mode
        if event == cv2.EVENT_LBUTTONDOWN:
            # 檢查是否點擊在按鈕區
            if y > H + H_INFO:
                for bx1, by1, bx2, by2, label, target_mode in buttons:
                    if bx1 <= x < bx2:
                        if target_mode == -1: # PREV
                            current_mode = (current_mode - 1) % 7
                        elif target_mode == -2: # NEXT
                            current_mode = (current_mode + 1) % 7
                        else:
                            current_mode = target_mode
                        print(f"🖱️ Clicked: {label} -> Mode: {current_mode}")
                        break

    window_name = "DIP Final Project - Group 3"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, H_TOTAL)
    cv2.setMouseCallback(window_name, on_mouse_click)

    prev_time = 0

    print("\n🚀 DEMO System Started (GUI Mode)")
    print("---------------------------------------")
    print("【操作指南】")
    print(" 1. 使用滑鼠點擊下方按鈕切換步驟")
    print(" 2. 鍵盤快速鍵仍有效 (1-6, S, Z/X/C)")
    print("---------------------------------------")

    while True:
        ret, frame = cap.read()
        if not ret: break

        # FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time + 1e-6)
        prev_time = curr_time

        raw_view = frame.copy()

        # --- ISP 處理 ---
        results = isp.process_frame(frame, p_value=p_value_awb)
        final_out, gains, blc_vis, bdc_vis, lsc_vis, awb_vis, cnr_vis, ccm_vis = results

        # --- 決定顯示畫面 ---
        if current_mode == 0:   display_frame = frame.copy() # RAW
        elif current_mode == 1: display_frame = bdc_vis      # Barrel
        elif current_mode == 2: display_frame = lsc_vis      # LSC
        elif current_mode == 3: display_frame = awb_vis      # AWB
        elif current_mode == 4: display_frame = cnr_vis      # CNR
        elif current_mode == 5: display_frame = ccm_vis      # CCM
        elif current_mode == 6: # FINAL
            display_frame = final_out.copy()
            if enable_stabilizer:
                display_frame = stabilizer.process(display_frame)
            if gaze is not None:
                gaze.refresh(display_frame)
                display_frame = gaze.annotated_frame()

        # --- 繪製資訊條 (Info Bar) ---
        info_bar = np.zeros((H_INFO, W * 2, 3), dtype=np.uint8)
        short_name, full_desc = mode_info.get(current_mode, ("UNK", ""))
        
        # 資訊文字
        info_text = f"STEP {current_mode}: {full_desc} | FPS: {fps:.1f}"
        if current_mode == 3 or current_mode == 6:
            info_text += f" | AWB: {algo_name}"
        if current_mode == 6:
            stab_txt = "ON" if enable_stabilizer else "OFF"
            info_text += f" | Stab: {stab_txt}"

        cv2.putText(info_bar, info_text, (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # --- 繪製按鈕區 (Control Bar) ---
        btn_bar = np.zeros((H_BTN, W * 2, 3), dtype=np.uint8)
        btn_bar[:] = (40, 40, 40) # 背景深灰

        for bx1, by1, bx2, by2, label, target_mode in buttons:
            # 判斷是否為當前選中模式
            is_active = False
            if target_mode == current_mode:
                is_active = True
            
            # 按鈕顏色
            if is_active:
                color = (0, 200, 0) # 亮綠色
            elif target_mode < 0: # Prev/Next
                color = (200, 100, 50) # 藍色系
            else:
                color = (100, 100, 100) # 普通灰色

            # 畫按鈕框
            # 注意：這裡的 y 要扣掉 offset (H + H_INFO) 才能畫在 btn_bar 上
            rel_y1, rel_y2 = 2, H_BTN - 2
            rel_x1, rel_x2 = bx1 + 2, bx2 - 2
            
            cv2.rectangle(btn_bar, (rel_x1, rel_y1), (rel_x2, rel_y2), color, -1)
            
            # 畫文字 (置中計算)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            tx = rel_x1 + (rel_x2 - rel_x1 - tw) // 2
            ty = rel_y1 + (rel_y2 - rel_y1 + th) // 2
            
            text_col = (0, 0, 0) if is_active else (255, 255, 255)
            cv2.putText(btn_bar, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_col, 1)

        # --- 畫面 OSD 標籤 ---
        cv2.putText(raw_view, "RAW INPUT", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
        cv2.putText(display_frame, f"MODE: {short_name}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

        # --- 最終拼貼 ---
        # 1. 影像區 (640*2 x 480)
        imgs = np.hstack((raw_view, display_frame))
        # 2. 堆疊資訊條與按鈕
        ui_area = np.vstack((info_bar, btn_bar))
        # 3. 全部堆疊
        final_view = np.vstack((imgs, ui_area))

        cv2.imshow(window_name, final_view)

        # --- 鍵盤控制 (保留作為備用) ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif ord('0') <= key <= ord('6'): current_mode = key - ord('0')
        elif key == ord('z'): p_value_awb = 1; algo_name = "Grey World"
        elif key == ord('x'): p_value_awb = 6; algo_name = "Shades of Grey"
        elif key == ord('c'): p_value_awb = 50; algo_name = "Max-RGB"
        elif key == ord('s'): 
            if current_mode == 6: enable_stabilizer = not enable_stabilizer
            if enable_stabilizer: stabilizer = ZeroLatencyStabilizer(smooth_alpha=0.12)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()