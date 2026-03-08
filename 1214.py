import cv2
import numpy as np
import os
import time
# 為了簡化，移除 matplotlib/sys 等未直接使用的模組

# ==========================================
# 0. 外部模組引入 & Contrib check (保留，用於ISP)
# ==========================================
# 移除 GazeTracking 相關程式碼

# 檢查是否有 ximgproc (用於導向濾波)
try:
    cv2.ximgproc.guidedFilter 
    GUIDED_FILTER_AVAILABLE = True
except AttributeError:
    print("⚠️ 警告：未安裝 opencv-contrib-python，將跳過導向濾波降噪步驟。")
    GUIDED_FILTER_AVAILABLE = False
    
# ==========================================
# 1. 類別定義：ISP 處理核心 (未修改，保留核心功能)
# ==========================================
# BlackLevelCorrector 類別... (保持不變)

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

# AdvancedISP 類別... (AWB 核心方法 _awb_minkowski 保留，process_frame 需修改以簡化輸出)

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
        # 保持不變
        bgr = np.zeros((3, 3))
        bgr[0,0], bgr[0,1], bgr[0,2] = rgb_ccm[2,2], rgb_ccm[2,1], rgb_ccm[2,0]
        bgr[1,0], bgr[1,1], bgr[1,2] = rgb_ccm[1,2], rgb_ccm[1,1], rgb_ccm[1,0]
        bgr[2,0], bgr[2,1], bgr[2,2] = rgb_ccm[0,2], rgb_ccm[0,1], rgb_ccm[0,0]
        return bgr

    def _load_parameters(self):
        # 保持不變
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
        # 保持不變
        img_float = img_uint8.astype(np.float32) / 255.0
        return cv2.pow(img_float, 2.2)

    def _gamma_correction(self, img_linear):
        # 保持不變
        img_normalized = np.maximum(img_linear, 0)
        img_gamma = np.power(img_normalized, 1.0 / 2.2) 
        img_gamma = img_gamma * 255.0
        img_output = np.clip(img_gamma, 0, 255).astype(np.uint8)
        return img_output


    def _awb_minkowski(self, img_linear, p):
        # 保持不變，這是 AWB 的核心
        B, G, R = cv2.split(img_linear)
        # 這裡計算 Minkowski 範數的 p 次方根作為通道平均亮度
        # 對於 p=1 (Grey World)，即簡單平均
        # 對於 p -> 無窮大 (Max-RGB)，即最大值
        R_mean = np.mean(np.power(R, p)) ** (1.0/p)
        G_mean = np.mean(np.power(G, p)) ** (1.0/p)
        B_mean = np.mean(np.power(B, p)) ** (1.0/p)
        
        eps = 1e-6
        # 以 G 通道作為參考（白光 G/B/R 比例應接近 1:1:1）
        b_gain = (G_mean + eps) / (B_mean + eps)
        g_gain = 1.0
        r_gain = (G_mean + eps) / (R_mean + eps)
        # 限制增益防止過曝或顏色異常
        return np.clip([b_gain, g_gain, r_gain], 0.5, 4.0)

    def _remove_chroma_noise_guided_float(self, img_linear, radius=8, eps=0.03, saturation=1.2):
        # 保持不變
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

    def process_frame(self, frame, p_value=6, b_adjust=1.0, r_adjust=1.0):
        """
        簡化後的 ISP 流程：僅輸出最終圖像，不輸出中間步驟。
        """

        # 1. BLC
        blc_frame = self.blc.process(frame)
        
        # 2. Linearize
        img_linear = self._linearize(blc_frame)
        
        # 3. 幾何校正 (Undistort)
        if self.geometry_ready:
            img_linear = cv2.undistort(img_linear, self.mtx, self.dist, None, self.newcameramtx)
            x, y, w_roi, h_roi = self.roi
            img_linear = img_linear[y:y+h_roi, x:x+w_roi]
            img_linear = cv2.resize(img_linear, (self.width, self.height))

        # 4. LSC
        if self.lsc_map is not None:
            # 必須使用 np.divide 或確保類型為 float
            img_linear = np.divide(img_linear, self.lsc_map, out=img_linear, where=self.lsc_map!=0)

        # 5. AWB (核心步驟)
        gains = self._awb_minkowski(img_linear, p=p_value)
        
        # 手動微調
        gains[0] *= b_adjust
        gains[2] *= r_adjust
        
        img_linear[:, :, 0] *= gains[0] # B
        img_linear[:, :, 1] *= gains[1] # G
        img_linear[:, :, 2] *= gains[2] # R

        # 6. Chroma Noise Reduction
        img_denoised = self._remove_chroma_noise_guided_float(img_linear, radius=8, eps=0.03, saturation=1.2)
        
        # 7. CCM
        img_ccm = cv2.transform(img_denoised, self.ccm_matrix_bgr)
        
        # 8. Gamma -> Output
        final_output = self._gamma_correction(img_ccm)

        return final_output, gains
# 移除 ZeroLatencyStabilizer 類別和 save_separate_steps 函式

# ==========================================
# 2. 主程式：三種 AWB 效果並排顯示
# ==========================================

def main():
    # --- 設定 ---
    W, H = 640, 480
    RESULT_FOLDER = "awb_results_for_report"
    if not os.path.exists(RESULT_FOLDER):
        os.makedirs(RESULT_FOLDER)

    # --- 初始化硬體 ---
    cap = cv2.VideoCapture(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    
    if not cap.isOpened():
        print("❌ 無法開啟攝影機")
        return

    # --- 初始化 ISP 模組 ---
    isp = AdvancedISP(width=W, height=H)

    # --- AWB 演算法參數 ---
    # Grey World (p=1)
    # Shades of Grey (p=6, 原始程式碼預設)
    # Max-RGB (p趨近無窮大，取 p=50 作為近似)
    awb_configs = [
        {'p': 1, 'name': "1. Grey World (p=1)"},
        {'p': 6, 'name': "2. Shades of Grey (p=6)"},
        {'p': 50, 'name': "3. Max-RGB (p=50)"},
    ]

    # --- 狀態變數 (保留手動微調) ---
    b_adjust_val = 1.0 
    r_adjust_val = 1.0 
    
    save_flag = False

    window_name = "AWB Comparison (Left: p=1, Middle: p=6, Right: p=50)"
    cv2.namedWindow(window_name)

    def mouse_callback(event, x, y, flags, param):
        nonlocal save_flag
        if event == cv2.EVENT_LBUTTONDOWN:
            save_flag = True
    cv2.setMouseCallback(window_name, mouse_callback)

    print("\n🚀 AWB Comparison System Started")
    print("---------------------------------------")
    print("【控制指南】")
    print(" [T/G] 調整藍色 (去黃) | [Y/H] 調整紅色 (三者同時生效)")
    print(" [R] 重置手動增益 (1.0, 1.0)")
    print(" [左鍵] 或 [Space] 拍照儲存 (awb_results_for_report)")
    print(" [Q] 離開")
    print("---------------------------------------")

    while True:
        ret, frame = cap.read()
        if not ret: break

        raw_display = frame.copy() 
        processed_frames = []
        
        # --- 迴圈處理三種 AWB 效果 ---
        for config in awb_configs:
            # 處理影像，套用不同的 p 值
            processed_frame, gains = isp.process_frame(
                raw_display, 
                p_value=config['p'], 
                b_adjust=b_adjust_val, 
                r_adjust=r_adjust_val
            )
            
            # 加上標題文字
            cv2.putText(processed_frame, config['name'], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(processed_frame, f"Gains: R:{gains[2]:.2f} B:{gains[0]:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            processed_frames.append(processed_frame)

        # --- 顯示合併畫面 ---
        combined_view = np.hstack(processed_frames) # 水平堆疊
        cv2.imshow(window_name, combined_view)

        # --- 互動控制 ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
            
        # 色溫微調
        elif key == ord('t'): b_adjust_val += 0.1
        elif key == ord('g'): b_adjust_val = max(0.1, b_adjust_val - 0.1)
        elif key == ord('y'): r_adjust_val += 0.1
        elif key == ord('h'): r_adjust_val = max(0.1, r_adjust_val - 0.1)
        elif key == ord('r'):
            b_adjust_val = 1.0
            r_adjust_val = 1.0
            print("🔄 手動增益已重置")
            
        # 拍照 (Space bar)
        elif key == ord(' '):
            save_flag = True

        # 拍照
        if save_flag:
            timestamp = int(time.time())
            filename = os.path.join(RESULT_FOLDER, f"awb_comparison_{timestamp}.jpg")
            cv2.imwrite(filename, combined_view)
            print(f"📸 [已儲存] {filename}")
            save_flag = False

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()