# 紅外線熱影像分析

本專案用於分析袖帶釋放實驗的 ENVI 紅外線影像序列，包含 ROI 選取、影格配準、血管與鄰近皮膚的訊號比較、Thermographic Signal Reconstruction (TSR) 導數分析，以及影片輸出。

## 專案資料

```text
Data/
  temp4envi          # ENVI 影像二進位資料
  temp4envi.hdr      # ENVI 標頭
Output/              # 執行程式後產生的圖表、CSV、影片與中間資料
```

將 `temp4envi` 與 `temp4envi.hdr` 放在 `Data/` 資料夾。程式預期資料為 ENVI BSQ 格式、data type 5（float64）；標頭需包含影像寬高、影格數、byte order 與 header offset 等欄位。大型原始資料與分析輸出已列入 `.gitignore`，不會由 Git 追蹤。

## 環境設定

請先安裝 Python，並在專案根目錄執行以下指令，依 `requirements.txt` 安裝相依套件：

```bash
python -m pip install -r requirements.txt
```

執行分析程式前，請確認專案根目錄下已存在 `Output/` 資料夾；各程式會在其中建立自己的輸出資料夾或檔案。

## 建議分析流程

### 1. 選取 ROI 並分析完整影像序列

```powershell
python select_vessel_rois.py
```

依序選取參考影格、兩個三角標記、疑似血管 ROI，以及鄰近皮膚 ROI。程式會追蹤標記並配準完整序列，計算血管與皮膚 ROI 的平均值及其差值，輸出至 `Output/vessel_roi_analysis/`。

主要輸出包括：

- `selected_rois.png`：檢查參考影格上的選取框。
- `full_sequence_delta_temperature.png`：完整序列訊號差值與標記追蹤分數。
- `aligned_roi_temperature.csv`：各影格 ROI 數值、差值、配準與追蹤資訊。
- `candidate_change_frames.csv`：差值變化較大的候選影格，供後續檢視；不代表自動判定的袖帶釋放時間。
- `selected_rois.npz`、`registration_warps.npy`：儲存選取位置與配準資訊。

若要沿用已儲存的 ROI 選取並重新追蹤：

```powershell
python select_vessel_rois.py --reuse-selection
```

### 2. 執行 TSR 與對比分析

```powershell
python tsr_analysis.py
```

若找到 `Output/vessel_roi_analysis/selected_rois.npz`，程式會沿用其中的 ROI 與參考影格；否則會要求重新選取。程式會顯示完整序列的訊號曲線，接著要求輸入袖帶釋放影格。預設值 `1350` 是估計值，並非自動確認的實驗標記；分析視窗涵蓋輸入影格後的 100 個影格。

程式會進行標記配準、背景漂移校正、動作影格排除、TSR 多項式擬合與導數計算，並比較不同多項式階數和平滑設定下的 ROI 對比。結果輸出至 `Output/tsr_analysis/`，包括配準與訊號圖、`contrast.csv`、`comparison.csv` 及 TSR 數值資料。

### 3. 將影像序列輸出為影片

```powershell
python make_video.py
```

輸出為 `Output/temp4envi.mp4`。影片包含影格編號與固定範圍色條；程式中的 `RELEASE = 1400` 僅用於影片標示，是假設值，使用前請依實驗資料確認或修改。

## 其他程式

- `preview.py`：快速檢視單一影格及固定區域平均訊號。此程式使用硬編碼的檔名和影像尺寸；若本機資料路徑或尺寸不同，執行前需修改程式。

## 注意事項

- ROI 溫度分析使用影像像素值；若資料未經輻射定標，不應直接視為攝氏溫度。
- 標記追蹤失敗或動作過大的影格會被排除或留空。請檢查輸出圖表與 CSV，確認 ROI、配準品質及有效影格。
- 候選變化影格與程式中的袖帶釋放預設值都不是自動實驗判定，應結合原始影片及實驗紀錄確認。
