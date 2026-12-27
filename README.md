# 樹莓派安全帽告警

一台樹莓派同時讀取 **USB 攝影機**與**一支執行 phyphox 的手機**。兩組各自寫入 JSONL，由同一個程式比對時間、去重並透過 LINE Messaging API 通知。預設雙來源模式要求兩邊都達標。在樹莓派桌面啟動時會自動顯示相機畫面，也支援無螢幕的 SSH 操作。

> **使用限制**　相機只有工區資訊，無法辨識人員身分。請優先在單人、單工區情境測試。多人同框時，感測器綁定者可能與影像中未戴帽的人不同。告警只供現場複核，不能取代安全管理。請勿鑽孔或改造防護裝備。

## 1. 下載與離線試跑

建議使用 **64 位元 Raspberry Pi OS Bookworm 或 Trixie**，一般 CPython 3.11、3.12 或 3.13，Linux ARM64、glibc ≥ 2.28。相機使用 V4L2。感測器單獨執行或離線示範只需 Python 3.10 以上標準函式庫。用一般帳號執行腳本。

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-tk util-linux
git clone https://github.com/Aeroprimates/helmet-pi-alert.git
cd helmet-pi-alert
./run.sh --demo
./run.sh --check-camera
```

- `--demo` 不需要硬體或 LINE 憑證。它產生 13 筆模擬相機觀測和 210 筆感測器 v2 演算結果，兩次取下相隔不到 30 秒，應只預覽 **1 筆**告警。
- `--check-camera` 會首次建立 `.venv`、從 PyPI 安裝固定版本套件、校驗隨附模型並跑一次 CPU 推論。它不開啟 USB 裝置。即使跳過這一步，啟動實機相機時也會自動準備環境。
- 只有相機視窗需要 `python3-tk`。無桌面的樹莓派可省略這個套件。

## 2. 手機、相機與 LINE

1. **手機**需有加速度計、陀螺儀與氣壓計。安裝 [phyphox](https://phyphox.org/)，將 [安全帽 50 Hz 實驗檔](helmet_sensor_v2/helmet_sensor_50hz.phyphox) 下載至手機並用 phyphox 開啟。手機和樹莓派要在可互通的受信任區網。開啟實驗的「遠端存取」，記下手機顯示的完整網址，包含協定與埠號。避免把手機的遠端控制介面公開到網際網路。
2. **相機**預設為 `/dev/video0`，可用 `ls -l /dev/video* /dev/v4l/by-id/` 查裝置。帳號需能讀取相機。如需加入 video 群組，執行 `sudo usermod -aG video "$USER"` 並重新登入。先關閉其他占用相機的程式。
3. **LINE** 先[建立 Messaging API Channel](https://developers.line.biz/en/docs/messaging-api/getting-started/)。在 [LINE Developers Console](https://developers.line.biz/console/) 取同一頻道的 **Basic settings → Your user ID**（U 加 32 位十六進位）及 **Messaging API → Channel access token**。收件人請先加入官方帳號好友。不要輸入 Channel secret、一般 LINE ID 或已停止服務的 LINE Notify Token。
4. 停止舊版相機告警服務與獨立的 sensor 推播，避免同一事件有兩個發送端。若先前已安裝舊服務且確定改用本程式，可執行 `sudo systemctl disable --now helmet-line-alert.service`。

## 3. 第一次設定與之後啟動

```bash
./run.sh
```

第一次依序填入工區、相機裝置、感測器綁定的工人 ID、phyphox 網址、LINE 收件人 ID 與 Token。LINE 兩個欄位輸入時不顯示字元。設定完成就開始偵測。**以後在同一個 Linux 帳號下執行同一行即可**。可先啟動再接入裝置，連線失敗會自動重試。

每次開啟含感測器的模式，先將裝置取下、平放靜置，在手機按播放，等終端顯示「校正完成」後再模擬戴帽、取下。校正需要約 5 秒有效穩定資料。只把裝置放在桌上不會觸發。手機重開實驗或時鐘倒退時，依提示取下裝置並重新啟動校正。用 Ctrl+C 停止。程式在前景執行，關閉 SSH 可能使它停止。

| 指令 | 用途 | 實際發送 LINE |
| --- | --- | --- |
| `./run.sh` 或 `./run.sh both` | 雙來源同時達標 | 是 |
| `./run.sh camera` | 僅啟動 USB 攝影機 | 是 |
| `./run.sh sensor` | 僅啟動手機感測器 | 是 |
| `./run.sh --dry-run` | 雙來源實機預覽 | 否 |
| `./run.sh camera --dry-run` | 僅用相機測試 | 否 |
| `./run.sh --no-preview` | 雙來源偵測，關閉相機視窗 | 是 |
| `./run.sh sensor --dry-run` | 僅用手機測試 | 否 |
| `./run.sh --setup` | 重新設定並離開，Enter 沿用現有值 | 否 |
| `./run.sh --test-line` | 傳送一則標示為測試的訊息 | 是 |
| `./run.sh camera --demo` 或 `./run.sh sensor --demo` | 單來源模擬 | 否 |

單來源只詢問所需設定，之後切換模式時會補問缺少的欄位。手機 IP 改變時用 `./run.sh sensor --setup`。建議正式啟用前先用 `--dry-run` 確認現場行為，再用 `--test-line` 確認手機收到。LINE API 接受請求不保證收件人已收到或讀取。

### 相機即時視窗

如果已安裝舊版，先按 Ctrl+C 停止程式，再從樹莓派桌面的終端機更新並測試相機。

```bash
cd ~/helmet-pi-alert
git pull --ff-only
sudo apt update
sudo apt install -y python3-tk
./run.sh camera --dry-run
```

實機模式 `camera` 與 `both`（預設）會顯示即時影像。綠框為戴帽、紅框為未戴帽，百分比是模型信心分數。下方顯示拍攝時間與當幀各類數量。視窗使用同一次推論的結果，不儲存影像。若超過 3 秒沒收到畫面，視窗會清空並顯示等待提示，恢復後自動更新。

按 Esc 或視窗的關閉鍵只會關閉畫面，偵測及原有通知模式會繼續執行。請回到終端機按 Ctrl+C 停止程式，再執行 `./run.sh` 啟用雙來源和 LINE 推播。一般 SSH、沒有可用桌面或缺少 Tk 時會提示並繼續無視窗偵測。可加 `--no-preview` 主動停用視窗。

## 4. 怎樣才會發出通知

**手機內部的時間差** 由 [helmet_sensor_v2/config.example.json](helmet_sensor_v2/config.example.json) 的 `max_sensor_skew_s` 控制。加速度計、陀螺儀與氣壓計各自的最新時間戳，最早與最晚可相差 **5 秒（含）**。程式每次啟動時讀取這個檔案。若任一感測器停止更新超過 1.5 秒，仍會依 `stale_after_s` 判定資料過期。`algorithm.max_gap_s` 的連續資料間隔上限也維持 1.5 秒。相機和手機之間的配對時間另計。

| 來源 | 判斷規則 |
| --- | --- |
| 相機 | 附件 INT8 模型，640×640，confidence ≥ 0.25、跨類別 NMS IoU 0.5。單幀有多人未戴帽仍只寫一筆匿名觀測。連續 `not_worn` 跨度至少 3 秒，相鄰間隔最多 2 秒。同時間戳不累加。 |
| 感測器 | 沿用 sensor v2 的姿態解算、垂直濾波與狀態機。須先判定佩戴，再確認取下並輸出 `result.should_notify=true`。靜置、訊號不明或重複的事件 ID 不會新觸發。 |
| 雙來源 | 同一設定工區中，相機已達門檻的最新觀測與感測器確認取下時間相差 **不超過 10 秒**，先後順序不限。重戴、感測器失聯或失去校正時清除待配對的感測事件。不會因裝置離線而自動切成單來源。 |

例如 12:00:01 感測器確認取下，相機在 12:00:02、03、04、05 都看到未戴帽，12:00:05 會產生一則通知。即使相機持續回報一分鐘，也不會每隔 30 秒重發。

- 同段影像只用一次。超過 2 秒沒有未戴帽觀測，下次重新累計。相機沿用原始正例輸出方式，無人或全戴帽時不寫事件。重播中若收到 `worn` 或 `unknown` 會重設計時。
- 每次感測器取下事件只用一次。雙來源需新的相機區段及新的取下事件。另設 **30 秒冷卻**，期間的新告警也會略過，到期不補發。10 秒配對窗與冷卻時間可在 [fusion.py](fusion.py) 調整。
- 同帳號只允許一個站台程序。正式告警用 SQLite 保存排程、收件人與工區的去重紀錄及冷卻時間。重啟不掃舊 JSONL，會接續該收件人的未完成排程。網路錯誤、HTTP 408、429、5xx 最多再試 3 次，延遲 3、10、25 秒，沿用同一 [X-Line-Retry-Key](https://developers.line.biz/en/docs/messaging-api/retrying-api-request/)。超過 15 分鐘不再送。若只想測試，使用 `--dry-run`，它不啟動發送佇列。

## 5. 檔案與重播

設定存在 `~/.config/helmet-pi-alert/config.json`，明文、權限 0600，不在 Git 內。請勿分享或提交此檔。執行資料位於 `~/.local/state/helmet-pi-alert/`。

- `live/` 和 `dry-run/` 各有相應的 `camera.jsonl`、`sensor.jsonl`。每個來源約 16 MiB 輪替，保留 3 份舊檔。只保存事件和判斷欄位，不保存影像、音訊或原始 IMU 波形。紀錄仍含時間與工人 ID，請限制存取。
- `demo/` 是最近一次該來源示範產生的資料。每次示範會替換同名檔。`outbox.sqlite` 是正式發送佇列。
- 標準相機輸入使用 `worker_id, observed_at, zone_id, source, helmet_state` 五欄。感測器讀取 v2 的 `received_at` 與 `result`，不是單純五欄告警。原 v2 未記錄工區、人員時，重播採用指定值。兩份檔案各自按時間排序，時間必須含時區。重播永遠只預覽。

```bash
./run.sh --demo
D="$HOME/.local/state/helmet-pi-alert/demo"
./run.sh both --replay-camera "$D/camera.jsonl" --replay-sensor "$D/sensor.jsonl" --zone ZONE-A --worker W023
./run.sh camera --replay-camera "$D/camera.jsonl"
./run.sh sensor --replay-sensor "$D/sensor.jsonl"
```

## 6. 驗證及授權

```bash
./run.sh --check-camera
.venv/bin/python -m unittest discover -s tests -v
```

測試使用模擬設備和模擬 LINE，不需要憑證。雲端 Linux x86_64 已驗證模型、模擬 phyphox、JSONL、配對與通知排程。已確認 Linux aarch64 的 CPython 3.11、3.12、3.13 有相應套件。Pi 實機仍需驗證供電、USB 擷取、手機取樣、時間同步、推論速率與收訊。若推論相隔經常超過 2 秒，會無法滿足連續觀測門檻。

本版本依 [GNU AGPL-3.0](LICENSE) 發布。影像管線改寫自 EAI helmet 的 demo_pi_v7，模型為 Ultralytics YOLO26n 衍生的 prune_025_int8.onnx，保留上游授權標記並移除訓練路徑。sensor v2 演算法與實驗來源為 Aeroprimates 的 sensor-v2-line 版本 f3672f9，另抽出模擬資料生成器、整合設定及輪詢處理。附帶的推論模型 SHA-256 為 `5d3337c9390395da5e40bb6e299244008eeac0ae885dde3ce21a94fe48e81429`。
