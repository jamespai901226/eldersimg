# Demo 範例影像

`demo_app.py` 的範例選單會讀取 `examples.csv`；也可直接把影像拖進上傳框，或放進簡報。

- 全部取自**測試集**（未參與訓練）：H1–H8 為 HAM10000 測試集（皆 65 歲以上），P1–P6 為 PAD-UFES-20 依病人切分的測試集（§10.13）。
- H 系列依 5 seeds 平均預測（未校正機率）挑選，用來展示不同情境；demo 預設開啟溫度校正，結果可能略有差異。P 系列為每類隨機抽樣，未事先確認預測。
- 授權與出處：
  - HAM10000：Tschandl et al., *Scientific Data* 2018，CC BY-NC 4.0（https://doi.org/10.7910/DVN/DBW86T）
  - PAD-UFES-20：Pacheco et al., *Data in Brief* 2020，CC BY 4.0（https://data.mendeley.com/datasets/zr7vgbcyr2/1）
- 研究與教學用途，非醫療診斷。
