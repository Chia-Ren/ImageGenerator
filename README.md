# 🖼️ ImageGenerator – Stable Diffusion Streamlit Web App

ImageGenerator 是一個基於 **Stable Diffusion** 的互動式圖像生成 Web 應用，使用 **Streamlit** 作為前端框架，並部署於 **HuggingFace Spaces** 平台。使用者可直接透過瀏覽器輸入文字提示（Prompt），即時生成高品質、寫實風格的圖像，無需自行架設或維護複雜的深度學習環境，大幅降低生成式 AI 的使用門檻。

在模型層面，本專案採用 HuggingFace 官方的 `diffusers` 套件，並搭配熱門的寫實風格模型（如 MajicMIX 系列），透過 UniPC Multistep Scheduler 提升生成過程的穩定度與整體畫面品質。系統支援多項可調整參數，包括影像解析度（Height / Width）、推理步數（Inference Steps）、生成張數、隨機種子（Random Seed），以及 Positive / Negative Prompt 設定，使使用者能夠針對不同創作需求進行細緻控制，兼顧實驗彈性與創作自由度。

在工程設計方面，本專案特別針對 **HuggingFace Spaces（Streamlit SDK）** 的執行環境進行最佳化，包含 GPU / CPU 自動判斷、FP16 記憶體使用優化，以及符合 Spaces 最新啟動規範的 `streamlit_app.py` 作為應用程式入口檔案，搭配 `requirements.txt` 進行套件依賴管理，確保專案能穩定建置與順利啟動。透過 Git 版本控管，開發者可同時維護 GitHub 原始碼與 HuggingFace Space 部署版本，方便後續功能擴充與持續整合。

整體而言，ImageGenerator 不僅是一個可實際操作的 AI 圖像生成工具，也是一個示範如何整合深度學習模型、Streamlit Web 介面與 HuggingFace Spaces 平台的完整範例。無論是對生成式 AI、模型推論部署，或是 AI Web 應用開發有興趣的使用者，都可以透過本專案快速理解從模型到線上展示的完整流程，並作為後續延伸與客製化開發的基礎。
