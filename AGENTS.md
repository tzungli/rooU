# rooU (rooUpscaler) 專案規範

## GitHub 說明文件與描述語言規範（Traditional Chinese Required）

所有發布或更新至 GitHub 的面向使用者與專案說明內容，**必須一律使用繁體中文（台灣用語）撰寫**，不可使用英文或簡體中文作為主要說明語言：

- **適用範圍**：包含 `README.md`、GitHub Repository 簡介（About description）、GitHub Releases 的更新說明（Release Notes / `--notes` / `--notes-file`）、PR / Commit 描述、版本公告與功能使用說明。
- **例外保留**：程式碼識別字、指令、檔案路徑、crate 名稱、版本號與技術專有名詞（如 `WASAPI`、`DoP`、`DSD64`、`GPUI`、`SSDP`、`UPnP`）可保留原文，其餘標題、架構介紹、功能列表與操作說明皆須使用繁體中文。

## 介面簡潔規範（No Unsolicited UI Explanatory Text）

開發 GPUI 介面時保持版面簡潔，除非使用者明確要求，否則不要在標題、設定區塊或選項下方擅自新增多餘的導讀說明文字。
