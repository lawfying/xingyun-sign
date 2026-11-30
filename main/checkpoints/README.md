# 模型权重目录

本目录**不随仓库分发**（单文件 800MB+，GitHub 直传会被拒），需要自行下载后放到这里。

## 需要放置的文件

| 文件名 | 用途 | 大小 |
| --- | --- | --- |
| `TFNet-CE-CSL-CSLDaily-32.46.pth` | TFNet 手语识别主模型（CSL-Daily，32.46 为词表大小） | 约 839 MB |

放好后目录结构如下：

```
main/checkpoints/
└── TFNet-CE-CSL-CSLDaily-32.46.pth
```

## 下载方式

<!-- 在这里填写你的公开下载地址，例如 GitHub Releases、网盘公开链接、Hugging Face 仓库 -->

- 下载地址：（待补充）
- 校验方式：（待补充，例如 SHA256）

## 说明

- 没有该文件时，前端界面仍可启动，但「手语 → 文本」「文本 → 手语」「手语斩」等功能不可用。
- 本目录除本 README 外的内容都被 `.gitignore` 排除，请勿用 `git add -f` 强行提交。
- 如果需要多人协作分发大文件，建议使用 Git LFS 或 GitHub Releases 附加资源，而不是直接提交到仓库。
