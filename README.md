# 杏云同学 · xingyun-sign

面向听障群体的多模态手语智能沟通 Agent。把「听不见、说不出」这两件事，分别用**手语识别**和**手语合成 + 多语种配音**来处理，让手语使用者和健听者之间可以双向沟通。

核心能力：手语 → 文本、文本 → 手语视频、视频翻译配音、音色克隆、AI 课堂。

> 本项目为学习与研究用途，模型权重与数据集不随仓库分发，需按下方说明自行准备。

---

## 功能一览

| 功能 | 说明 |
| --- | --- |
| 手语 → 文本 | 上传或录制手语视频 → TFNet 逐帧识别 → 大模型整理为通顺中文 |
| 文本 → 手语 | 三阶段混合检索匹配手语视频，全部未命中时用视频拼接兜底 |
| 视频翻译配音 | 手语识别结果直接转多语种语音（中/英/粤/川/日） |
| 音色克隆 | 录一段声音 → GPT-SoVITS 零样本克隆 → 用克隆音色合成配音 |
| AI 课堂 | 对话式教学，回复可生成手语视频，支持语音输入 |
| 手语斩 | 百词斩式背词卡片，看词学动作 / 看手语猜词双向翻转，含错题集与打卡 |
| 实时手部骨架 | 录制时用 MediaPipe 检测手部 21 个关键点并叠加骨架线，仅作预览 |
| 素材库与历史 | 文件夹式素材管理（文本/图片/视频），翻译记录可查可删，数据落库持久化 |

---

## 技术栈

| 层 | 选型 |
| --- | --- |
| 前端 | Vue 3 + Vite，毛玻璃（glassmorphism）界面 |
| 后端接口 | Django（用户、聊天、记录、素材、翻译 API） |
| 推理服务 | Python + Flask / Gradio |
| 手语识别 | TFNet（CSL-Daily 预训练权重） |
| 手部关键点 | MediaPipe |
| 语音合成 | GPT-SoVITS 音色克隆 + 多语种 TTS |
| 语义理解 | DeepSeek API（识别结果润色、检索结果确认、AI 课堂） |
| 存储 | SQLite |

---

## 目录结构

```
csl/
├── main/                     # 主服务：后端 + 前端 + 推理
│   ├── backend/              # Django 工程
│   │   ├── chat/             # AI 课堂对话
│   │   ├── config/           # 工程配置与路由
│   │   ├── models/           # 数据模型
│   │   ├── records/          # 翻译历史
│   │   ├── sign_api/         # 手语翻译接口
│   │   ├── text_to_sign/     # 文本转手语检索与拼接
│   │   └── users/            # 用户相关
│   ├── sign_language/        # Vue 3 + Vite 前端
│   ├── src/                  # 推理入口：app.py（服务）、inference.py（模型）、tfnet/
│   ├── assets/screenshots/   # 界面截图（README 效果预览用）
│   ├── checkpoints/          # 模型权重目录（需自行下载，见目录内 README）
│   ├── data/                 # 手语视频数据集目录（需自行准备，见目录内 README）
│   ├── requirements.txt
│   ├── .env.example          # 环境变量模板
│   ├── DEPLOY.md             # 部署说明
│   └── TECHNICAL.md          # 技术细节
└── voice_clone_server/       # GPT-SoVITS 音色克隆服务
```

---

## 快速开始

### 环境要求

- Python 3.12
- CUDA 12+（GPU 加速，强烈推荐；CPU 也能运行，但识别很慢）
- Node.js ≥ 18
- Windows / Linux

### 1. 克隆仓库

```bash
git clone https://github.com/lawfying/xingyun-sign.git
cd xingyun-sign
```

### 2. 准备模型与数据

仓库不包含大文件，请按以下两个目录里的说明自行放置：

- [`main/checkpoints/README.md`](main/checkpoints/README.md) —— 手语识别模型权重
- [`main/data/README.md`](main/data/README.md) —— CSL-Daily 手语数据集

没有模型和数据时，前端界面可以正常启动，但手语识别、文本转手语、手语斩等功能不可用。

### 3. 启动后端

```bash
cd main
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS
pip install -r requirements.txt

copy .env.example .env        # Windows
# cp .env.example .env        # Linux / macOS
# 然后编辑 .env，填入自己的 DeepSeek API Key

cd backend
python manage.py migrate
python manage.py runserver
```

### 4. 启动推理服务

```bash
cd main/src
python app.py
```

### 5. 启动前端

```bash
cd main/sign_language
npm install
npm run dev
```

浏览器打开终端输出的地址即可。

### 6. （可选）音色克隆服务

```bash
cd voice_clone_server
# 依赖与权重见该目录下 GPT-SoVITS 的官方说明
```

---

## 环境变量

复制 `main/.env.example` 为 `main/.env`，按需填写：

| 变量 | 是否必填 | 用途 |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | 必填 | 识别结果润色、检索语义确认、AI 课堂 |

`.env` 已被 `.gitignore` 排除，不会进入版本库。**请勿把自己的密钥提交到仓库。**

---

## 效果预览

界面截图放在 `main/assets/screenshots/`，在下方补充图片即可：

```
![手语转文本](main/assets/screenshots/sign2text.png)
![AI 课堂](main/assets/screenshots/classroom.png)
```

---

## 常见问题

**启动报 CUDA / torch 版本不匹配**
按 `requirements.txt` 里指定的 CUDA 版本重装 torch，不要直接 `pip install torch`。

**识别结果为空或非常慢**
大概率是没放模型权重，或当前跑在 CPU 上。确认 `main/checkpoints/` 下有 `.pth` 文件，并检查日志里是否成功加载到 GPU。

**文本转手语一直走拼接兜底**
说明数据集里没有语义相近的完整句，属于预期行为；补充数据集后命中率会上升。

**前端页面空白**
先确认 `main/src/app.py` 已启动，再检查前端请求的后端端口是否一致。

---

## 说明

- 模型权重与数据集体积较大，不入库，通过外部链接分发。
- 仓库内所有密钥均通过环境变量注入，不明文提交。
