# AI Nodes Platform API 适配清单

初次验收使用体验应用的 Key 和合成输入。家庭 Kubernetes 的 WebUI 和 API 现用 `moneyprinterturbo` 专用应用。表中记录实际生成、归档复验或接口预检的结果。

| MoneyPrinterTurbo 入口 | 平台 API | 模型或档位 | 验收结果 |
| --- | --- | --- | --- |
| 生成视频文案 | `POST /v1/chat/completions` | `deepseek-flash` | 家庭部署的 `POST /api/v1/scripts` 真实生成，返回 117 字中文旁白 |
| 生成素材关键词 | `POST /v1/chat/completions` | `deepseek-flash` | 真实通过，应用将响应解析为关键词列表 |
| 从提示词生成图片素材 | v2 异步任务 `media.image_generation.h3.v2` | `minimax-h3-image-text` | 家庭部署下载并完整解码原任务的 1024×1024 PNG |
| 按旁白生成并拼接 H3 视频素材 | v2 异步任务 `media.video_generation.v2` | `minimax-h3-keyframes-r3`、`minimax-h3-text` | 按实际旁白时长分镜，支持原生横屏、竖屏和方形画幅 |
| 将配音转成字幕 | `POST /api/v2/assets`、`PUT /api/v2/assets/{id}/content`，再提交 `speech.asr.v2` | `local-asr-v2`（SenseVoice） | 家庭部署下载并校验原任务的识别 JSON、文本及分段 SRT |
| 自动配音 | v2 异步任务 `speech.tts.v2` | `sherpa-melo-zh-v2`，固定中文音色 `melo-zh-cn-v1` | 家庭部署 `POST /api/v1/audio` 真实合成。平台归档 WAV，MoneyPrinterTurbo 输出 4.31 秒、44.1 kHz 单声道 MP3 |
| 自动配音 | `POST /v1/audio/speech` | MiniMax `uca-minimax-speech-v2-canary`，共 10 种普通话及英文预设 | 家庭专用应用逐个实际合成，归档 MP3 完整解码且均有声 |

文本模型由 `GET /v1/models` 列出。异步任务通过 `GET /api/v2/capabilities` 发现应用可执行的档位，经 `POST /api/v2/preflights` 预检、`POST /api/v2/tasks` 幂等提交、`GET /api/v2/tasks/{id}` 查询，再从平台同源资产路径下载和校验产物。

MiniMax 同步配音走 `POST /v1/audio/speech`，产物使用平台的应用级归档资产。`GET /v1/models` 授权列表出现 `uca-minimax-speech-v2-canary` 后，MoneyPrinterTurbo 才显示该模型。

## 平台 v2 扩展能力

体验应用的目录确认以下档位均可执行。参考图生图使用 `media.image_generation.h3.v2`，首帧和首尾帧使用 `media.video_generation.v2`，参考视频使用 `media.video_reference_generation.v2`，超分和对口型分别使用 `media.super_resolution.v2` 和 `media.lipsync.v2`。

| 能力 | 档位 | 合成测试输入 | 当前验收 |
| --- | --- | --- | --- |
| H3 参考图生图 | `minimax-h3-image-edit` | 参考图、提示词 | 真实生成并解码 1024×1024 PNG，输出像素与参考图不同 |
| H3 首帧生视频 | `minimax-h3-first-frame` | 首帧、提示词 | 真实生成并解码 4.46 秒带声 H.264 MP4，1344×768 |
| H3 首尾帧生视频 | `minimax-h3-keyframes-r3` | 首帧、尾帧、提示词 | 真实生成并解码 4.46 秒带声 H.264 MP4，1344×768 |
| H3 参考视频生成 | `minimax-h3-ref2va` | 参考视频、提示词 | 真实生成并解码 4.46 秒带声 H.264 MP4，1344×768 |
| 图片超分 | `image-1080p` | 640×360 合成图 | 首次排队超时。恢复后真实生成并解码 1920×1080 PNG |
| 视频超分 | `video-1080p-base` | 640×360 合成短视频 | 真实生成并解码 3.01 秒 1920×1080 H.264/AAC MP4 |
| Ditto 对口型 | `ditto-v1` | 合成人像、语音 | 真实生成并解码 3.24 秒 H.264/AAC MP4 |
| MuseTalk 对口型 | `musetalk-v1` | 合成人像、语音 | 真实生成并解码 3.22 秒 H.264/AAC MP4 |

## 平台旧版 API 兼容性

下列平台 v1 能力均以合成输入通过了 schema 读取、`POST /api/tasks/preflight` 和真实推理。产物均通过归档下载、SHA-256 校验和完整解码。MoneyPrinterTurbo 的异步媒体接入使用平台 v2。

| 能力 | 测试输入 | 实际产物 |
| --- | --- | --- |
| Qwen 文生图 `media.image_generation.v1` | 提示词 | 512×512 PNG |
| Qwen 图像编辑 `media.image_edit.v1` | 合成参考图、提示词 | 512×512 PNG，像素与参考图不同 |
| 超分 `media.super_resolution.v1` | 合成图或短视频、1080p 目标 | 1920×1080 PNG，以及 2 秒、30 fps 的 1920×1080 H.264 MP4 |
| Wan Animate `media.character_animation.v1` | 单人全身参考图、全身驱动视频 | 512×512 H.264 MP4，30 fps、17 帧。首个半身样本返回 `PERSON_COUNT_UNSUPPORTED` |
| Wan VACE `media.video_edit.v1` | 合成人像、Canny 控制视频、提示词 | 512×512 H.264 MP4，16 fps、17 帧 |

## MoneyPrinterTurbo 视频模型

在素材来源选择 **AI Nodes Platform Video**，然后选择视频生成模型。下拉框从当前应用的可执行档位读取可用模型。

| 模型 | 画幅 | 素材生成 |
| --- | --- | --- |
| MiniMax H3 FP8（默认） | 16:9、9:16、1:1 | 按分镜选择文生视频或首帧引导，每段请求 4 或 5 秒 |
| HyperFlow H3 | 16:9 | 纯文生视频，每段固定请求 5 秒和 8 步推理 |
| HyperFlow H3 Flash | 16:9 | 纯文生视频，每段固定请求 5 秒，采用平台默认 6 步推理 |

CLI 用 `--video-source ai_nodes_video --ai-nodes-video-model hyperflow-h3-flash --video-aspect 16:9` 选择 Flash。`POST /api/v1/videos` 可传 `video_source: "ai_nodes_video"`、`ai_nodes_video_model: "hyperflow-h3-flash"` 和 `video_aspect: "16:9"`。通用模型 ID 为 `minimax-h3`、`hyperflow-h3`、`hyperflow-h3-flash`，历史任务及省略字段的请求默认 `minimax-h3`。任务保存所选模型，续跑时更换模型需要新任务 ID。

## MoneyPrinterTurbo 素材处理

视频以旁白为时间轴。有字幕时优先参考字幕时点，无字幕时按稿件内容估算对应时间。分镜沿整条叙事设计镜别、动作、光线和统一的画面风格，每段在 30 fps 时间轴上裁切到对应的旁白区间。HyperFlow 通过每镜提示词复述主体和场景特征维持连贯。MiniMax H3 FP8 的参考帧处理如下。

| 镜头关系 | 参考处理 |
| --- | --- |
| 同一机位和动作延续 | 把上一段实际播放的尾帧交给下一段，维持运动方向、视线和构图 |
| 同一主体换机位、换景别或再登场 | 以最初建立该主体的画面为参考，通过图像编辑重新构图。切在动作上时，再用上一段实际尾帧参考姿态和方向 |
| 同场反打、反应或切到新主体 | 用指定的同场镜头保留布景、光线和视线轴，为新主体建立独立构图 |
| 独立场景切换 | 横屏由文字直接生成。竖屏和方形先从文字生成独立首帧，再按原生画幅生成视频 |

H3 的视频时序由分镜计划决定，场景之间按计划切换，成片使用 MoneyPrinterTurbo 的旁白、字幕和配乐。每个视频片段和每张新关键帧各占一次平台模型调用，且每段最多等待 30 分钟后返回可查询的原任务信息。分镜、首帧资产 ID、提交收据和已验证成片素材保存在任务目录的 `ai-nodes-h3/`。使用相同任务 ID 重跑时，已完成的素材可复用。平台明确拒绝的限额请求可在有额度后用同一个幂等键重新预检和提交。

`app.services.ai_nodes_tasks.generate_image` 支持传入已上传的参考图资产 ID 和 `minimax-h3-image-edit` 档位。`generate_video` 可传入首帧资产 ID。通过 `minimax-h3-keyframes-r3` 还能指定画幅和 seed。

## 启用

在 WebUI 和 API 进程上设置 `AI_NODES_BASE_URL`、`AI_NODES_APP_ID`、`AI_NODES_API_KEY`。Base URL 使用平台 HTTPS origin，无需附加 `/v1`。若自有接入网关要求独立认证头，可设置 `AI_NODES_GATEWAY_AUTHORIZATION`。

在 WebUI 的 LLM 设置中选择 **AI Nodes Platform**，在素材来源中选择 **AI Nodes Platform Image** 或 **AI Nodes Platform Video**。字幕选择 **AI Nodes Platform ASR**，使用平台返回的分段时间码。

### 配音模型和音色

在「音频设置」选「自动配音」→「AI Nodes Platform 配音」，再选择「配音模型」和音色。模型列表取自应用可执行的 `speech.tts.v2` 档位及获授权的 MiniMax 同步模型。音色随模型切换，短句试听、完整试听和视频任务使用同一个选择。

- **Sherpa MeloTTS** 使用固定普通话音色 `melo-zh-cn-v1`，长稿按 240 字分段。
- **MiniMax TTS** 提供普通话和英文预设。短试听使用所选预设的语言，完整试听按原文合成。可直接输入该模型支持的音色 ID。长稿按每段最多 1,500 字合成。任务收据记录平台调用和音频资产，重试下载时复用已归档的音频。

| 语言 | MiniMax 预设 | 音色 ID |
| --- | --- | --- |
| 普通话 | 青涩青年 | `male-qn-qingse` |
| 普通话 | 成熟女声 | `female-chengshu` |
| 普通话 | 精英青年 | `male-qn-jingying` |
| 普通话 | 霸道青年 | `male-qn-badao` |
| 普通话 | 青年大学生 | `male-qn-daxuesheng` |
| 普通话 | 少女 | `female-shaonv` |
| 普通话 | 御姐 | `female-yujie` |
| 普通话 | 甜美女声 | `female-tianmei` |
| 英文 | 英文旁白 | `English_expressive_narrator` |
| 英文 | 英文温柔男声 | `English_Gentle-voiced_man` |

`POST /api/v1/audio`、`/api/v1/videos`、`/api/v1/subtitle` 的 `voice_name` 和 CLI 的 `--voice-name` 接收同一格式：`ai-nodes:<模型或档位 ID>:<音色 ID>`。例如 `--voice-name ai-nodes:uca-minimax-speech-v2-canary:female-chengshu`。旧值 `ai-nodes:melo-zh-cn-v1` 继续使用环境变量 `AI_NODES_TTS_PROFILE` 指定的默认档位。

CLI 素材来源为 `--video-source ai_nodes_image`、`--video-source ai_nodes_video`。字幕由 `config.toml` 的 `[app]` 下 `subtitle_provider = "ai_nodes_platform"` 启用。可通过 `AI_NODES_LLM_MODEL` 和 `AI_NODES_ASR_PROFILE` 覆盖文案模型和字幕档位。
