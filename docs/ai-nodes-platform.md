# AI Nodes Platform API 适配清单

验收使用体验应用的短期限量 Key 和合成输入。表中「真实通过」表示已验证返回值或归档产物。

| MoneyPrinterTurbo 入口 | 平台 API | 模型或档位 | 验收结果 |
| --- | --- | --- | --- |
| 生成视频文案 | `POST /v1/chat/completions` | `deepseek-flash` | 真实通过，返回完整文案 |
| 生成素材关键词 | `POST /v1/chat/completions` | `deepseek-flash` | 真实通过，应用将响应解析为关键词列表 |
| 从提示词生成图片素材 | v2 异步任务 `media.image_generation.h3.v2` | `minimax-h3-image-text` | 真实通过，按原任务下载并检查了 1024×1024 PNG |
| 从提示词生成视频素材 | v2 异步任务 `media.video_generation.v2` | `minimax-h3-text` | 真实通过，下载并检查了 4.46 秒 H.264 视频，1344×768 |
| 将配音转成字幕 | `POST /api/v2/assets`、`PUT /api/v2/assets/{id}/content`，再提交 `speech.asr.v2` | `local-asr-v2`（SenseVoice） | 真实通过，下载平台生成的分段 SRT 和时间码 |
| 自动配音 | v2 异步任务 `speech.tts.v2` | 默认 `minimax-tts-v2`，支持配置档位和音色 | 本地契约测试通过。体验应用没有可执行 TTS 档位，生产验收发起 0 次推理 |

文本模型由 `GET /v1/models` 列出。异步任务通过 `GET /api/v2/capabilities` 发现应用可执行的档位，经 `POST /api/v2/preflights` 预检、`POST /api/v2/tasks` 幂等提交、`GET /api/v2/tasks/{id}` 查询，再从平台同源资产路径下载和校验产物。

H3 的成片入口为素材排队与生成预留 30 分钟。重跑同一任务时使用已保存的提交收据，可查询原任务。已用本轮平台返回的视频素材在家庭 PC 的隔离容器生成 1920×1080 H.264 成片。

## 启用

在 WebUI 和 API 进程上设置 `AI_NODES_BASE_URL`、`AI_NODES_APP_ID`、`AI_NODES_API_KEY`。Base URL 使用平台 HTTPS origin，无需附加 `/v1`。若自有接入网关要求独立认证头，可设置 `AI_NODES_GATEWAY_AUTHORIZATION`。

在 WebUI 的 LLM 设置中选择 **AI Nodes Platform**，在素材来源中选择 **AI Nodes Platform Image** 或 **AI Nodes Platform Video**。每次素材任务生成一个平台产物，沿用本地视频合成。配音中选择 **AI Nodes Platform TTS** 并填写档位支持的音色 ID，字幕中选择 **AI Nodes Platform ASR**。ASR 使用平台返回的分段时间码。

CLI 素材来源为 `--video-source ai_nodes_image`、`--video-source ai_nodes_video`，配音使用 `--voice-name ai-nodes:<voice-id>`。字幕由 `config.toml` 的 `[app]` 下 `subtitle_provider = "ai_nodes_platform"` 启用。可通过 `AI_NODES_LLM_MODEL`、`AI_NODES_TTS_PROFILE` 和 `AI_NODES_ASR_PROFILE` 覆盖档位。
