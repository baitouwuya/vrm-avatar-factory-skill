<h1 align="center">VRM Avatar Factory</h1>

<p align="center">
  <strong>面向 AI Coding Agent 的渐进式 VRM 1.0 虚拟形象生产技能与交互式工程手册</strong>
</p>

<p align="center">
  <strong>简体中文</strong> · <a href="./README.en.md">English</a> · <a href="./README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="https://vrm.dev/en/"><img src="https://img.shields.io/badge/Standard-VRM%201.0-6366f1?style=flat-square" alt="VRM 1.0" height="20" /></a>
  <a href="https://www.blender.org/"><img src="https://img.shields.io/badge/Blender-5.0%2B-f97316?style=flat-square" alt="Blender 5.0+" height="20" /></a>
  <a href="./skills/vrm-avatar-factory/scripts/apply_cel_shader.py"><img src="https://img.shields.io/badge/LookDev-MToon%201.0%20Cel-ec4899?style=flat-square" alt="MToon 1.0 Cel" height="20" /></a>
  <a href="https://baitouwuya.github.io/vrm-avatar-factory-skill/"><img src="https://img.shields.io/badge/Docs-Interactive%20Playbook-10b981?style=flat-square" alt="Interactive Playbook" height="20" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-3b82f6?style=flat-square" alt="Apache-2.0" height="20" /></a>
</p>

<p align="center">
  <a href="https://baitouwuya.github.io/vrm-avatar-factory-skill/showcase.html" title="点击观看 40 秒 720p/30fps 完整高清视频">
    <img src="./docs/media/showcase-montage-preview.webp" alt="VRM Avatar Factory 9-Avatar Showcase Montage Preview" width="840" />
  </a>
</p>

<p align="center">
  <sub>
    <strong>实机成果展示</strong>：9 位不同体型与服装复杂度的 VRM 1.0 角色（高挑赛博兔、Q 版迷你猫娘、卫衣短裤、开衩长风衣、及地长裙女仆/礼服、LED 面罩兔）——统一 MToon 1.0 三渲二、V5 长裙防穿模物理、裙底烤黑贴图自动净化、Warudo 实机动态表情与九宫格同屏旋跳收尾。<br />
    ▶ <a href="https://baitouwuya.github.io/vrm-avatar-factory-skill/showcase.html"><b>在线播放完整 40s 视频（HTML5 播放器）</b></a> ·
    <a href="./docs/media/showcase-montage.mp4"><b>直接打开 / 下载 MP4（3.5 MB）</b></a> ·
    <a href="https://baitouwuya.github.io/vrm-avatar-factory-skill/"><b>打开交互式工程手册</b></a>
  </sub>
</p>

<details>
<summary>📸 展开查看 9 位实测角色 3×3 静态总览图</summary>
<p align="center">
  <img src="./docs/media/showcase-lineup-3x3.jpg" alt="9-Avatar Lineup Contact Sheet" width="880" />
</p>
</details>

---

## 环境依赖与平台支持

| 软件 / 依赖 | 对应阶段 | 获取与安装方式 | 支持设备 |
| --- | --- | --- | --- |
| **Blender (4.2+ / 5.x)** | Stage 0C / 2 / 3（必选） | **自行下载**（不自动下载）：[Steam](https://store.steampowered.com/app/365670/)（推荐） / [官网](https://www.blender.org/download/) | Windows · macOS · Linux |
| **VRoid Studio** | Stage 0B 全新捏人（**可选**；已有 VRM 换装不需要） | **自行下载**（不自动下载）：[Steam](https://store.steampowered.com/app/1486350/)（推荐） / [官网](https://vroid.com/studio) | Windows · macOS |
| **Warudo** | Stage 4 实机展示录制（可选） | **自行下载**（不自动下载）：[Steam](https://store.steampowered.com/app/2079120/) / [官网](https://warudo.app/) | **仅 Windows**（无 macOS 版） |
| **VRM Add-on for Blender** | Stage 0C / 2 / 3（必选） | `--bootstrap` **静默安装**（Blender 就绪后） / [官方扩展](https://extensions.blender.org/add-ons/vrm/) | Windows · macOS · Linux |
| **Python 3.11+ (`Pillow` / `NumPy`)** | 全流程编排与审计（必选） | 依赖包支持 `--bootstrap` **静默安装**（`pip`） / [Python 官网](https://www.python.org/downloads/) | Windows · macOS · Linux |
| **Node.js 20+ & `tripo-cli`** | Stage 0A / 1A / 1B（必选） | `--bootstrap` **静默安装**（需自行配置 [Tripo API Key](https://platform.tripo3d.ai/api-keys)） | Windows · macOS · Linux |
| **`vrm-ctl`** | Stage 0B VRoid 自动化（**可选**；已有 VRM 换装不需要） | `--bootstrap` **静默安装**（拉取预编译 Release 并校验 SHA-256，无需 Rust） / [Releases](https://github.com/baitouwuya/vrm-ctl/releases) | Windows · macOS |
| **FFmpeg + `ffprobe`** | Stage 4 视频编码与校验（可选） | `--bootstrap` **静默安装**（`winget` / `brew`） / [官网](https://ffmpeg.org/download.html) | Windows · macOS · Linux |

> [!IMPORTANT]
> **上手提示**：**Blender、VRoid Studio、Warudo** 体积较大且官网直连较慢，首次引导脚本**不会自动下载**，仅自动弹出 Steam 商店跳转供你自行安装。此外，由于 **Warudo 无 macOS 版本**，macOS 无法运行 Stage 4 实机录屏（无法完成全流程），但 **Stage 0–3 导出可直接使用的 VRM 1.0 模型**仍可独立运行；完整端到端体验推荐使用 **Windows 10/11**。

---

## 这是什么？

`vrm-avatar-factory` 是一套专为 AI 编程助手（Antigravity、Claude Code、Codex、Cursor 等）设计的**渐进式披露（Progressive-Disclosure）生产技能**：将 2D 角色立绘（二次元 / 风格化 / Q 版 Chibi）或已有 VRM 素体，端到端转化为**可直接上线 Warudo / Unity / VSeeFace 的生产级 VRM 1.0 模型**。

整条流水线打通了 **VRoid 素体塑形 → Tripo 模块化生成 → Blender 精准贴合与权重蒙皮 → V5 SpringBone 物理 → MToon 1.0 三渲二与裙底贴图清洗 → 独立重导入硬门禁 QA → Warudo 实机展示录制**，并把反复踩坑验证过的几何、物理与渲染不变量沉淀为确定性脚本和按需加载的深度文档。

---

## 核心能力亮点

- **全服装形态自适应蒙皮与物理**
  - **紧身短裤 / 裤装**：按左右独立骨盆 BVH 径向投影，消除 75° 前倾臀部压扁与短裤背面皮肤穿模；彻底隔离关裙路由。
  - **开衩长风衣 / 披风**：独立风衣下摆隔离路由，避免腿骨权重污染衣摆。
  - **及地长裙（V5 长裙物理）**：`skirt_physics.py` 强制 `center = humanoid.hips` 防止空中旋跳倒扣缠绕，双侧大腿 + 小腿胶囊在真实膝盖处无缝衔接并前倾偏置，按所有控制关节与末端模拟点严格限制半径上限（默认保留 `6 mm` 零静止穿透余量），搭配 `FRONT 1.00 / SIDE 0.72 / BACK 0.30` 幂等垂坠扇区权重。
- **无损后处理 LookDev（全部支持字节级幂等重跑）**
  - **三渲二风格化（`apply_cel_shader.py`）**：直接改写 GLB JSON 保留原始 BIN 字节，自动保护眼/眉/睫毛/口腔/隐藏体表与透明通道，支持薄白裙描边柔化消除细碎黑线。
  - **裙底烤黑贴图自动清洗（`underskirt_leg_textures.py`）**：按 3D 腿骨管精确光栅化 UV，保护共享图集上的其他网格、白丝袜/靴口边界与 Alpha，在线性色彩空间匹配脸部肤色并外扩 6 px 防缝隙黑边。
- **零妥协 Fresh-Import 独立 QA 门禁（`stage3_qa.py`）**
  - 每次修改导出必须用**全新 Blender 场景重导入最终 VRM** 验算，输出影棚多视角图与 3 套高对比度缺陷放大诊断板。
  - 硬拦截缺失腿段、裙腿粘连桥、裙腰腿部权重串扰、高抬腿拉伸、缺失 `hips` center、序列化胶囊/末端穿透与声明裸腿区域的烤黑残留；发布必须同时满足对应 `vrm_sha256` 的 `qa_complete: true` 与 `passed: true`。
- **单角色 Warudo 实机录制（Stage 4）**
  - 支持 **双机位物理检验录制**（`stage4_warudo_showcase.py`）与 **居中宽阔舞台单机位录制**（`stage4_center_stage.py`，1920×1080 / 30 fps，真实变换身高自适应构图、预乘 Alpha 透明合成、动态接触阴影与地面微倒影、自动适配 VRoid 7 套表情与 LED 面罩表情）。

---

## 快速安装

### 方式一：通用 Skills CLI（推荐）

```bash
npx skills add baitouwuya/vrm-avatar-factory-skill
```

### 方式二：手动安装（Antigravity / Claude Code / Codex / Cursor）

克隆仓库并将 `skills/vrm-avatar-factory/` 复制（或软链接）到对应客户端的技能目录：

| 客户端 | 推荐安装路径 |
| --- | --- |
| **Antigravity** | `<workspace>/.agents/skills/vrm-avatar-factory` 或 `~/.gemini/config/skills/vrm-avatar-factory` |
| **Claude Code** | `~/.claude/skills/vrm-avatar-factory` |
| **Codex** | `~/.codex/skills/vrm-avatar-factory` |
| **Cursor** | `.cursor/skills/vrm-avatar-factory` |

### 首次运行环境探测与一键补齐（执行一次即可）

```bash
# 仅只读体检（默认 reoutfit 换装路线，无需 VRoid / vrm-ctl；全新捏人请加 --route full_new，需录屏加 --with-stage4）
python skills/vrm-avatar-factory/scripts/env_check.py

# 一键引导：静默安装可自动装的依赖，并为对应路线需要的桌面客户端弹出 Steam 商店跳转
python skills/vrm-avatar-factory/scripts/env_check.py --route reoutfit --bootstrap   # 已有 VRM 换装（跳过 VRoid / vrm-ctl）
python skills/vrm-avatar-factory/scripts/env_check.py --route full_new --bootstrap   # 从 2D 立绘全新捏人
```

脚本会自动探测本机 Python（Pillow/NumPy 及可选 Stage 4 录屏包）、Blender 及 VRM Add-on、VRoid Studio、`vrm-ctl`/`vroid-ctl`、Node.js、`tripo-cli`（含鉴权状态）、FFmpeg/`ffprobe` 与 Warudo（支持自动扫描 Steam 多盘库），并写入已 gitignore 的 `skills/vrm-avatar-factory/config/env.json`。加入 `--bootstrap` 后，支持静默安装的组件（Pillow/NumPy、Blender 就绪后的 VRM Add-on、Node.js、`tripo-cli`、FFmpeg 等）会直接后台安装，Blender、VRoid Studio 与 Warudo 绝不自动下载，仅为你弹出 Steam 商店/网页入口。完整说明见 [04-external-tools-setup.md](./skills/vrm-avatar-factory/references/04-external-tools-setup.md)。

---

## 阶段流程与核心脚本一览

| 阶段 / 脚本 | 职责与核心能力 |
| --- | --- |
| **入口路由** · [`SKILL.md`](./skills/vrm-avatar-factory/SKILL.md) | Agent 首读路由卡：明确 Stage 0–4 顺序、硬性不变量与按症状加载深潜文档规则。 |
| **Stage 0** · `stage0_vroid_base.py` / `stage0_tpose_ref.py` / `stage0_audit_base.py` | VRoid 素体塑形、标准 T-Pose 参考图渲染与素体审计。 |
| **Stage 1** · `stage1_tripo_gen.py` / `stage1_mesh_review.py` | Tripo 模块化服装/发型/配饰生成与多角度网格审核。 |
| **Stage 2** · `stage2_fit_rig_vrm.py` + `vrm_glb.py` + `skirt_physics.py` | Blender 贴合、裙/腿/短裤/风衣分流蒙皮、骨架归一化、V5 长裙物理求解、可选后处理，输出带 `vrm_sha256` 的 `stage2_report.json`。 |
| **LookDev** · `apply_cel_shader.py` / `underskirt_leg_textures.py` | 可通过 `spec.json` 的 `lookdev.cel_shader` 与 `lookdev.clean_underskirt_legs` 自动接入，也可作为独立 CLI 幂等运行。 |
| **Stage 3** · `stage3_qa.py` + `qa_high_contrast.py` | Fresh-Import 重导入审计、15 步高抬腿与压力姿态检测、序列化物理与贴图审计、高对比度缺陷放大诊断板。 |
| **Stage 4** · `stage4_warudo_showcase.py` / `stage4_center_stage.py` | 双机位物理录制或 1920×1080 居中开阔舞台录制（`--scene-only` 预览 JSON，`--install` 部署，`--out-mp4` 实录）。 |

完整命令行参数与配置配方请参阅 [01-stage-playbook.md](./skills/vrm-avatar-factory/references/01-stage-playbook.md) 与 [03-recipes-and-specs.md](./skills/vrm-avatar-factory/references/03-recipes-and-specs.md)。

---

## 交互式离线工程手册

本仓库内置单文件交互式手册 [`docs/index.html`](./docs/index.html)，包含 Distill 风格工程参考、11 节点并发拓扑图、全套文档阅读包、可视化案例，以及**100% 离线一键下载完整 Skill 安装包（`vrm-avatar-factory-skill.zip`，含全部 39 个规范文件，解压即用）**：

- **本地离线查看**：直接用浏览器双击打开 [`docs/index.html`](./docs/index.html)（零网络、零本地服务依赖）。
- **在线访问**：通过 GitHub Pages 访问 [https://baitouwuya.github.io/vrm-avatar-factory-skill/](https://baitouwuya.github.io/vrm-avatar-factory-skill/)。
- **同步刷新载荷**：修改 `skills/vrm-avatar-factory/` 下任意规范文档或脚本后，运行以下命令即可重新打包嵌入并校验一致性：

```bash
python docs/refresh_index_payload.py
python docs/refresh_index_payload.py --check
```

---

## 仓库结构（渐进式披露设计）

```text
vrm-avatar-factory-skill/
├── README.md                                  # 中文主页（当前文件）
├── README.en.md                               # English README
├── README.ja.md                               # 日本語 README
├── docs/
│   ├── index.html                             # 单文件交互式离线手册（内嵌 39 文件 / 20 脚本）
│   ├── showcase.html                          # 9 角色混剪蒙太奇 HTML5 播放页
│   ├── media/                                 # 预览动图（WebP）、720p MP4 与 3×3 阵容图
│   ├── refresh_index_payload.py               # 零依赖站点内嵌载荷同步器
│   └── .nojekyll                              # GitHub Pages 静态直出标记
└── skills/
    └── vrm-avatar-factory/
        ├── SKILL.md                           # [Level 1] 路由入口与核心不变量
        ├── config/                            # 体型预设与 Warudo 动作目录（env.json 已忽略）
        ├── templates/                         # env.example.json & character_spec.example.json
        ├── assets/backdrops/                  # 默认暮光天台开阔舞台背景
        ├── scripts/                           # Stage 0–4、共享 GLB/物理/三渲二/洁腿工具与 C# 运行时
        └── references/
            ├── 01-stage-playbook.md           # [Level 2] 各阶段精确命令、并发 DAG 与门禁
            ├── 02-invariants-and-qa-gates.md  # [Level 2] 导出不变量与完整发布门禁
            ├── 03-recipes-and-specs.md        # [Level 2] 声明式参数配方手册
            ├── 04-external-tools-setup.md     # [Level 2] 外部工具链安装与环境配置
            ├── self-audit-and-emergence.md    # [Level 2] 自主审计与缺陷复盘案例库
            └── deep-dives/                    # [Level 3] 按症状按需查阅的 8 篇专题调优指南
                ├── wig-head-fit-trilemma.md
                ├── warudo-gravity-flip.md
                ├── lateral-ears-cartilage.md
                ├── ahoge-and-ghost-sleeve.md
                ├── chibi-qversion-playbook.md
                ├── aline-skirt-and-high-knee.md
                ├── high-contrast-qa-and-hair-combing.md
                └── oneshot-3x-speedup.md
```

---

## 开源协议

基于 **Apache-2.0** 协议开源，详见 [`LICENSE`](./LICENSE)。
