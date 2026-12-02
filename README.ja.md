<h1 align="center">VRM Avatar Factory</h1>

<p align="center">
  <strong>AI コーディングエージェント向け・段階的開示（Progressive-Disclosure）VRM 1.0 アバター自動制作スキル &amp; インタラクティブ技術リファレンス</strong>
</p>

<p align="center">
  <a href="./README.md">简体中文</a> · <a href="./README.en.md">English</a> · <strong>日本語</strong>
</p>

<p align="center">
  <a href="https://vrm.dev/en/"><img src="https://img.shields.io/badge/Standard-VRM%201.0-6366f1?style=flat-square" alt="VRM 1.0" height="20" /></a>
  <a href="https://www.blender.org/"><img src="https://img.shields.io/badge/Blender-5.0%2B-f97316?style=flat-square" alt="Blender 5.0+" height="20" /></a>
  <a href="./skills/vrm-avatar-factory/scripts/apply_cel_shader.py"><img src="https://img.shields.io/badge/LookDev-MToon%201.0%20Cel-ec4899?style=flat-square" alt="MToon 1.0 Cel" height="20" /></a>
  <a href="https://baitouwuya.github.io/vrm-avatar-factory-skill/?lang=ja"><img src="https://img.shields.io/badge/Docs-Interactive%20Playbook-10b981?style=flat-square" alt="Interactive Playbook" height="20" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-3b82f6?style=flat-square" alt="Apache-2.0" height="20" /></a>
</p>

<p align="center">
  <a href="https://baitouwuya.github.io/vrm-avatar-factory-skill/showcase.html?lang=ja" title="40秒 720p/30fps フルHDショーケース動画を再生">
    <img src="./docs/media/showcase-montage-preview.webp" alt="VRM Avatar Factory 9体アバター実機ショーケースプレビュー" width="840" />
  </a>
</p>

<p align="center">
  <sub>
    <strong>実機デモ（全 9 体）</strong>：高身長サイバーバニー、ミニちび猫娘、パーカー＆ショートパンツ、スリット入りロングコート、フロア丈メイドドレス、LED マスクバニーなど多様な体型・衣装を制作——統一 MToon 1.0 セルルック、V5 ロングスカート貫通防止物理、スカート内側の焼き込み暗部テクスチャ浄化、Warudo 実機表情連携と 3×3 同時スピンジャンプフィナーレまで検証済み。<br />
    ▶ <a href="https://baitouwuya.github.io/vrm-avatar-factory-skill/showcase.html?lang=ja"><b>40秒フル動画を再生（HTML5 プレーヤー）</b></a> ·
    <a href="./docs/media/showcase-montage.mp4"><b>MP4 を直接開く / ダウンロード（3.5 MB）</b></a> ·
    <a href="https://baitouwuya.github.io/vrm-avatar-factory-skill/?lang=ja"><b>インタラクティブ技術マニュアルを開く（日本語）</b></a>
  </sub>
</p>

<details>
<summary>📸 検証済み 9 体アバター 3×3 ラインナップ一覧を展開</summary>
<p align="center">
  <img src="./docs/media/showcase-lineup-3x3.jpg" alt="9体アバター 3x3 コンタクトシート" width="880" />
</p>
</details>

---

## 依存ツールと対応プラットフォーム

| ソフトウェア / 依存関係 | 対象ステージ | 入手・インストール方法 | 対応 OS |
| --- | --- | --- | --- |
| **Blender (4.2+ / 5.x)** | Stage 0C / 2 / 3（必須） | **手動ダウンロード**（自動ダウンロードしません）：[Steam](https://store.steampowered.com/app/365670/)（推奨） / [公式サイト](https://www.blender.org/download/) | Windows · macOS · Linux |
| **VRoid Studio** | Stage 0B 新規作成（**任意**；既存 VRM の着せ替えは不要） | **手動ダウンロード**（自動ダウンロードしません）：[Steam](https://store.steampowered.com/app/1486350/)（推奨） / [公式サイト](https://vroid.com/studio) | Windows · macOS |
| **Warudo** | Stage 4 実機ショーケース録画（任意） | **手動ダウンロード**（自動ダウンロードしません）：[Steam](https://store.steampowered.com/app/2079120/) / [公式サイト](https://warudo.app/) | **Windows のみ**（macOS 版なし） |
| **VRM Add-on for Blender** | Stage 0C / 2 / 3（必須） | `--bootstrap` で**サイレント導入**（Blender 導入後） / [Blender Extensions](https://extensions.blender.org/add-ons/vrm/) | Windows · macOS · Linux |
| **Python 3.11+ (`Pillow` / `NumPy`)** | 全工程オーケストレーション・QA（必須） | パッケージは `--bootstrap` で**サイレント導入**（`pip`） / [python.org](https://www.python.org/downloads/) | Windows · macOS · Linux |
| **Node.js 20+ &amp; `tripo-cli`** | Stage 0A / 1A / 1B（必須） | `--bootstrap` で**サイレント導入**（[Tripo API Key](https://platform.tripo3d.ai/api-keys) が必要） | Windows · macOS · Linux |
| **`vrm-ctl`** | Stage 0B VRoid 自動化（**任意**；既存 VRM の着せ替えは不要） | `--bootstrap` で**サイレント導入**（GitHub Releases バイナリ取得＋SHA-256 検証、Rust 不要） / [Releases](https://github.com/baitouwuya/vrm-ctl/releases) | Windows · macOS |
| **FFmpeg + `ffprobe`** | Stage 4 動画エンコード・検証（任意） | `--bootstrap` で**サイレント導入**（`winget` / `brew`） / [公式サイト](https://ffmpeg.org/download.html) | Windows · macOS · Linux |

> [!IMPORTANT]
> **導入前のご注意**：**Blender・VRoid Studio・Warudo** はサイズが大きく公式サイト直ダウンロードが遅い場合があるため、初回セットアップスクリプトでは**自動ダウンロードを行わず**、Steam ストアページへのリンクのみ開きます。また **Warudo は macOS 版が存在しない**ため、macOS 環境では Stage 4 の実機録画を含めた全工程は完了できません（**Stage 0〜3 の制作・QA を通した VRM 1.0 出力までは macOS でも単独動作**します）。エンドツーエンド全工程の実行には **Windows 10/11** を推奨します。

---

## 概要

`vrm-avatar-factory` は、AI コーディングエージェント（Antigravity、Claude Code、Codex、Cursor 等）向けに設計された**段階的開示（Progressive-Disclosure）型の VRM 1.0 アバター生産スキル**です。2D キャラクター立ち絵（アニメ調・スタイライズド・デフォルメ／ちびキャラ）または既存 VRM 素体から、**Warudo / Unity / VSeeFace でそのまま運用できるプロダクション品質の VRM 1.0 モデル**を一貫生成します。

**VRoid 素体スカルプト → Tripo モジュラー衣装・髪生成 → Blender 精密フィッティング＆スキニング → V5 SpringBone 物理 → MToon 1.0 セルルック＆スカート裏テクスチャ浄化 → クリーン再インポート QA ゲート → Warudo 実機ショーケース録画**までを一気通貫で自動化し、検証済みの幾何・物理・シェーディング不変条件を決定論的スクリプトとオンデマンド解説ドキュメントへ集約しています。

---

## 主な特徴

- **衣装シルエット別の適応スキニング＆物理エンジン**
  - **タイトショートパンツ・ボトムス**：左右独立の骨盤 BVH 放射投影により、75° 前屈時の臀部潰れや背面貫通を解消し、ロングスカート専用ルートと完全分離します。
  - **スリット入りロングコート・マント**：コート裾の独立アイソレーションルートにより、太ももボーンからのウェイト漏れを防止します。
  - **フロア丈ロングスカート（V5 物理プロファイル）**：`skirt_physics.py` が `center = humanoid.hips` を強制設定して空中スピンジャンプ時の裾めくれ・絡まりを防止。左右の太もも＋すねカプセルを実際の膝位置で滑らかに連結し VRM `+Z` 前方へバイアスさせ、全制御ジョイント根本と先端シミュレーション点に対して静止クリアランス上限（既定 `6 mm` 余白）を厳密保証します。さらに冪等な `FRONT 1.00 / SIDE 0.72 / BACK 0.30` ドレープ比を適用します。
- **可逆・バイト冪等な LookDev ポスト処理**
  - **MToon 1.0 セルルック化（`apply_cel_shader.py`）**：GLB の BIN チャンクを改変せず JSON のみを更新。目・眉・まつ毛・口腔・非表示ボディ・半透明マテリアルを自動保護し、薄い白ドレスの背面アウトライン点ノイズを緩和する薄壁アウトライン自動軟化も備えています。
  - **スカート裏の焼き込み暗部脚テクスチャ浄化（`underskirt_leg_textures.py`）**：3D 脚ボーンポリラインに沿って UV 空間を正確にラスタライズし、共有アトラス上の別メッシュや靴下・ブーツの履き口・Alpha チャンネルを保護したまま、リニア RGB 空間で顔・体の肌色へ自然一致＋6 px ガター拡張を行います。
- **妥協なき Fresh-Import 独立 QA ゲート（`stage3_qa.py`）**
  - 修正後の出力 VRM は毎回**新規 Blender プロセスでクリーン再インポート**して検証し、スタジオ多視点レンダリングと 3 種ハイコントラスト欠陥診断ボードを生成します。
  - 脚セグメント欠損、スカート〜脚の誤結合ブリッジ、ウエスト付近の太ももウェイト混入、高蹴り極端ストレッチ、`hips` センター欠落、シリアライズ後の負クリアランス、裸脚領域の暗部残留を厳格に遮断。出荷は該当 `vrm_sha256` に対する `qa_complete: true` かつ `passed: true` を必須とします。
- **単体アバター Warudo 実機録画（Stage 4）**
  - **2 カメラ物理検証録画**（`stage4_warudo_showcase.py`）と **1920×1080 / 30 fps センターステージ単一カメラ録画**（`stage4_center_stage.py`）に対応。実変換ジオメトリ身長に基づく自動フレーミング、プリマルチプライド Spout Alpha 合成、リアルタイム接地影＆床微反射、VRoid 7 表情および LED マスク表情の自動バインドを備えます。

---

## クイックインストール

### 方法 1：汎用 Skills CLI（推奨）

```bash
npx skills add baitouwuya/vrm-avatar-factory-skill
```

### 方法 2：手動インストール（Antigravity / Claude Code / Codex / Cursor）

本リポジトリをクローンし、`skills/vrm-avatar-factory/` を各クライアントのスキルディレクトリへコピーまたはシンボリックリンクします：

| エージェント | 推奨配置先 |
| --- | --- |
| **Antigravity** | `<workspace>/.agents/skills/vrm-avatar-factory` または `~/.gemini/config/skills/vrm-avatar-factory` |
| **Claude Code** | `~/.claude/skills/vrm-avatar-factory` |
| **Codex** | `~/.codex/skills/vrm-avatar-factory` |
| **Cursor** | `.cursor/skills/vrm-avatar-factory` |

### 初回環境チェック＆ワンコマンド導入（初回のみ実行）

```bash
# 1) 読み取り専用の環境チェック（既定は着せ替えルート reoutfit；新規素体作成は --route full_new、録画は --with-stage4 を追加）
python skills/vrm-avatar-factory/scripts/env_check.py

# 2) ワンコマンド初回セットアップ：自動導入可能な依存をサイレント導入し、該当ルートで必要なデスクトップ版は Steam を開く
python skills/vrm-avatar-factory/scripts/env_check.py --route reoutfit --bootstrap   # 既存 VRM の着せ替え（VRoid / vrm-ctl 不要）
python skills/vrm-avatar-factory/scripts/env_check.py --route full_new --bootstrap   # 2D 立ち絵からの新規素体作成
```

Python（Pillow/NumPy および任意 Stage 4 パッケージ）、Blender + VRM Add-on、VRoid Studio、`vrm-ctl`、Node.js、`tripo-cli`（認証状態含む）、FFmpeg/`ffprobe`、Warudo（複数ドライブの Steam ライブラリを自動検出）を一度で検出し、`.gitignore` 対象の `skills/vrm-avatar-factory/config/env.json` へ記録します。`--bootstrap` を付けるとサイレント導入可能な CLI／パッケージ（Pillow/NumPy、Blender 導入後の VRM Add-on、Node.js、`tripo-cli`、GitHub Releases からの `vrm-ctl`、FFmpeg 等）を自動導入し、Blender・VRoid Studio・Warudo は自動ダウンロードせず Steam ストアを開きます。詳細は [04-external-tools-setup.md](./skills/vrm-avatar-factory/references/04-external-tools-setup.md) を参照してください。

---

## パイプライン工程と主要スクリプト

| ステージ / スクリプト | 役割と機能 |
| --- | --- |
| **エントリカード** · [`SKILL.md`](./skills/vrm-avatar-factory/SKILL.md) | エージェントが最初に読むルーティングカード。初回環境ゲート、Stage 0〜4 実行順、不変条件、症状別深掘り誘導を定義。 |
| **Stage 0** · `stage0_vroid_base.py` / `stage0_tpose_ref.py` / `stage0_audit_base.py` | VRoid 素体スカルプト、標準 T-Pose 正投影リファレンス生成、素体 QA 監査。 |
| **Stage 1** · `stage1_tripo_gen.py` / `stage1_mesh_review.py` | Tripo モジュラー衣装・髪・アクセサリ生成と多視点メッシュレビュー。 |
| **Stage 2** · `stage2_fit_rig_vrm.py` + `vrm_glb.py` + `skirt_physics.py` | Blender フィッティング、衣装タイプ別スキニング、スケルトン正規化、V5 ロングスカート物理、任意 LookDev、`vrm_sha256` 付き `stage2_report.json` 出力。 |
| **LookDev** · `apply_cel_shader.py` / `underskirt_leg_textures.py` | `spec.json` の `lookdev.cel_shader` / `lookdev.clean_underskirt_legs` から自動実行でき、単体 CLI としても冪等実行可能。 |
| **Stage 3** · `stage3_qa.py` + `qa_high_contrast.py` | Fresh-Import 構造監査、15 ステップ高蹴り・負荷ポーズ検証、シリアライズ物理・テクスチャ監査、3-Board ハイコントラスト診断。 |
| **Stage 4** · `stage4_warudo_showcase.py` / `stage4_center_stage.py` | 2 カメラ物理検証録画または 1920×1080 センターステージ録画（`--scene-only` で JSON 確認、`--install` で配置、`--out-mp4` で実録）。 |

詳細なコマンド例と JSON レシピは [01-stage-playbook.md](./skills/vrm-avatar-factory/references/01-stage-playbook.md) および [03-recipes-and-specs.md](./skills/vrm-avatar-factory/references/03-recipes-and-specs.md) を参照してください。

---

## インタラクティブ・オフライン技術マニュアル

リポジトリ同梱の単一ファイルマニュアル [`docs/index.html`](./docs/index.html) には、Distill スタイルの設計リファレンス、11 ノード並列 DAG グラフ、中国語・英語・日本語リアルタイム切替、ビフォー／アフター図版、さらに**オフライン完結の完全版 Skill パッケージ一括ダウンロード（`vrm-avatar-factory-skill.zip`、全 39 規範ファイルを収録・解凍後すぐ利用可能）**を内蔵しています：

- **ローカルオフライン閲覧**：[`docs/index.html`](./docs/index.html) をブラウザで直接開くだけ（ネットワーク・ローカルサーバー不要、右上で `日本語` へ切替可能）。
- **オンライン閲覧（GitHub Pages・日本語直リンク）**：[https://baitouwuya.github.io/vrm-avatar-factory-skill/?lang=ja](https://baitouwuya.github.io/vrm-avatar-factory-skill/?lang=ja)
- **埋め込みペイロードの再同期**：`skills/vrm-avatar-factory/` 配下の規範ドキュメントやスクリプトを更新した際は、以下を実行して HTML 内蔵データと整合性を更新・検証します：

```bash
python docs/refresh_index_payload.py
python docs/refresh_index_payload.py --check
```

---

## リポジトリ構成（段階的開示設計）

```text
vrm-avatar-factory-skill/
├── README.md                                  # 简体中文 README
├── README.en.md                               # English README
├── README.ja.md                               # 日本語 README（本ファイル）
├── docs/
│   ├── index.html                             # 単一ファイル・3言語オフラインマニュアル（全39ファイル / 20スクリプト内蔵）
│   ├── showcase.html                          # 9体アバター混剪ショーケース HTML5 プレーヤー（3言語対応）
│   ├── media/                                 # プレビュー WebP、720p MP4、3×3 ラインナップ画像
│   ├── refresh_index_payload.py               # 依存ゼロの HTML 内蔵ペイロード同期スクリプト
│   └── .nojekyll                              # GitHub Pages 静的配信マーカー
└── skills/
    └── vrm-avatar-factory/
        ├── SKILL.md                           # [Level 1] エントリカード・初回環境ゲート・不変条件
        ├── config/                            # 体型プリセット・Warudo カタログ（env.json は gitignore）
        ├── templates/                         # env.example.json & character_spec.example.json
        ├── assets/backdrops/                  # 標準トワイライト屋上ステージ背景
        ├── scripts/                           # Stage 0〜4、共有 GLB / 物理 / セルルック / 脚浄化スクリプト＆C# ランタイム
        └── references/
            ├── 01-stage-playbook.md           # [Level 2] 各ステージコマンド・並列スケジュール・ゲート
            ├── 02-invariants-and-qa-gates.md  # [Level 2] 不変条件とリリース QA ゲート仕様
            ├── 03-recipes-and-specs.md        # [Level 2] 宣言的 JSON スペックレシピ集
            ├── 04-external-tools-setup.md     # [Level 2] 外部ツールチェーン導入・環境設定ガイド
            ├── self-audit-and-emergence.md    # [Level 2] 自己監査ループと欠陥分析リファレンス
            └── deep-dives/                    # [Level 3] 症状別にオンデマンド参照する 8 本の専門ガイド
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

## ライセンス

**Apache-2.0** ライセンスのもとで公開しています。詳細は [`LICENSE`](./LICENSE) を参照してください。
