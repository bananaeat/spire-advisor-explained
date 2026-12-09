# Spire Advisor Explained

![Spire Advisor Explained Cover](workshop/cover_hd.jpg)

**《杀戮尖塔 2》（Slay the Spire 2）的 AI 决策可解释性伴生模组** —— 挂载在 [SpireAdvisor](https://github.com/YuuLuo/spire-advisor) 旁边，用大白话和精确的因果测算，让你看懂 SpireNet 神经网络**为什么这么选、选哪个更稳、以及当前卡组最想要什么牌和遗物**。

An in-game explainability companion mod for [SpireAdvisor](https://github.com/YuuLuo/spire-advisor) in *Slay the Spire 2*. Docks cleanly beside the SpireAdvisor HUD and reveals **why** the neural network prefers one choice over another — zero-touch, read-only, Steam Workshop ready.

---

## 核心功能 / Features

1. **各选项选后整局通关率（Per-Option Post-Choice P(Win)）**
   - 在**选牌奖励、商店、火堆、删牌 / 升级、战利品**界面，精确模拟每个选项（含「跳过」）执行后的牌组/遗物/金币/血量状态，给出每个选项的**选后整局通关率**及相对最优解的差值。
   - 点击任意其他选项按钮，即可即时切换下方全部因果对比目标。
2. **51 桶局势走势图（HL-Gauss Value Distribution）**
   - 直接读取 SpireNet 的 51 桶分布价值头，直观展示当前局势是「稳操胜券」「稳健单峰」「波动较大」还是「高风险双峰分叉（赢面与暴毙并存）」。
3. **关键影响因素 · 留一法（Batched Entity Leave-One-Out）**
   - 逐项测算每张牌（同名多张牌如 `打击 ×5` 精确按**单张减一**测算）、每件遗物、每瓶药水、场上敌人、**幕终 Boss**、以及**前方尚未到达的地图路线**对本次决策的因果推力（绿色=支持推荐，红色=偏向对比项）。
4. **哪块 AI 专用大脑在起作用（White-Box Module Ablation）**
   - 逐一消融 SpireNet 的零初始化领域模块（宏观规划、战斗战术、抽牌堆预测、遗物机制、卡组构筑协同、1207 职业专精逻辑等），定位本次决策的主导来源。
5. **最想要的牌 / 遗物 · 加一法（Add-One-In Wishlist）**
   - 往当前卡组逐一试加本职业全部可抓卡牌与全可获遗物，找出使**整局通关率提升最大**的 Top 3 卡牌和 Top 3 遗物。
   - 按 `(模型, 职业, 幕数, 完整牌组, 遗物)` 自动缓存——牌组不变时（包括战斗内每回合）**0ms 复用**。
6. **游戏内设置面板 + 零卡顿保护**
   - 点击顶部 **「设置」** 即可开关：战斗中实时计算、加一法、选项选后通关率、专用大脑消融、51 桶走势图、收起/隐藏时中止后台计算（自动保存至 `%LOCALAPPDATA%\SpireAdvisorExplained\config.json`）。
   - 点击「收起」、按 **F12**、或隐藏 **SpireAdvisor** 时自动同步隐藏并立即中止后台计算，绝不卡住自动爬塔。

---

## 零侵入架构 / Zero-Touch Workshop Architecture

- **绝不修改 SpireAdvisor 的任何文件**：`SpireAdvisorExplained.dll` 启动时仅向当前游戏进程的 `PYTHONPATH` 追加自带的 `py/` 目录；当 SpireAdvisor 拉起推理服务时，Python 通过 `py/sitecustomize.py` 自动无感挂载 `AdvisorEngine.infer`。卸载或取消订阅后，SpireAdvisor 保持 100% 原版洁净。
- **零版权素材打包**：模组仓库内不包含任何游戏本体提取的本地化文本，游戏启动后直接从玩家本地客户端的 `res://localization/{lang}/*.json` 读取对应语言译名并缓存到本地。
- **完全只读**：不修改存档、不干预发牌 RNG、不影响联机/成就判定（`affects_gameplay: false`）。

---

## 安装方式 / Installation

### 前置依赖
- 《杀戮尖塔 2》（Slay the Spire 2 `v0.114.0+`）
- 已安装并能正常运行的 **[SpireAdvisor](https://github.com/YuuLuo/spire-advisor)**（含模型权重 `.pt`）

### 方式一：Steam 创意工坊（推荐）
1. 在 Steam 创意工坊同时订阅 **SpireAdvisor** 与 **Spire Advisor Explained**；
2. 在游戏 Mod 管理器中同时勾选两者并重启游戏即可。

### 方式二：手动安装（GitHub Release）
1. 从 Releases 下载 `SpireAdvisorExplained-v1.0.0.zip`；
2. 解压得到 `SpireAdvisorExplained` 文件夹，整体放入：
   ```
   <Slay the Spire 2 安装目录>\mods\SpireAdvisorExplained\
   ```
   确保目录内包含 `SpireAdvisorExplained.json`、`SpireAdvisorExplained.dll` 和 `py/` 文件夹；
3. 启动游戏，进入对局后解释面板会自动吸附在 SpireAdvisor 旁边（按 **F12** 可随时显示/隐藏）。

> 如果你手动从外部命令行启动 `advisor_server.py`（而非由 SpireAdvisor 自动拉起），启动前将 `PYTHONPATH` 指向 `SpireAdvisorExplained/py` 即可启用解释服务。

---

## 从源码编译 / Build from Source

需要 `.NET 9 SDK` 与本地《杀戮尖塔 2》客户端（用于引用 `GodotSharp.dll` 与 `sts2.dll`）：

```powershell
.\scripts\build.ps1 -Sts2Dir "E:\SteamLibrary\steamapps\common\Slay the Spire 2"
# 编译并直接部署到本地游戏 mods\ 目录：
.\scripts\build.ps1 -Sts2Dir "E:\SteamLibrary\steamapps\common\Slay the Spire 2" -DeployToGame
```

生成的创意工坊 / Release 压缩包位于 `dist\SpireAdvisorExplained-v1.0.0.zip`。

---

## 贡献者 / Contributors

- **bananaeat** — Creator & Maintainer
- **Gemini** — Contributor

---

## 开源协议 / License

[MIT License](LICENSE). 本项目为 [SpireAdvisor](https://github.com/YuuLuo/spire-advisor) 的独立伴生可解释性模组，与原游戏开发商 Mega Crit 及 SpireAdvisor 原作者无隶属关系。
