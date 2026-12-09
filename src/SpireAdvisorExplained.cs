using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Localization.Fonts;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Nodes;

namespace SpireAdvisorExplained;

[ModInitializer("Init")]
public static class Entry
{
    public const string Version = "1.0.0";
    private static XaiOverlay? _overlay;
    private static string _locCachePath = "";

    public static void Init()
    {
        try
        {
            ConfigurePythonHookEnvironment();
            Callable.From(() => { _ = StartAsync(); }).CallDeferred();
        }
        catch (Exception e)
        {
            GD.PrintErr("[SpireAdvisorExplained] Init error: " + e.Message);
        }
    }

    private static void ConfigurePythonHookEnvironment()
    {
        string? dllPath = typeof(Entry).Assembly.Location;
        string? modDir = !string.IsNullOrEmpty(dllPath) ? Path.GetDirectoryName(dllPath) : null;

        string localApp = System.Environment.GetFolderPath(System.Environment.SpecialFolder.LocalApplicationData);
        string dataDir = !string.IsNullOrEmpty(localApp)
            ? Path.Combine(localApp, "SpireAdvisorExplained")
            : Path.Combine(System.Environment.GetFolderPath(System.Environment.SpecialFolder.UserProfile), ".spireadvisor_explained");
        Directory.CreateDirectory(dataDir);

        string cfgPath = Path.Combine(dataDir, "config.json");
        _locCachePath = Path.Combine(dataDir, "loc_cache.json");

        System.Environment.SetEnvironmentVariable("SPIRE_XAI_CONFIG_PATH", cfgPath);
        System.Environment.SetEnvironmentVariable("SPIRE_XAI_LOC_CACHE", _locCachePath);

        if (!string.IsNullOrEmpty(modDir))
        {
            System.Environment.SetEnvironmentVariable("SPIRE_XAI_MOD_DIR", modDir);
            string pyDir = Path.Combine(modDir, "py");
            if (Directory.Exists(pyDir))
            {
                string sep = Path.PathSeparator.ToString();
                string existing = System.Environment.GetEnvironmentVariable("PYTHONPATH") ?? "";
                string[] parts = existing.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries);
                bool already = false;
                foreach (string p in parts)
                {
                    if (string.Equals(p.Trim(), pyDir, StringComparison.OrdinalIgnoreCase))
                    {
                        already = true;
                        break;
                    }
                }
                string next = already ? existing : (string.IsNullOrEmpty(existing) ? pyDir : (pyDir + sep + existing));
                System.Environment.SetEnvironmentVariable("PYTHONPATH", next);
                GD.Print("[SpireAdvisorExplained] Zero-touch Python hook armed: " + pyDir);
            }
        }
    }

    private static void ExportLiveLocalization(string lang)
    {
        if (string.IsNullOrEmpty(_locCachePath))
        {
            return;
        }
        string[] tableNames = { "cards", "relics", "potions", "monsters", "encounters", "orbs", "events", "rest_site_options" };
        static Dictionary<string, Dictionary<string, string>> ReadLangTables(string code, string[] names)
        {
            Dictionary<string, Dictionary<string, string>> result = new();
            foreach (string t in names)
            {
                string resPath = $"res://localization/{code}/{t}.json";
                if (!Godot.FileAccess.FileExists(resPath))
                {
                    continue;
                }
                try
                {
                    string raw = Godot.FileAccess.GetFileAsString(resPath);
                    if (string.IsNullOrWhiteSpace(raw))
                    {
                        continue;
                    }
                    using JsonDocument doc = JsonDocument.Parse(raw);
                    if (doc.RootElement.ValueKind != JsonValueKind.Object)
                    {
                        continue;
                    }
                    Dictionary<string, string> tbl = new();
                    foreach (JsonProperty prop in doc.RootElement.EnumerateObject())
                    {
                        if (prop.Value.ValueKind == JsonValueKind.String)
                        {
                            tbl[prop.Name] = prop.Value.GetString() ?? "";
                        }
                    }
                    if (tbl.Count > 0)
                    {
                        result[t] = tbl;
                    }
                }
                catch
                {
                    // Skip malformed or missing individual table cleanly.
                }
            }
            return result;
        }

        try
        {
            string primaryLang = string.IsNullOrWhiteSpace(lang) ? "zhs" : lang;
            var primary = ReadLangTables(primaryLang, tableNames);
            var fallback = primaryLang == "eng" ? new Dictionary<string, Dictionary<string, string>>() : ReadLangTables("eng", tableNames);
            if (primary.Count == 0 && fallback.Count == 0)
            {
                return;
            }
            var payload = new Dictionary<string, object>
            {
                ["lang"] = primaryLang,
                ["tables"] = primary,
                ["fallback"] = fallback,
            };
            string json = JsonSerializer.Serialize(payload);
            string tmp = _locCachePath + ".tmp";
            File.WriteAllText(tmp, json, new UTF8Encoding(false));
            File.Move(tmp, _locCachePath, overwrite: true);
            GD.Print($"[SpireAdvisorExplained] Exported live localization ({primaryLang}: {primary.Count} tables).");
        }
        catch (Exception e)
        {
            GD.PrintErr("[SpireAdvisorExplained] Live localization export skipped: " + e.Message);
        }
    }

    private static async Task StartAsync()
    {
        try
        {
            SceneTree? tree = Engine.GetMainLoop() as SceneTree;
            for (int i = 0; NGame.Instance == null && i < 120 && tree != null; i++)
            {
                await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);
            }
            NGame? game = NGame.Instance;
            if (game == null || tree?.Root == null)
            {
                return;
            }
            await game.GameStartupComplete;

            string lang = "zhs";
            Font? bodyFont = null;
            Font? boldFont = null;
            try
            {
                lang = LocManager.Instance?.Language ?? "zhs";
                ExportLiveLocalization(lang);
                bodyFont = ResourceLoader.Load<Font>("res://themes/fonts/zhs/source_han_serif_sc_medium_shared.tres")
                    ?? FontManager.GetSubstituteFont(string.IsNullOrEmpty(lang) ? "zhs" : lang, FontType.Regular);
                boldFont = FontManager.GetSubstituteFont(string.IsNullOrEmpty(lang) ? "zhs" : lang, FontType.Bold)
                    ?? bodyFont;
            }
            catch
            {
                // Fall back to default Godot font if theme resource unavailable.
            }

            _overlay = new XaiOverlay(tree.Root, bodyFont, boldFont);
            tree.Root.TreeExiting += () => _overlay?.Dispose();
            tree.Connect(SceneTree.SignalName.ProcessFrame, Callable.From(() => _overlay?.OnFrame()));
            GD.Print("[SpireAdvisorExplained] In-game explainability overlay mounted (F12 to toggle).");
        }
        catch (Exception e)
        {
            GD.PrintErr("[SpireAdvisorExplained] StartAsync failed: " + e);
        }
    }
}

internal sealed class HudSnapshot
{
    public bool HasData;
    public int Seq;
    public string Status = "";
    public double XaiMs;
    public string HeaderInfo = "";
    public string Headline = "";
    public string ReasonZh = "";
    public string DistZh = "";
    public string RiskLabel = "";
    public string RiskLevel = "medium";
    public bool DistAvailable;
    public double DistMean;
    public double DistStd;
    public double DistPLow;
    public double DistPHigh;
    public double DistMinC = -0.5;
    public double DistMaxC = 2.5;
    public List<(double Center, double Prob)> Bins = new();
    public List<(string Tag, string Text, string Tone)> Signals = new();
    public List<EntityItem> Entities = new();
    public List<ModuleItem> Modules = new();
    public List<(int Row, int Rank, string Label, string ShortLabel, double Prob, double? OptPwin, double? DeltaVsTop1)> AltChoices = new();
    public string Top1Short = "";
    public double? Top1OptPwin;
    public bool HasOptionPwins;
    public string AltShort = "";
    public int CurrentAltRow = -1;
    public string CurrentAltLabel = "";
    public string UxGuardReason = "";
    public string WishlistStatus = "";
    public string WishlistBasisZh = "";
    public string WishlistCardsLine = "";
    public string WishlistRelicsLine = "";
    public Dictionary<string, bool>? Settings;
}

internal sealed class EntityItem
{
    public string Category = "";
    public string Label = "";
    public string CondZh = "";
    public string EffectZh = "";
    public double DMargin;
    public bool Flips;
    public double DeltaPwin;
}

internal sealed class ModuleItem
{
    public string ShortName = "";
    public string CondZh = "";
    public string EffectZh = "";
    public double DMargin;
    public bool Flips;
}

/// <summary>
/// Native in-game Godot overlay built strictly from plain engine nodes (zero Godot script subclasses).
/// Automatically docks next to SpireAdvisorHud/Panel and follows its position and F8 visibility.
/// </summary>
internal sealed class XaiOverlay : IDisposable
{
    private static readonly Color Gold = new(0.86f, 0.70f, 0.38f);
    private static readonly Color GoldDim = new(0.65f, 0.54f, 0.34f);
    private static readonly Color Cream = new(0.95f, 0.91f, 0.82f);
    private static readonly Color Muted = new(0.68f, 0.67f, 0.64f);
    private static readonly Color Good = new(0.32f, 0.84f, 0.58f);
    private static readonly Color Mid = new(0.95f, 0.76f, 0.32f);
    private static readonly Color Bad = new(0.94f, 0.42f, 0.38f);
    private static readonly Color Purple = new(0.72f, 0.56f, 0.98f);
    private static readonly Color Blue = new(0.42f, 0.68f, 0.98f);

    private const float PanelWidth = 374f;
    private const int MaxBins = 51;
    private const float HistWidth = 336f;
    private const float HistHeight = 52f;
    private const int MaxEntityRows = 5;
    private const int MaxModuleRows = 3;
    private const int MaxAltBtns = 4;

    private readonly Node _root;
    private readonly Font? _bodyFont;
    private readonly Font? _boldFont;
    private readonly CanvasLayer _layer;
    private readonly PanelContainer _panel;
    private readonly VBoxContainer _bodyBox;
    private readonly Button _settingsBtn;
    private readonly Button _helpBtn;
    private readonly Button _dockBtn;
    private readonly Button _collapseBtn;

    private readonly VBoxContainer _compareBox;
    private readonly Label _compareHdrLbl;
    private readonly Label _top1PwinLbl;
    private readonly VBoxContainer _altGridBox;
    private readonly Button[] _altBtns = new Button[MaxAltBtns];
    private readonly VBoxContainer _altVertBox;
    private readonly Button[] _altVertBtns = new Button[MaxAltBtns];
    private readonly int[] _altBtnRows = new int[MaxAltBtns];
    private readonly StyleBoxFlat _altStyleNormal;
    private readonly StyleBoxFlat _altStyleActive;
    private readonly Label _entLegendLbl;

    private readonly Label _subHeader;
    private readonly Label _headlineLbl;
    private readonly Label _reasonLbl;
    private readonly Label _signalsLbl;

    private readonly VBoxContainer _distSection;
    private readonly Label _distTitleLbl;
    private readonly Label _riskBadgeLbl;
    private readonly Control _histContainer;
    private readonly ColorRect[] _histBars = new ColorRect[MaxBins];
    private readonly ColorRect _histMeanLine;
    private readonly Label _distExplainLbl;
    private readonly Label _distStatsLbl;

    private readonly VBoxContainer _entBox;
    private readonly List<EntityRowUi> _entRows = new();
    private readonly Label _entEmptyLbl;

    private readonly VBoxContainer _modSection;
    private readonly VBoxContainer _modBox;
    private readonly List<ModuleRowUi> _modRows = new();
    private readonly Label _modEmptyLbl;

    private readonly VBoxContainer _wlSection;
    private readonly Label _wlBasisLbl;
    private readonly Label _wlCardsLbl;
    private readonly Label _wlRelicsLbl;

    private readonly PanelContainer _settingsPanel;
    private readonly StyleBoxFlat _toggleOnStyle;
    private readonly StyleBoxFlat _toggleOffStyle;
    private readonly Dictionary<string, (Button Btn, string Label)> _settingButtons = new();
    private readonly Dictionary<string, bool> _settings = new()
    {
        ["combat_compute"] = true,
        ["enable_wishlist"] = true,
        ["enable_option_pwin"] = true,
        ["enable_module_ablation"] = true,
        ["show_value_dist"] = true,
        ["pause_when_hidden"] = true,
    };
    private bool _settingsSyncedFromServer = false;
    private bool _showSettings = false;

    private readonly PanelContainer _helpPanel;
    private readonly Label _footerLbl;

    private readonly System.Net.Http.HttpClient _http;
    private readonly CancellationTokenSource _cts = new();

    private volatile HudSnapshot? _latestSnap;
    private volatile int _desiredAltRow = -1;
    private volatile bool _desiredPaused = false;
    private bool _lastSentPaused = false;
    private bool _hasSentPausedOnce = false;
    private int _appliedSeq = -1;
    private string _appliedStatus = "";
    private int _appliedAltRow = -2;
    private string _appliedWishlistStatus = "";
    private string _appliedWishlistCards = "";
    private string _appliedWishlistRelics = "";

    private bool _userVisible = true;
    private bool _collapsed = false;
    private bool _showHelp = false;
    private bool _docked = true;
    private bool _dragging = false;
    private Vector2 _dragOffset;
    private bool _f12WasDown = false;
    private int _lastDataSeqForAltReset = -1;
    private readonly int _xaiPort;

    private sealed class EntityRowUi
    {
        public VBoxContainer Root = null!;
        public Label TopLbl = null!;
        public ColorRect BarFill = null!;
        public Label SubLbl = null!;
    }

    private sealed class ModuleRowUi
    {
        public VBoxContainer Root = null!;
        public Label NameLbl = null!;
        public Label StanceLbl = null!;
    }

    public XaiOverlay(Node root, Font? bodyFont, Font? boldFont)
    {
        _root = root;
        _bodyFont = bodyFont;
        _boldFont = boldFont;

        string? envPort = System.Environment.GetEnvironmentVariable("SPIRE_XAI_PORT");
        _xaiPort = int.TryParse(envPort, out int p) && p > 0 ? p : 47801;

        _http = new System.Net.Http.HttpClient { Timeout = TimeSpan.FromMilliseconds(1800) };

        _layer = new CanvasLayer { Layer = 90, Name = "SpireAdvisorExplainedHud" };
        _root.AddChild(_layer);

        _panel = new PanelContainer
        {
            Name = "Panel",
            CustomMinimumSize = new Vector2(PanelWidth, 0),
            MouseFilter = Control.MouseFilterEnum.Stop,
            Position = new Vector2(24, 132),
        };
        StyleBoxFlat panelBox = new()
        {
            BgColor = new Color(0.055f, 0.067f, 0.090f, 0.90f),
            BorderColor = new Color(Gold, 0.85f),
            ShadowColor = new Color(0f, 0f, 0f, 0.48f),
            ShadowSize = 10,
        };
        panelBox.SetBorderWidthAll(2);
        panelBox.SetCornerRadiusAll(10);
        panelBox.ContentMarginLeft = 11;
        panelBox.ContentMarginRight = 11;
        panelBox.ContentMarginTop = 9;
        panelBox.ContentMarginBottom = 9;
        _panel.AddThemeStyleboxOverride("panel", panelBox);
        _panel.GuiInput += OnPanelGuiInput;
        _layer.AddChild(_panel);

        VBoxContainer outer = new() { MouseFilter = Control.MouseFilterEnum.Ignore };
        outer.AddThemeConstantOverride("separation", 5);
        _panel.AddChild(outer);

        // Header bar
        HBoxContainer head = MakeRow(outer, 5);
        Label title = MakeLabel(head, "◆ AI 决策解读", 15, Gold, bold: true);
        title.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;

        _settingsBtn = MakeMiniBtn(head, "设置");
        _helpBtn = MakeMiniBtn(head, "?说明");
        _dockBtn = MakeMiniBtn(head, "吸附");
        _dockBtn.Visible = false;
        _collapseBtn = MakeMiniBtn(head, "收起");

        _bodyBox = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        _bodyBox.AddThemeConstantOverride("separation", 6);
        outer.AddChild(_bodyBox);

        _subHeader = MakeLabel(_bodyBox, "等待 SpireAdvisor 推理服务 (127.0.0.1:" + _xaiPort + ")…", 11, Muted);
        _subHeader.ClipText = true;
        _subHeader.TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis;

        // Toggleable Settings Panel (persisted to SpireXAI.config.json via /api/settings)
        _toggleOnStyle = new StyleBoxFlat
        {
            BgColor = new Color(0.10f, 0.24f, 0.18f, 0.94f),
            BorderColor = new Color(Good, 0.72f),
        };
        _toggleOnStyle.SetBorderWidthAll(1);
        _toggleOnStyle.SetCornerRadiusAll(5);
        _toggleOnStyle.ContentMarginLeft = 8;
        _toggleOnStyle.ContentMarginRight = 8;
        _toggleOnStyle.ContentMarginTop = 3;
        _toggleOnStyle.ContentMarginBottom = 3;

        _toggleOffStyle = new StyleBoxFlat
        {
            BgColor = new Color(0.13f, 0.14f, 0.18f, 0.92f),
            BorderColor = new Color(Muted, 0.40f),
        };
        _toggleOffStyle.SetBorderWidthAll(1);
        _toggleOffStyle.SetCornerRadiusAll(5);
        _toggleOffStyle.ContentMarginLeft = 8;
        _toggleOffStyle.ContentMarginRight = 8;
        _toggleOffStyle.ContentMarginTop = 3;
        _toggleOffStyle.ContentMarginBottom = 3;

        _settingsPanel = new PanelContainer { MouseFilter = Control.MouseFilterEnum.Ignore, Visible = false };
        StyleBoxFlat setStyle = new()
        {
            BgColor = new Color(0.08f, 0.10f, 0.14f, 0.96f),
            BorderColor = new Color(Gold, 0.72f),
        };
        setStyle.SetBorderWidthAll(1);
        setStyle.SetCornerRadiusAll(6);
        setStyle.SetContentMarginAll(8);
        _settingsPanel.AddThemeStyleboxOverride("panel", setStyle);
        _bodyBox.AddChild(_settingsPanel);

        VBoxContainer setV = new() { MouseFilter = Control.MouseFilterEnum.Ignore };
        setV.AddThemeConstantOverride("separation", 4);
        _settingsPanel.AddChild(setV);
        MakeLabel(setV, "【Spire Advisor Explained 设置】（自动保存，即时生效）", 12, Gold, bold: true);

        (string Key, string Label)[] settingDefs =
        {
            ("combat_compute", "战斗中实时计算解读（关掉可让战斗更流畅）"),
            ("enable_wishlist", "加一法（最想要的牌 / 遗物）"),
            ("enable_option_pwin", "选项选后整局通关率"),
            ("enable_module_ablation", "专用大脑模块消融"),
            ("show_value_dist", "显示 51 桶局势走势图"),
            ("pause_when_hidden", "收起 / 隐藏时中止后台计算（防卡自动爬塔）"),
        };
        foreach (var (key, lbl) in settingDefs)
        {
            string k = key;
            Button tb = new()
            {
                Alignment = HorizontalAlignment.Left,
                FocusMode = Control.FocusModeEnum.None,
                MouseFilter = Control.MouseFilterEnum.Stop,
                SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
                CustomMinimumSize = new Vector2(PanelWidth - 40, 0),
                ClipText = true,
                TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis,
            };
            tb.AddThemeFontSizeOverride("font_size", 11);
            if (_bodyFont != null) tb.AddThemeFontOverride("font", _bodyFont);
            tb.Pressed += () => ToggleSetting(k);
            setV.AddChild(tb);
            _settingButtons[k] = (tb, lbl);
        }
        RefreshSettingButtons();

        // Help / Data Guide Panel (toggleable)
        _helpPanel = new PanelContainer { MouseFilter = Control.MouseFilterEnum.Ignore, Visible = false };
        StyleBoxFlat helpStyle = new()
        {
            BgColor = new Color(0.09f, 0.13f, 0.20f, 0.95f),
            BorderColor = new Color(Blue, 0.70f),
        };
        helpStyle.SetBorderWidthAll(1);
        helpStyle.SetCornerRadiusAll(6);
        helpStyle.SetContentMarginAll(8);
        _helpPanel.AddThemeStyleboxOverride("panel", helpStyle);
        _bodyBox.AddChild(_helpPanel);

        Label helpText = MakeLabel(
            _helpPanel,
            "【如何看懂本面板】\n" +
            "1. 选项通关率与切换对比：在选牌/商店/火堆/删牌升级界面，\n" +
            "   会测算选择每个选项后的整局通关率；点击任意其他选项即可切换下方对比。\n" +
            "2. 51桶走势图：AI对本局最终结果的概率预测。\n" +
            "   红柱=暴毙风险，金柱=胶着，绿柱=稳赢区间，白线=均值。\n" +
            "   出现「双峰」代表要么顺风稳赢，要么一步失误暴毙。\n" +
            "3. 关键影响因素（留一法）：逐一测算每张牌/遗物/敌人/Boss 对决策的影响：\n" +
            "   • 多张同名牌（如打击×5）按单张影响测算，不会一次全删；\n" +
            "   • 绿条=它支持当前推荐项；红条=它更偏向对比项。\n" +
            "4. 哪块专用大脑在起作用：看这次判断由哪块能力（战术/构筑/宏观）主导。\n" +
            "5. 最想要的牌/遗物（加一法）：逐一往当前卡组试加本职业所有牌与可获遗物，\n" +
            "   列出使整局通关率提升最大的前 3 名（同牌组会自动缓存，不拖慢操作）。\n" +
            "   按 F12 隐藏或点击「收起」会立即中止后台计算，不卡自动爬塔。",
            11,
            Cream
        );
        helpText.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        helpText.CustomMinimumSize = new Vector2(PanelWidth - 38, 0);

        // Wire header button events after _settingsPanel / _helpPanel / _bodyBox are initialized
        _settingsBtn.Pressed += () =>
        {
            _showSettings = !_showSettings;
            _settingsPanel.Visible = _showSettings;
            _settingsBtn.Text = _showSettings ? "关设置" : "设置";
            if (_showSettings && _showHelp)
            {
                _showHelp = false;
                _helpPanel.Visible = false;
                _helpBtn.Text = "?说明";
            }
            _panel.ResetSize();
        };
        _helpBtn.Pressed += () =>
        {
            _showHelp = !_showHelp;
            _helpPanel.Visible = _showHelp;
            _helpBtn.Text = _showHelp ? "关说明" : "?说明";
            if (_showHelp && _showSettings)
            {
                _showSettings = false;
                _settingsPanel.Visible = false;
                _settingsBtn.Text = "设置";
            }
            _panel.ResetSize();
        };
        _dockBtn.Pressed += () =>
        {
            _docked = true;
            _dockBtn.Visible = false;
        };
        _collapseBtn.Pressed += () =>
        {
            _collapsed = !_collapsed;
            _bodyBox.Visible = !_collapsed;
            _collapseBtn.Text = _collapsed ? "展开" : "收起";
            _panel.ResetSize();
            SyncPauseDesired();
        };

        // Section 1: Plain-Chinese Conclusion Card + Intuitive Compare Pills
        PanelContainer sumPanel = MakeSubCard(_bodyBox, new Color(0.10f, 0.12f, 0.16f, 0.92f), new Color(Gold, 0.45f));
        VBoxContainer sumV = new() { MouseFilter = Control.MouseFilterEnum.Ignore };
        sumV.AddThemeConstantOverride("separation", 4);
        sumPanel.AddChild(sumV);

        _headlineLbl = MakeLabel(sumV, "进入战斗或选牌界面后自动解读", 13, Gold, bold: true);
        _headlineLbl.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        _headlineLbl.CustomMinimumSize = new Vector2(PanelWidth - 40, 0);

        // Dedicated intuitive comparison pills (2x2 grid)
        _altStyleNormal = new StyleBoxFlat
        {
            BgColor = new Color(0.14f, 0.17f, 0.23f, 0.92f),
            BorderColor = new Color(Gold, 0.35f),
        };
        _altStyleNormal.SetBorderWidthAll(1);
        _altStyleNormal.SetCornerRadiusAll(5);
        _altStyleNormal.ContentMarginLeft = 6;
        _altStyleNormal.ContentMarginRight = 6;
        _altStyleNormal.ContentMarginTop = 3;
        _altStyleNormal.ContentMarginBottom = 3;

        _altStyleActive = new StyleBoxFlat
        {
            BgColor = new Color(0.14f, 0.26f, 0.44f, 0.96f),
            BorderColor = new Color(Blue, 0.95f),
        };
        _altStyleActive.SetBorderWidthAll(2);
        _altStyleActive.SetCornerRadiusAll(5);
        _altStyleActive.ContentMarginLeft = 6;
        _altStyleActive.ContentMarginRight = 6;
        _altStyleActive.ContentMarginTop = 3;
        _altStyleActive.ContentMarginBottom = 3;

        _compareBox = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore, Visible = false };
        _compareBox.AddThemeConstantOverride("separation", 3);
        sumV.AddChild(_compareBox);
        _top1PwinLbl = MakeLabel(_compareBox, "", 11, Good, bold: true);
        _top1PwinLbl.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        _top1PwinLbl.CustomMinimumSize = new Vector2(PanelWidth - 40, 0);
        _top1PwinLbl.Visible = false;
        _compareHdrLbl = MakeLabel(_compareBox, "想和哪个选项对比？（点击切换）", 10, Blue);
        _compareHdrLbl.ClipText = true;
        _compareHdrLbl.TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis;

        _altGridBox = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        _altGridBox.AddThemeConstantOverride("separation", 3);
        _compareBox.AddChild(_altGridBox);
        HBoxContainer altRow1 = MakeRow(_altGridBox, 4);
        HBoxContainer altRow2 = MakeRow(_altGridBox, 4);

        _altVertBox = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore, Visible = false };
        _altVertBox.AddThemeConstantOverride("separation", 3);
        _compareBox.AddChild(_altVertBox);

        for (int i = 0; i < MaxAltBtns; i++)
        {
            int slot = i;
            _altBtnRows[i] = -1;
            HBoxContainer targetRow = i < 2 ? altRow1 : altRow2;
            Button btn = new()
            {
                Text = "",
                FocusMode = Control.FocusModeEnum.None,
                MouseFilter = Control.MouseFilterEnum.Stop,
                SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
                ClipText = true,
                TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis,
                Visible = false,
            };
            btn.AddThemeFontSizeOverride("font_size", 11);
            btn.AddThemeColorOverride("font_color", Cream);
            if (_bodyFont != null) btn.AddThemeFontOverride("font", _bodyFont);
            btn.AddThemeStyleboxOverride("normal", _altStyleNormal);
            btn.AddThemeStyleboxOverride("hover", _altStyleActive);
            btn.Pressed += () => SelectAltSlot(slot);
            targetRow.AddChild(btn);
            _altBtns[i] = btn;

            Button vbtn = new()
            {
                Text = "",
                Alignment = HorizontalAlignment.Left,
                FocusMode = Control.FocusModeEnum.None,
                MouseFilter = Control.MouseFilterEnum.Stop,
                SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
                ClipText = true,
                TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis,
                Visible = false,
            };
            vbtn.AddThemeFontSizeOverride("font_size", 11);
            vbtn.AddThemeColorOverride("font_color", Cream);
            if (_bodyFont != null) vbtn.AddThemeFontOverride("font", _bodyFont);
            vbtn.AddThemeStyleboxOverride("normal", _altStyleNormal);
            vbtn.AddThemeStyleboxOverride("hover", _altStyleActive);
            vbtn.Pressed += () => SelectAltSlot(slot);
            _altVertBox.AddChild(vbtn);
            _altVertBtns[i] = vbtn;
        }

        _reasonLbl = MakeLabel(sumV, "会用大白话告诉你：为什么推荐这个、最关键看的是哪张牌/遗物/敌人，以及这局风险有多大。", 12, Cream);
        _reasonLbl.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        _reasonLbl.CustomMinimumSize = new Vector2(PanelWidth - 40, 0);

        _signalsLbl = MakeLabel(sumV, "", 11, Mid);
        _signalsLbl.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        _signalsLbl.CustomMinimumSize = new Vector2(PanelWidth - 40, 0);
        _signalsLbl.Visible = false;

        // Section 2: 51-Bin HL-Gauss Value Distribution
        _distSection = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        _distSection.AddThemeConstantOverride("separation", 5);
        _bodyBox.AddChild(_distSection);
        AddSeparator(_distSection);
        HBoxContainer distHdr = MakeRow(_distSection, 6);
        _distTitleLbl = MakeLabel(distHdr, "■ 局势走势 (51桶分布)", 12, Gold, bold: true);
        _distTitleLbl.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        _riskBadgeLbl = MakeLabel(distHdr, "—", 11, Muted, bold: true);

        _histContainer = new Control
        {
            CustomMinimumSize = new Vector2(HistWidth, HistHeight),
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        ColorRect histBg = new()
        {
            Color = new Color(0.03f, 0.04f, 0.06f, 0.92f),
            Position = Vector2.Zero,
            Size = new Vector2(HistWidth, HistHeight),
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        _histContainer.AddChild(histBg);

        float slotW = HistWidth / MaxBins;
        for (int i = 0; i < MaxBins; i++)
        {
            ColorRect bar = new()
            {
                Color = Gold,
                Position = new Vector2(i * slotW + 0.5f, HistHeight - 2),
                Size = new Vector2(Mathf.Max(2f, slotW - 1.2f), 2f),
                MouseFilter = Control.MouseFilterEnum.Ignore,
            };
            _histContainer.AddChild(bar);
            _histBars[i] = bar;
        }
        _histMeanLine = new ColorRect
        {
            Color = new Color(1f, 1f, 1f, 0.92f),
            Position = new Vector2(HistWidth * 0.5f, 0),
            Size = new Vector2(1.5f, HistHeight),
            MouseFilter = Control.MouseFilterEnum.Ignore,
            Visible = false,
        };
        _histContainer.AddChild(_histMeanLine);
        _distSection.AddChild(_histContainer);

        _distExplainLbl = MakeLabel(_distSection, "红=输局风险 ｜ 金=胶着 ｜ 绿=稳赢区 ｜ 白线=均值", 11, Cream);
        _distExplainLbl.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        _distExplainLbl.CustomMinimumSize = new Vector2(PanelWidth - 26, 0);

        _distStatsLbl = MakeLabel(_distSection, "", 11, Muted);
        _distStatsLbl.Visible = false;

        // Section 3: Entity Leave-One-Out Attribution
        AddSeparator(_bodyBox);
        MakeLabel(_bodyBox, "■ 关键影响因素（留一法）", 12, Gold, bold: true);
        _entLegendLbl = MakeLabel(_bodyBox, "", 10, Muted);
        _entLegendLbl.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        _entLegendLbl.CustomMinimumSize = new Vector2(PanelWidth - 26, 0);

        _entBox = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        _entBox.AddThemeConstantOverride("separation", 4);
        _bodyBox.AddChild(_entBox);

        _entEmptyLbl = MakeLabel(_entBox, "等待数据…", 11, Muted);
        for (int i = 0; i < MaxEntityRows; i++)
        {
            _entRows.Add(CreateEntityRow(_entBox));
        }

        // Section 4: White-Box Module Ablation
        _modSection = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        _modSection.AddThemeConstantOverride("separation", 4);
        _bodyBox.AddChild(_modSection);
        AddSeparator(_modSection);
        MakeLabel(_modSection, "■ 哪块 AI 专用大脑在起作用", 12, Gold, bold: true);
        _modBox = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        _modBox.AddThemeConstantOverride("separation", 4);
        _modSection.AddChild(_modBox);

        _modEmptyLbl = MakeLabel(_modBox, "等待数据…", 11, Muted);
        for (int i = 0; i < MaxModuleRows; i++)
        {
            _modRows.Add(CreateModuleRow(_modBox));
        }

        // Section 5: Add-One-In Wishlist (Top Cards & Relics that boost P(Win) most)
        _wlSection = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        _wlSection.AddThemeConstantOverride("separation", 4);
        _bodyBox.AddChild(_wlSection);
        AddSeparator(_wlSection);
        HBoxContainer wlHdr = MakeRow(_wlSection, 6);
        Label wlTitle = MakeLabel(wlHdr, "■ 最想要的牌 / 遗物（加一法）", 12, Gold, bold: true);
        wlTitle.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        _wlBasisLbl = MakeLabel(wlHdr, "", 10, Muted);

        _wlCardsLbl = MakeLabel(_wlSection, "最想要卡牌：等待数据…", 11, Muted);
        _wlCardsLbl.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        _wlCardsLbl.CustomMinimumSize = new Vector2(PanelWidth - 26, 0);

        _wlRelicsLbl = MakeLabel(_wlSection, "最想要遗物：等待数据…", 11, Muted);
        _wlRelicsLbl.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        _wlRelicsLbl.CustomMinimumSize = new Vector2(PanelWidth - 26, 0);

        _footerLbl = MakeLabel(_bodyBox, "F12 隐藏/显示 ｜ 拖动标题可移动 ｜ Spire Advisor Explained", 10, GoldDim);
        _footerLbl.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        _footerLbl.CustomMinimumSize = new Vector2(PanelWidth - 26, 0);

        _ = Task.Run(() => PollLoopAsync(_cts.Token));
    }

    private EntityRowUi CreateEntityRow(VBoxContainer parent)
    {
        VBoxContainer row = new() { MouseFilter = Control.MouseFilterEnum.Ignore, Visible = false };
        row.AddThemeConstantOverride("separation", 1);
        parent.AddChild(row);

        Label top = MakeLabel(row, "", 12, Cream);
        top.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        top.CustomMinimumSize = new Vector2(PanelWidth - 26, 0);

        Control track = new()
        {
            CustomMinimumSize = new Vector2(PanelWidth - 28, 6),
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        ColorRect bg = new()
        {
            Color = new Color(1f, 1f, 1f, 0.08f),
            Position = Vector2.Zero,
            Size = new Vector2(PanelWidth - 28, 6),
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        track.AddChild(bg);
        ColorRect mid = new()
        {
            Color = new Color(1f, 1f, 1f, 0.25f),
            Position = new Vector2((PanelWidth - 28) * 0.5f, 0),
            Size = new Vector2(1, 6),
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        track.AddChild(mid);
        ColorRect fill = new()
        {
            Color = Good,
            Position = new Vector2((PanelWidth - 28) * 0.5f, 0),
            Size = new Vector2(2, 6),
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        track.AddChild(fill);
        row.AddChild(track);

        Label sub = MakeLabel(row, "", 11, Muted);
        sub.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        sub.CustomMinimumSize = new Vector2(PanelWidth - 26, 0);

        return new EntityRowUi { Root = row, TopLbl = top, BarFill = fill, SubLbl = sub };
    }

    private ModuleRowUi CreateModuleRow(VBoxContainer parent)
    {
        VBoxContainer row = new() { MouseFilter = Control.MouseFilterEnum.Ignore, Visible = false };
        row.AddThemeConstantOverride("separation", 0);
        parent.AddChild(row);

        Label name = MakeLabel(row, "", 11, Cream);
        name.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        name.CustomMinimumSize = new Vector2(PanelWidth - 26, 0);

        Label stance = MakeLabel(row, "", 11, Good, bold: true);
        stance.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        stance.CustomMinimumSize = new Vector2(PanelWidth - 26, 0);

        return new ModuleRowUi { Root = row, NameLbl = name, StanceLbl = stance };
    }

    private void SelectAltSlot(int slot)
    {
        if (slot < 0 || slot >= MaxAltBtns) return;
        int row = _altBtnRows[slot];
        if (row < 0) return;
        _desiredAltRow = row;
        _appliedAltRow = -999; // trigger immediate UI update once fetched
    }

    private void OnPanelGuiInput(InputEvent ev)
    {
        if (ev is InputEventMouseButton mb && mb.ButtonIndex == MouseButton.Left)
        {
            if (mb.Pressed)
            {
                _dragging = true;
                _docked = false;
                _dockBtn.Visible = true;
                _dragOffset = _panel.Position - mb.GlobalPosition;
            }
            else
            {
                _dragging = false;
            }
        }
        else if (ev is InputEventMouseMotion mm && _dragging)
        {
            _panel.Position = mm.GlobalPosition + _dragOffset;
        }
    }

    public void OnFrame()
    {
        try
        {
            // F12 hotkey toggle
            bool f12Down = Input.IsKeyPressed(Key.F12);
            if (f12Down && !_f12WasDown)
            {
                _userVisible = !_userVisible;
            }
            _f12WasDown = f12Down;

            // Follow SpireAdvisorHud visibility (both CanvasLayer and Panel) & docking
            CanvasLayer? advLayer = _root.GetNodeOrNull<CanvasLayer>("SpireAdvisorHud");
            Control? advPanel = advLayer?.GetNodeOrNull<Control>("Panel");

            bool hasLiveData = _latestSnap != null && _latestSnap.HasData;
            bool advVisible = advLayer != null && advLayer.Visible && advPanel != null && advPanel.Visible && advPanel.IsVisibleInTree();
            bool shouldShow = _userVisible && (advLayer != null ? advVisible : hasLiveData);
            if (_layer.Visible != shouldShow)
            {
                _layer.Visible = shouldShow;
            }
            bool wantPause = GetSetting("pause_when_hidden") && (_collapsed || !shouldShow);
            if (_desiredPaused != wantPause)
            {
                _desiredPaused = wantPause;
                _ = SendPauseControlAsync(wantPause);
            }

            if (shouldShow && _docked && advPanel != null && !_dragging)
            {
                Vector2 vp = _root.GetViewport().GetVisibleRect().Size;
                Vector2 advPos = advPanel.Position;
                Vector2 advSize = advPanel.Size;
                Vector2 mySize = _panel.Size;
                float myW = mySize.X > 10 ? mySize.X : PanelWidth;
                float myH = mySize.Y > 10 ? mySize.Y : 200f;

                float xLeft = advPos.X - myW - 10f;
                float xRight = advPos.X + advSize.X + 10f;
                float targetX = xLeft >= 10f ? xLeft : (xRight + myW <= vp.X - 10f ? xRight : Mathf.Clamp(xLeft, 10f, Mathf.Max(10f, vp.X - myW - 10f)));
                float targetY = Mathf.Clamp(advPos.Y, 10f, Mathf.Max(10f, vp.Y - myH - 10f));
                Vector2 target = new(Mathf.Round(targetX), Mathf.Round(targetY));
                if ((_panel.Position - target).LengthSquared() > 1f)
                {
                    _panel.Position = target;
                }
            }

            // Apply latest snapshot if updated
            HudSnapshot? snap = _latestSnap;
            if (snap != null && (
                snap.Seq != _appliedSeq
                || snap.Status != _appliedStatus
                || snap.CurrentAltRow != _appliedAltRow
                || snap.WishlistStatus != _appliedWishlistStatus
                || snap.WishlistCardsLine != _appliedWishlistCards
                || snap.WishlistRelicsLine != _appliedWishlistRelics))
            {
                ApplySnapshot(snap);
                _appliedSeq = snap.Seq;
                _appliedStatus = snap.Status;
                _appliedAltRow = snap.CurrentAltRow;
                _appliedWishlistStatus = snap.WishlistStatus;
                _appliedWishlistCards = snap.WishlistCardsLine;
                _appliedWishlistRelics = snap.WishlistRelicsLine;
            }
        }
        catch
        {
            // Never disrupt game loop.
        }
    }

    private void ApplySnapshot(HudSnapshot s)
    {
        if (!s.HasData)
        {
            return;
        }
        if (s.Seq != _lastDataSeqForAltReset)
        {
            _lastDataSeqForAltReset = s.Seq;
            _desiredAltRow = -1;
        }

        if (!_settingsSyncedFromServer && s.Settings != null && s.Settings.Count > 0)
        {
            foreach (var kv in s.Settings)
            {
                if (_settings.ContainsKey(kv.Key))
                {
                    _settings[kv.Key] = kv.Value;
                }
            }
            _settingsSyncedFromServer = true;
            RefreshSettingButtons();
            ApplySectionVisibility();
        }

        string statusTag = s.Status switch
        {
            "computing" => " · 归因计算中…",
            "combat_skipped" => " · 战斗计算已关",
            _ => $" · 归因 {s.XaiMs:0}ms",
        };
        _subHeader.Text = s.HeaderInfo + statusTag;

        if (s.AltChoices.Count > 0 || (s.HasOptionPwins && s.Top1OptPwin.HasValue))
        {
            _compareBox.Visible = true;
            if (s.HasOptionPwins && s.Top1OptPwin.HasValue)
            {
                string t1Name = string.IsNullOrEmpty(s.Top1Short) ? "#1" : s.Top1Short;
                _top1PwinLbl.Text = $"★ #1 {t1Name}  ｜  选后整局通关率 {s.Top1OptPwin.Value * 100:0.0}%";
                _top1PwinLbl.Visible = true;
            }
            else
            {
                _top1PwinLbl.Visible = false;
            }

            _compareHdrLbl.Visible = s.AltChoices.Count > 0;
            _compareHdrLbl.Text = string.IsNullOrEmpty(s.Top1Short)
                ? "想和哪个选项对比？（点击切换）"
                : (s.HasOptionPwins
                    ? $"点击其他选项切换对比（含选后通关率）："
                    : $"拿「{s.Top1Short}」和哪个选项对比？（点击切换）");

            bool useVert = s.HasOptionPwins;
            _altVertBox.Visible = useVert && s.AltChoices.Count > 0;
            _altGridBox.Visible = !useVert && s.AltChoices.Count > 0;

            for (int i = 0; i < MaxAltBtns; i++)
            {
                if (i < s.AltChoices.Count)
                {
                    var ch = s.AltChoices[i];
                    bool isActive = ch.Row == s.CurrentAltRow;
                    _altBtnRows[i] = ch.Row;
                    string prefix = isActive ? "▶ " : "";
                    string disp = string.IsNullOrEmpty(ch.ShortLabel) ? ch.Label : ch.ShortLabel;

                    if (useVert)
                    {
                        string pwPart = "";
                        if (ch.OptPwin.HasValue)
                        {
                            string deltaPart = "";
                            if (ch.DeltaVsTop1.HasValue)
                            {
                                double dp = ch.DeltaVsTop1.Value * 100.0;
                                deltaPart = dp >= 0.05 ? $" (+{dp:0.0}%)" : (dp <= -0.05 ? $" ({dp:0.0}%)" : " (±0.0%)");
                            }
                            pwPart = $"  ｜  通关 {ch.OptPwin.Value * 100:0.0}%{deltaPart}";
                        }
                        _altVertBtns[i].Text = $"{prefix}#{ch.Rank} {disp} ({ch.Prob * 100:0}%){pwPart}";
                        _altVertBtns[i].AddThemeStyleboxOverride("normal", isActive ? _altStyleActive : _altStyleNormal);
                        _altVertBtns[i].AddThemeColorOverride("font_color", isActive ? Cream : Muted);
                        _altVertBtns[i].Visible = true;
                        _altBtns[i].Visible = false;
                    }
                    else
                    {
                        _altBtns[i].Text = $"{prefix}#{ch.Rank} {disp} ({ch.Prob * 100:0}%)";
                        _altBtns[i].AddThemeStyleboxOverride("normal", isActive ? _altStyleActive : _altStyleNormal);
                        _altBtns[i].AddThemeColorOverride("font_color", isActive ? Cream : Muted);
                        _altBtns[i].Visible = true;
                        _altVertBtns[i].Visible = false;
                    }
                }
                else
                {
                    _altBtnRows[i] = -1;
                    _altBtns[i].Visible = false;
                    _altVertBtns[i].Visible = false;
                }
            }
        }
        else
        {
            _compareBox.Visible = false;
        }
        _entLegendLbl.Text = (!string.IsNullOrEmpty(s.Top1Short) && !string.IsNullOrEmpty(s.AltShort))
            ? $"绿=推「{s.Top1Short}」 红=偏「{s.AltShort}」"
            : "";

        _headlineLbl.Text = s.Headline;
        _reasonLbl.Text = string.IsNullOrEmpty(s.UxGuardReason)
            ? s.ReasonZh
            : $"{s.ReasonZh}\n[保护规则干预] {s.UxGuardReason}";

        // Highlight critical situation signals (danger/warn/gold)
        List<string> sigLines = new();
        foreach (var sig in s.Signals)
        {
            if (sig.Tone == "danger" || sig.Tone == "warn" || sig.Tone == "gold")
            {
                sigLines.Add($"• [{sig.Tag}] {sig.Text}");
            }
        }
        if (sigLines.Count == 0 && s.Signals.Count > 0)
        {
            sigLines.Add($"• [{s.Signals[0].Tag}] {s.Signals[0].Text}");
        }
        if (sigLines.Count > 0)
        {
            _signalsLbl.Text = string.Join("\n", sigLines.GetRange(0, Math.Min(2, sigLines.Count)));
            _signalsLbl.Visible = true;
        }
        else
        {
            _signalsLbl.Visible = false;
        }

        // Update 51-bin histogram
        _riskBadgeLbl.Text = s.RiskLabel;
        Color riskCol = s.RiskLevel switch
        {
            "low" => Good,
            "bimodal" => Purple,
            "high" => Bad,
            _ => Mid,
        };
        _riskBadgeLbl.AddThemeColorOverride("font_color", riskCol);
        _distExplainLbl.Text = s.DistZh;

        if (s.DistAvailable && s.Bins.Count > 0)
        {
            double maxP = 0.04;
            foreach (var b in s.Bins)
            {
                if (b.Prob > maxP) maxP = b.Prob;
            }
            float slotW = HistWidth / Math.Max(1, Math.Min(MaxBins, s.Bins.Count));
            int nBins = Math.Min(MaxBins, s.Bins.Count);
            for (int i = 0; i < MaxBins; i++)
            {
                if (i < nBins)
                {
                    var (c, p) = s.Bins[i];
                    float h = Mathf.Clamp((float)(p / maxP) * (HistHeight - 4f), 1.5f, HistHeight - 2f);
                    _histBars[i].Visible = true;
                    _histBars[i].Position = new Vector2(i * slotW + 0.5f, HistHeight - h);
                    _histBars[i].Size = new Vector2(Mathf.Max(2f, slotW - 1.2f), h);
                    _histBars[i].Color = c < 0.25 ? Bad : (c >= 0.85 ? Good : Gold);
                }
                else
                {
                    _histBars[i].Visible = false;
                }
            }
            double span = Math.Max(1e-5, s.DistMaxC - s.DistMinC);
            float meanX = Mathf.Clamp((float)((s.DistMean - s.DistMinC) / span) * HistWidth, 1f, HistWidth - 2f);
            _histMeanLine.Position = new Vector2(meanX, 0);
            _histMeanLine.Visible = true;
            _distStatsLbl.Text = $"均值 E[V]={s.DistMean:0.00} ｜ 波动 σ={s.DistStd:0.00} ｜ 稳赢 {s.DistPHigh * 100:0}% ｜ 翻车 {s.DistPLow * 100:0}%";
            _distStatsLbl.Visible = true;
        }
        else
        {
            _histMeanLine.Visible = false;
            _distStatsLbl.Visible = false;
        }

        // Update Entity LOO rows
        if (s.Entities.Count == 0)
        {
            _entEmptyLbl.Text = s.Status switch
            {
                "computing" => "正在计算实体因果归因…",
                "combat_skipped" => "已关闭战斗中实时计算（可在「设置」开启）",
                _ => "当前界面无需实体对比",
            };
            _entEmptyLbl.Visible = true;
            foreach (var r in _entRows) r.Root.Visible = false;
        }
        else
        {
            _entEmptyLbl.Visible = false;
            double maxAbs = 0.25;
            foreach (var e in s.Entities)
            {
                if (Math.Abs(e.DMargin) > maxAbs) maxAbs = Math.Abs(e.DMargin);
            }
            float trackW = PanelWidth - 28f;
            float halfW = trackW * 0.5f;

            for (int i = 0; i < MaxEntityRows; i++)
            {
                EntityRowUi ui = _entRows[i];
                if (i < s.Entities.Count)
                {
                    EntityItem e = s.Entities[i];
                    ui.Root.Visible = true;
                    ui.TopLbl.Text = string.IsNullOrEmpty(e.CondZh) ? $"[{e.Category}] {e.Label}" : e.CondZh;
                    ui.TopLbl.AddThemeColorOverride("font_color", e.Flips ? Mid : Cream);

                    bool pos = e.DMargin >= 0;
                    float barLen = Mathf.Clamp((float)(Math.Abs(e.DMargin) / maxAbs) * (halfW - 2f), 2f, halfW - 1f);
                    ui.BarFill.Color = pos ? Good : Bad;
                    ui.BarFill.Position = new Vector2(pos ? halfW : halfW - barLen, 0);
                    ui.BarFill.Size = new Vector2(barLen, 6f);

                    ui.SubLbl.Text = $"→ {e.EffectZh}";
                    ui.SubLbl.AddThemeColorOverride("font_color", e.Flips ? Mid : (pos ? new Color(0.68f, 0.88f, 0.76f) : new Color(0.92f, 0.70f, 0.68f)));
                }
                else
                {
                    ui.Root.Visible = false;
                }
            }
        }

        // Update White-Box Modules
        if (s.Modules.Count == 0)
        {
            _modEmptyLbl.Text = s.Status switch
            {
                "computing" => "正在测算各专用大脑影响…",
                "combat_skipped" => "战斗中已跳过",
                _ => "无可测算专用大脑",
            };
            _modEmptyLbl.Visible = true;
            foreach (var r in _modRows) r.Root.Visible = false;
        }
        else
        {
            _modEmptyLbl.Visible = false;
            for (int i = 0; i < MaxModuleRows; i++)
            {
                ModuleRowUi ui = _modRows[i];
                if (i < s.Modules.Count)
                {
                    ModuleItem m = s.Modules[i];
                    ui.Root.Visible = true;
                    ui.NameLbl.Text = string.IsNullOrEmpty(m.CondZh) ? $"「{m.ShortName}」" : m.CondZh;
                    ui.NameLbl.AddThemeColorOverride("font_color", m.Flips ? Mid : Cream);
                    ui.StanceLbl.Text = $"  → {m.EffectZh}";
                    Color col = m.Flips ? Mid : (Math.Abs(m.DMargin) < 0.10 ? Muted : (m.DMargin >= 0 ? Good : Bad));
                    ui.StanceLbl.AddThemeColorOverride("font_color", col);
                }
                else
                {
                    ui.Root.Visible = false;
                }
            }
        }

        // Update Add-One-In Wishlist (Top Cards & Relics)
        _wlBasisLbl.Text = s.WishlistStatus == "computing" ? "测算中…" : s.WishlistBasisZh;
        if (s.WishlistStatus == "ready")
        {
            _wlCardsLbl.Text = $"最想要卡牌：{s.WishlistCardsLine}";
            _wlCardsLbl.AddThemeColorOverride("font_color", new Color(0.68f, 0.92f, 0.78f));
            _wlRelicsLbl.Text = $"最想要遗物：{s.WishlistRelicsLine}";
            _wlRelicsLbl.AddThemeColorOverride("font_color", new Color(0.96f, 0.86f, 0.62f));
            _wlRelicsLbl.Visible = !string.IsNullOrEmpty(s.WishlistRelicsLine);
        }
        else if (s.WishlistStatus == "computing")
        {
            _wlCardsLbl.Text = "最想要卡牌：正在测算全卡池加一法…";
            _wlCardsLbl.AddThemeColorOverride("font_color", Muted);
            _wlRelicsLbl.Text = "最想要遗物：正在测算全遗物加一法…";
            _wlRelicsLbl.AddThemeColorOverride("font_color", Muted);
            _wlRelicsLbl.Visible = true;
        }
        else
        {
            _wlCardsLbl.Text = string.IsNullOrEmpty(s.WishlistCardsLine)
                ? "最想要卡牌：当前界面暂不支持"
                : $"最想要卡牌：{s.WishlistCardsLine}";
            _wlCardsLbl.AddThemeColorOverride("font_color", Muted);
            _wlRelicsLbl.Visible = false;
        }

        ApplySectionVisibility();
        _panel.ResetSize();
    }

    private bool GetSetting(string key) => _settings.TryGetValue(key, out bool v) ? v : true;

    private void RefreshSettingButtons()
    {
        foreach (var kv in _settingButtons)
        {
            bool on = GetSetting(kv.Key);
            Button btn = kv.Value.Btn;
            btn.Text = (on ? "[开] " : "[关] ") + kv.Value.Label;
            btn.AddThemeStyleboxOverride("normal", on ? _toggleOnStyle : _toggleOffStyle);
            btn.AddThemeStyleboxOverride("hover", on ? _toggleOnStyle : _toggleOffStyle);
            btn.AddThemeColorOverride("font_color", on ? Cream : Muted);
        }
    }

    private void ApplySectionVisibility()
    {
        if (_distSection != null) _distSection.Visible = GetSetting("show_value_dist");
        if (_modSection != null) _modSection.Visible = GetSetting("enable_module_ablation");
        if (_wlSection != null) _wlSection.Visible = GetSetting("enable_wishlist");
    }

    private void ToggleSetting(string key)
    {
        bool next = !GetSetting(key);
        _settings[key] = next;
        _settingsSyncedFromServer = true;
        RefreshSettingButtons();
        ApplySectionVisibility();
        SyncPauseDesired();
        _appliedSeq = -1; // refresh UI on next frame / poll
        _panel.ResetSize();
        _ = SendSettingAsync(key, next);
    }

    private async Task SendSettingAsync(string key, bool val)
    {
        try
        {
            string url = $"http://127.0.0.1:{_xaiPort}/api/settings?{key}={(val ? 1 : 0)}";
            await _http.GetStringAsync(url, _cts.Token);
        }
        catch
        {
            // Ignore transient network errors; next click or restart will sync.
        }
    }

    private void SyncPauseDesired()
    {
        CanvasLayer? advLayer = _root.GetNodeOrNull<CanvasLayer>("SpireAdvisorHud");
        Control? advPanel = advLayer?.GetNodeOrNull<Control>("Panel");
        bool hasLiveData = _latestSnap != null && _latestSnap.HasData;
        bool advVisible = advLayer != null && advLayer.Visible && advPanel != null && advPanel.Visible && advPanel.IsVisibleInTree();
        bool shouldShow = _userVisible && (advLayer != null ? advVisible : hasLiveData);
        bool wantPause = GetSetting("pause_when_hidden") && (_collapsed || !shouldShow);
        if (_desiredPaused != wantPause || !_hasSentPausedOnce)
        {
            _desiredPaused = wantPause;
            _ = SendPauseControlAsync(wantPause);
        }
    }

    private async Task SendPauseControlAsync(bool paused)
    {
        try
        {
            string url = $"http://127.0.0.1:{_xaiPort}/api/control?paused={(paused ? 1 : 0)}";
            await _http.GetStringAsync(url, _cts.Token);
            _lastSentPaused = paused;
            _hasSentPausedOnce = true;
        }
        catch
        {
            // Server not ready yet; PollLoopAsync will re-sync.
        }
    }

    private async Task PollLoopAsync(CancellationToken ct)
    {
        int pausedTicks = 0;
        while (!ct.IsCancellationRequested)
        {
            try
            {
                bool paused = _desiredPaused;
                if (!_hasSentPausedOnce || _lastSentPaused != paused || (paused && pausedTicks >= 12))
                {
                    pausedTicks = 0;
                    await SendPauseControlAsync(paused);
                }
                if (paused)
                {
                    pausedTicks++;
                }
                else
                {
                    int alt = _desiredAltRow;
                    string url = alt >= 0
                        ? $"http://127.0.0.1:{_xaiPort}/api/hud?alt_row={alt}"
                        : $"http://127.0.0.1:{_xaiPort}/api/hud";
                    string json = await _http.GetStringAsync(url, ct);
                    HudSnapshot? parsed = ParseHudJson(json);
                    if (parsed != null && parsed.HasData)
                    {
                        _latestSnap = parsed;
                    }
                }
            }
            catch
            {
                // Server not ready yet or game closing; silently retry.
            }
            try
            {
                await Task.Delay(350, ct);
            }
            catch (TaskCanceledException)
            {
                break;
            }
        }
    }

    private static HudSnapshot? ParseHudJson(string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement root = doc.RootElement;
        if (!root.TryGetProperty("has_data", out JsonElement hd) || !hd.GetBoolean())
        {
            return null;
        }
        HudSnapshot s = new()
        {
            HasData = true,
            Seq = GetInt(root, "seq"),
            Status = GetStr(root, "status"),
            XaiMs = GetDouble(root, "xai_ms"),
            Headline = GetStr(root, "headline"),
            ReasonZh = GetStr(root, "reason_zh"),
            DistZh = GetStr(root, "dist_zh"),
        };
        if (root.TryGetProperty("meta", out JsonElement meta))
        {
            string ch = GetStr(meta, "character_zh");
            int act = GetInt(meta, "act");
            int floor = GetInt(meta, "floor");
            string kind = GetStr(meta, "kind_zh");
            double pwin = GetDouble(meta, "pwin");
            s.HeaderInfo = $"{ch} · Act{act} F{floor} · {kind} · 胜率 {pwin * 100:0.0}%";
            s.UxGuardReason = GetStr(meta, "ux_guard_reason");
        }
        s.Top1Short = GetStr(root, "top1_short");
        s.Top1OptPwin = GetNullableDouble(root, "top1_opt_pwin");
        s.HasOptionPwins = root.TryGetProperty("has_option_pwins", out JsonElement hop) && hop.ValueKind == JsonValueKind.True;
        s.AltShort = GetStr(root, "alt_short");
        if (root.TryGetProperty("alt", out JsonElement altEl) && altEl.ValueKind == JsonValueKind.Object)
        {
            s.CurrentAltRow = GetInt(altEl, "row", -1);
            s.CurrentAltLabel = GetStr(altEl, "label");
        }
        if (root.TryGetProperty("alt_choices", out JsonElement acs) && acs.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement item in acs.EnumerateArray())
            {
                s.AltChoices.Add((
                    GetInt(item, "row"),
                    GetInt(item, "rank"),
                    GetStr(item, "label"),
                    GetStr(item, "short"),
                    GetDouble(item, "prob"),
                    GetNullableDouble(item, "opt_pwin"),
                    GetNullableDouble(item, "delta_vs_top1")
                ));
            }
        }
        if (root.TryGetProperty("value_dist", out JsonElement vd) && vd.ValueKind == JsonValueKind.Object)
        {
            s.DistAvailable = vd.TryGetProperty("available", out JsonElement av) && av.GetBoolean();
            s.RiskLabel = GetStr(vd, "risk_label");
            s.RiskLevel = GetStr(vd, "risk_level", "medium");
            s.DistMean = GetDouble(vd, "mean");
            s.DistStd = GetDouble(vd, "std");
            s.DistPLow = GetDouble(vd, "p_low");
            s.DistPHigh = GetDouble(vd, "p_high");
            if (vd.TryGetProperty("bins", out JsonElement bins) && bins.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement b in bins.EnumerateArray())
                {
                    s.Bins.Add((GetDouble(b, "c"), GetDouble(b, "p")));
                }
                if (s.Bins.Count >= 2)
                {
                    s.DistMinC = s.Bins[0].Center;
                    s.DistMaxC = s.Bins[^1].Center;
                }
            }
        }
        if (root.TryGetProperty("signals", out JsonElement sigs) && sigs.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement sig in sigs.EnumerateArray())
            {
                s.Signals.Add((GetStr(sig, "tag"), GetStr(sig, "text"), GetStr(sig, "tone")));
            }
        }
        if (root.TryGetProperty("top_entities", out JsonElement ents) && ents.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement e in ents.EnumerateArray())
            {
                s.Entities.Add(new EntityItem
                {
                    Category = GetStr(e, "category"),
                    Label = GetStr(e, "label"),
                    CondZh = GetStr(e, "cond_zh"),
                    EffectZh = GetStr(e, "effect_zh"),
                    DMargin = GetDouble(e, "d_margin"),
                    Flips = e.TryGetProperty("flips", out JsonElement fl) && fl.GetBoolean(),
                    DeltaPwin = GetDouble(e, "delta_pwin"),
                });
            }
        }
        if (root.TryGetProperty("top_modules", out JsonElement mods) && mods.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement m in mods.EnumerateArray())
            {
                s.Modules.Add(new ModuleItem
                {
                    ShortName = GetStr(m, "short_name"),
                    CondZh = GetStr(m, "cond_zh"),
                    EffectZh = GetStr(m, "effect_zh"),
                    DMargin = GetDouble(m, "d_margin"),
                    Flips = m.TryGetProperty("flips", out JsonElement fl) && fl.GetBoolean(),
                });
            }
        }
        if (root.TryGetProperty("wishlist", out JsonElement wl) && wl.ValueKind == JsonValueKind.Object)
        {
            s.WishlistStatus = GetStr(wl, "status", "unavailable");
            s.WishlistBasisZh = GetStr(wl, "basis_zh");
            s.WishlistCardsLine = GetStr(wl, "cards_line");
            s.WishlistRelicsLine = GetStr(wl, "relics_line");
        }
        if (root.TryGetProperty("settings", out JsonElement stEl) && stEl.ValueKind == JsonValueKind.Object)
        {
            s.Settings = new Dictionary<string, bool>();
            foreach (JsonProperty prop in stEl.EnumerateObject())
            {
                if (prop.Value.ValueKind == JsonValueKind.True || prop.Value.ValueKind == JsonValueKind.False)
                {
                    s.Settings[prop.Name] = prop.Value.GetBoolean();
                }
            }
        }
        return s;
    }

    private static int GetInt(JsonElement el, string prop, int def = 0)
        => el.TryGetProperty(prop, out JsonElement v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : def;

    private static double GetDouble(JsonElement el, string prop, double def = 0.0)
        => el.TryGetProperty(prop, out JsonElement v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : def;

    private static double? GetNullableDouble(JsonElement el, string prop)
        => el.TryGetProperty(prop, out JsonElement v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : (double?)null;

    private static string GetStr(JsonElement el, string prop, string def = "")
        => el.TryGetProperty(prop, out JsonElement v) && v.ValueKind == JsonValueKind.String ? (v.GetString() ?? def) : def;

    private HBoxContainer MakeRow(Node parent, int sep)
    {
        HBoxContainer h = new() { MouseFilter = Control.MouseFilterEnum.Ignore };
        h.AddThemeConstantOverride("separation", sep);
        parent.AddChild(h);
        return h;
    }

    private Label MakeLabel(Node parent, string text, int fontSize, Color color, bool bold = false)
    {
        Label l = new()
        {
            Text = text,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        l.AddThemeColorOverride("font_color", color);
        l.AddThemeFontSizeOverride("font_size", fontSize);
        Font? f = bold ? (_boldFont ?? _bodyFont) : _bodyFont;
        if (f != null)
        {
            l.AddThemeFontOverride("font", f);
        }
        parent.AddChild(l);
        return l;
    }

    private Button MakeMiniBtn(Node parent, string text)
    {
        Button b = new()
        {
            Text = text,
            FocusMode = Control.FocusModeEnum.None,
            MouseFilter = Control.MouseFilterEnum.Stop,
        };
        b.AddThemeFontSizeOverride("font_size", 11);
        b.AddThemeColorOverride("font_color", Cream);
        if (_bodyFont != null) b.AddThemeFontOverride("font", _bodyFont);
        StyleBoxFlat st = new()
        {
            BgColor = new Color(0.14f, 0.18f, 0.25f, 0.92f),
            BorderColor = new Color(Gold, 0.50f),
        };
        st.SetBorderWidthAll(1);
        st.SetCornerRadiusAll(4);
        st.ContentMarginLeft = 6;
        st.ContentMarginRight = 6;
        st.ContentMarginTop = 2;
        st.ContentMarginBottom = 2;
        b.AddThemeStyleboxOverride("normal", st);
        parent.AddChild(b);
        return b;
    }

    private static PanelContainer MakeSubCard(Node parent, Color bg, Color border)
    {
        PanelContainer p = new() { MouseFilter = Control.MouseFilterEnum.Ignore };
        StyleBoxFlat st = new() { BgColor = bg, BorderColor = border };
        st.SetBorderWidthAll(1);
        st.SetCornerRadiusAll(6);
        st.SetContentMarginAll(7);
        p.AddThemeStyleboxOverride("panel", st);
        parent.AddChild(p);
        return p;
    }

    private static void AddSeparator(Node parent)
    {
        HSeparator sep = new() { MouseFilter = Control.MouseFilterEnum.Ignore };
        StyleBoxLine line = new() { Color = new Color(Gold, 0.30f), Thickness = 1 };
        sep.AddThemeStyleboxOverride("separator", line);
        parent.AddChild(sep);
    }

    public void Dispose()
    {
        try { _cts.Cancel(); } catch { }
        try { _http.Dispose(); } catch { }
        try { _cts.Dispose(); } catch { }
    }
}
