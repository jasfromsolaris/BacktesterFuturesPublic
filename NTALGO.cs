using System;
using System.ComponentModel.DataAnnotations;
using System.Collections.Generic;
using System.Linq;
using System.Windows.Media;
using System.Net.Http;
using System.Threading.Tasks;
using System.IO;
using System.Text;
using System.Xml.Serialization;
using System.ComponentModel;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.Gui;
using NinjaTrader.Gui.Chart;
using NinjaTrader.Gui.Tools;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.DrawingTools;
using NinjaTrader.NinjaScript.Indicators;
using NinjaTrader.NinjaScript.Strategies;

namespace NinjaTrader.NinjaScript.Strategies
{
    /// <summary>
    /// Timezone enum — NinjaTrader renders this as a dropdown in the strategy parameters UI.
    /// All session times are entered in EST. This tells the strategy what your NT chart timezone is
    /// so it can convert internally.
    /// </summary>
    public enum NTChartTimezone
    {
        EST,    // UTC-5  — Eastern (US)
        CST,    // UTC-6  — Central (US)
        MST,    // UTC-7  — Mountain (US)
        PST,    // UTC-8  — Pacific (US)
        AKST,   // UTC-9  — Alaska
        HST,    // UTC-10 — Hawaii
        GMT,    // UTC+0  — Greenwich / London (winter)
        BST,    // UTC+1  — British Summer / London (summer)
        CET,    // UTC+1  — Central European (winter)
        CEST,   // UTC+2  — Central European Summer
        EET,    // UTC+2  — Eastern European (winter)
        EEST,   // UTC+3  — Eastern European Summer
        MSK,    // UTC+3  — Moscow
        GST,    // UTC+4  — Gulf (Dubai)
        IST,    // UTC+5:30 — India
        ICT,    // UTC+7  — Indochina (Bangkok/Vietnam)
        SGT,    // UTC+8  — Singapore / Hong Kong / China
        JST,    // UTC+9  — Japan / Korea
        AEST,   // UTC+10 — Australia Eastern (winter)
        AEDT,   // UTC+11 — Australia Eastern (summer)
        NZST,   // UTC+12 — New Zealand (winter)
        NZDT,   // UTC+13 — New Zealand (summer)
    }

    /// <summary>
    /// TP/SL mode: ATR = use ATR multipliers; DollarAmount = use fixed $ per level.
    /// </summary>
    public enum TPSLMode
    {
        ATR,         // TP/SL distances from ATR multipliers
        DollarAmount // TP/SL as dollar profit/loss per level
    }

    public class BananaAlgo : Strategy
    {
        #region User Parameters
        [NinjaScriptProperty] [Range(5, 500)]   public int FastEMAPeriod   { get; set; } = 9;
        [NinjaScriptProperty] [Range(5, 500)]  public int SlowEMAPeriod   { get; set; } = 24;
        [NinjaScriptProperty] [Range(1, 500)]  public int ATRPeriod       { get; set; } = 14;
        [NinjaScriptProperty] [Range(1, 500)]   public int ATRSmoothPeriod { get; set; } = 5;
        [NinjaScriptProperty] [Range(1, 500)]  public int RangeEMAPeriod  { get; set; } = 5;

        [NinjaScriptProperty]
        [Display(Name = "TP/SL Mode", Description = "ATR = distances from ATR multipliers. Dollar Amount = fixed $ profit/loss per level.", GroupName = "TP / SL", Order = 0)]
        public TPSLMode TPSLMode { get; set; } = TPSLMode.ATR;

        [NinjaScriptProperty] public double ATRMultiplierTP1 { get; set; } = 1.5;
        [NinjaScriptProperty] public double ATRMultiplierTP2 { get; set; } = 2;
        [NinjaScriptProperty] public double ATRMultiplierTP3 { get; set; } = 3;
        [NinjaScriptProperty] public double ATRMultiplierTP4 { get; set; } = 4;
        [NinjaScriptProperty] public double ATRMultiplierTP5 { get; set; } = 6;
        [NinjaScriptProperty] public double ATRMultiplierSL  { get; set; } = 1;

        [NinjaScriptProperty]
        [Display(Name = "Dollar TP1 ($)", Description = "Profit target $ for level 1 (used when TP/SL Mode = Dollar Amount).", GroupName = "TP / SL", Order = 10)]
        [Range(0, 10000)] public double DollarTP1 { get; set; } = 100;
        [NinjaScriptProperty]
        [Display(Name = "Dollar TP2 ($)", Description = "Profit target $ for level 2.", GroupName = "TP / SL", Order = 11)]
        [Range(0, 10000)] public double DollarTP2 { get; set; } = 150;
        [NinjaScriptProperty]
        [Display(Name = "Dollar TP3 ($)", Description = "Profit target $ for level 3.", GroupName = "TP / SL", Order = 12)]
        [Range(0, 10000)] public double DollarTP3 { get; set; } = 200;
        [NinjaScriptProperty]
        [Display(Name = "Dollar TP4 ($)", Description = "Profit target $ for level 4.", GroupName = "TP / SL", Order = 13)]
        [Range(0, 10000)] public double DollarTP4 { get; set; } = 250;
        [NinjaScriptProperty]
        [Display(Name = "Dollar TP5 ($)", Description = "Profit target $ for level 5.", GroupName = "TP / SL", Order = 14)]
        [Range(0, 10000)] public double DollarTP5 { get; set; } = 300;
        [NinjaScriptProperty]
        [Display(Name = "Dollar SL ($)", Description = "Stop loss $ for entire position (used when TP/SL Mode = Dollar Amount).", GroupName = "TP / SL", Order = 15)]
        [Range(0, 10000)] public double DollarSL { get; set; } = 100;
        [NinjaScriptProperty]
        [Display(Name = "Commission per contract (per side $)", Description = "Used so dollar TPs are net targets: TP price is set so profit after commission equals the dollar amount. Set to your broker's per-side commission (e.g. 0.65).", GroupName = "TP / SL", Order = 16)]
        [Range(0, 10)] public double CommissionPerContract { get; set; } = 0.65;

        [NinjaScriptProperty] public int    BreakEvenCushionTicks { get; set; } = 15;
        [NinjaScriptProperty]
        public bool AllowTradingInRangeAfterBreak { get; set; } = false;
        [NinjaScriptProperty]
        public bool EnableBreakEvenSL { get; set; } = false;

        [NinjaScriptProperty] [Range(1,50)] public int Contracts    { get; set; } = 5;
        [NinjaScriptProperty] [Range(1,5)] public int NumTPLevels  { get; set; } = 5;

        // Session times — always in EST. The strategy converts to your chart TZ via the dropdown.
        [NinjaScriptProperty] [Range(0,23)] public int StartHour     { get; set; } = 9;   // 9:30 AM EST
        [NinjaScriptProperty] [Range(0,59)] public int StartMinute   { get; set; } = 30;
        [NinjaScriptProperty] [Range(1,120)]public int RangeMinutes  { get; set; } = 15;
        [NinjaScriptProperty] public bool AllowReversalTrades        { get; set; } = false;

        [NinjaScriptProperty] [Range(0,23)] public int EndHour       { get; set; } = 16;  // 4:00 PM EST
        [NinjaScriptProperty] [Range(0,59)] public int EndMinute     { get; set; } = 0;

        [NinjaScriptProperty] public bool EnableTrailingSL           { get; set; } = false;
        [NinjaScriptProperty] [Range(0,5)] public int TrailingSLAtTPLevel { get; set; } = 2; // 0 = activate immediately on entry
        [NinjaScriptProperty] public double TrailingSLATRMultiplier  { get; set; } = 1.0;

        [NinjaScriptProperty] [Range(0,23)] public int LastEntryHour { get; set; } = 11;  // 11:00 AM EST
        [NinjaScriptProperty] [Range(0,59)] public int LastEntryMinute { get; set; } = 0;

        // Timezone: all times above are in EST. Set this to YOUR NinjaTrader chart timezone
        // so the strategy can convert EST → your chart's local time internally.
        [NinjaScriptProperty]
        [Display(Name = "Chart Timezone", Description = "Select your NinjaTrader chart timezone. All session times are entered in EST — the strategy converts internally.", GroupName = "Session", Order = 10)]
        public NTChartTimezone UserTimeZone { get; set; } = NTChartTimezone.EST;

        [NinjaScriptProperty]
        [Display(Name = "Max daily loss limit", Description = "Maximum allowed daily loss in currency (from session start).", GroupName = "Risk", Order = 0)]
        [Range(100, 10000)]
        public double MaxDailyDrawdown { get; set; } = 500;

        [NinjaScriptProperty] [Range(0,10000)]   public double StopAfterProfitReached  { get; set; } = 0; // Stop trading after reaching this profit level

        [NinjaScriptProperty]
        [Display(Name = "Max trades per day", Description = "Maximum number of trades (entry signals) per session. 0 = no limit, 1 = one trade per day, 2 = two, etc. Counts each new position entry, not consecutive losses.", GroupName = "Risk", Order = 2)]
        [Range(0, 50)]
        public int MaxTradesPerDay { get; set; } = 0;

        [NinjaScriptProperty]
        [Range(0.001, 10.0)]
        public double EMASlopeThreshold { get; set; } = 1;

        [NinjaScriptProperty] [Range(1,10)] public int MaxConsecutiveLosses { get; set; } = 3;
        [NinjaScriptProperty] public bool EnableConsecutiveLossStop { get; set; } = true;

        [NinjaScriptProperty] [Range(0, 60)]
        public int DelayAfterLossMinutes { get; set; } = 0; // Delay trade entry by X minutes after a loss (0 = disabled)

        [NinjaScriptProperty] public bool RequireORB { get; set; } = true; // When false, trades based purely on technical indicators without ORB setup

        [NinjaScriptProperty]
        public bool UseVWAPStdDevFilter { get; set; } = true; // Toggle to enable/disable VWAP standard deviation filtering

        [NinjaScriptProperty]
        public bool ReverseOnOppositeSignal { get; set; } = false;

        [NinjaScriptProperty]
        public bool EnableVWAPEarlyExit { get; set; } = false;

        // ADX Filter Parameters
        [NinjaScriptProperty]
        public bool UseADXFilter { get; set; } = true; // Toggle to enable/disable ADX filtering
        [NinjaScriptProperty] [Range(1, 50)]
        public int ADXPeriod { get; set; } = 14; // ADX period
        [NinjaScriptProperty] [Range(1, 20)]
        public int ADXSmoothPeriod { get; set; } = 3; // Moving average period to smooth ADX
        [NinjaScriptProperty] [Range(0, 100)]
        public double ADXMinimum { get; set; } = 25; // Minimum ADX value required for trading

        // RSI Filter Parameters
        [NinjaScriptProperty]
        public bool UseRSIFilter { get; set; } = false; // Toggle to enable/disable RSI filtering
        [NinjaScriptProperty] [Range(1, 100)]
        public int RSIPeriod { get; set; } = 24; // RSI period
        [NinjaScriptProperty] [Range(0, 100)]
        public double LongMinimumRSI { get; set; } = 40; // Minimum RSI value required for long entries
        [NinjaScriptProperty] [Range(0, 100)]
        public double ShortMaximumRSI { get; set; } = 56; // Maximum RSI value required for short entries

        // Discord Webhook Parameters
        [NinjaScriptProperty] public bool EnableDiscordWebhooks { get; set; } = false;
        [NinjaScriptProperty] public string DiscordWebhookUrl { get; set; } = "";
        private const string TradeDataWebhookUrl = "http://3.151.1.136/api/TradeCard"; // Hardcoded API endpoint

        // VWAP Display Colors
        // Brush properties require [XmlIgnore] + a companion string property for NinjaTrader XML serialization
        [XmlIgnore]
        [Display(Name = "VWAP Color", Description = "Color for the VWAP line", Order = 100)]
        public Brush VWAPColor { get; set; } = Brushes.Orange;
        [Browsable(false)]
        public string VWAPColorSerializable
        { get { return Serialize.BrushToString(VWAPColor); } set { VWAPColor = Serialize.StringToBrush(value); } }

        [XmlIgnore]
        [Display(Name = "StdDev1 Color", Description = "Color for ±1 standard deviation bands", Order = 101)]
        public Brush StdDev1Color { get; set; } = Brushes.Yellow;
        [Browsable(false)]
        public string StdDev1ColorSerializable
        { get { return Serialize.BrushToString(StdDev1Color); } set { StdDev1Color = Serialize.StringToBrush(value); } }

        [XmlIgnore]
        [Display(Name = "StdDev2 Color", Description = "Color for ±2 standard deviation bands", Order = 102)]
        public Brush StdDev2Color { get; set; } = Brushes.Cyan;
        [Browsable(false)]
        public string StdDev2ColorSerializable
        { get { return Serialize.BrushToString(StdDev2Color); } set { StdDev2Color = Serialize.StringToBrush(value); } }

        [XmlIgnore]
        [Display(Name = "StdDev3 Color", Description = "Color for ±3 standard deviation bands", Order = 103)]
        public Brush StdDev3Color { get; set; } = Brushes.Magenta;
        [Browsable(false)]
        public string StdDev3ColorSerializable
        { get { return Serialize.BrushToString(StdDev3Color); } set { StdDev3Color = Serialize.StringToBrush(value); } }

        // Connection Loss Handling Parameters
        [NinjaScriptProperty] 
        [Range(0, 2)]
        public int ConnectionLossHandlingMode { get; set; } = 1; // 0=KeepRunning, 1=Recalculate, 2=StopStrategy
        [NinjaScriptProperty] 
        [Range(1, 300)]
        public int DisconnectDelaySecondsParam { get; set; } = 10;
        [NinjaScriptProperty] 
        [Range(1, 60)]
        public int RestartsWithinMinutesParam { get; set; } = 5;
        [NinjaScriptProperty] 
        [Range(1, 20)]
        public int NumberRestartAttemptsParam { get; set; } = 4;

        // Debug & Performance
        [NinjaScriptProperty]
        [Display(Name = "Show Debug Info", Description = "Enable debug prints (disable for optimization)", GroupName = "Debug", Order = 999)]
        public bool ShowDebug { get; set; } = false;

        #endregion

        // Performance: cached objects to avoid per-tick allocation
        private int             _minBarsRequired;
        private SolidColorBrush _pnlBackground;
        private SimpleFont      _pnlFont;
        private TimeSpan        _cachedStartTs;
        private TimeSpan        _cachedEndTs;
        private TimeSpan        _cachedLastEntry;
        private TimeSpan        _cachedBuildEnd;

        // Indicators
        private EMA _fastEma, _slowEma, _atrSmooth, _rangeEma, _adxSmooth;
        private ATR _atr;
        private ADX _adx;
        private RSI _rsi; // RSI on 1-hour timeframe

        // MACD / Range state
        private double _prevMacd, _macd;
        private double _rangeHigh, _rangeLow;
        private bool   _rangeActive, _rangeLocked;
        private int    _rangeStartBar;
        private string _rangeTag;

        // Trade state
        private double          _entryPrice, _stopPrice, _entryAtr;
        private bool            _isTrailingSLActive;
        private string          _orderTag;
        private HashSet<string> _orderTags = new HashSet<string>();
        private bool            _hasBrokenOut = false;
        private int             _requiredTPLevelForTrailing; // Track which TP level is required for trailing
        private Dictionary<string, int> _tradeEntryBars = new Dictionary<string, int>(); // Track entry bar for each trade
        private Dictionary<string, double> _tradeTPPrices = new Dictionary<string, double>(); // Track TP price for each trade
        private Dictionary<string, double> _tradeSLPrices = new Dictionary<string, double>(); // Track SL price for each trade

        // Enhanced consecutive loss tracking
        private int             _consecutiveLosses;
        private bool            _consecutiveLossStopActive;
        private DateTime        _lastLossTime; // Track when the last loss occurred for delay after loss
        private bool            _profitTargetReached; // Track if profit target has been reached
        private bool            _breakEvenApplied; // Track if break-even has been applied
        private Dictionary<string, bool> _orderStopLossType = new Dictionary<string, bool>(); // true = initial SL, false = BE/Trailing SL
        private Dictionary<string, TradeResult> _tradeResults = new Dictionary<string, TradeResult>(); // Track individual trade results
        private HashSet<string> _currentTradeTags = new HashSet<string>(); // Track current trade to avoid double counting
        private bool            _currentTradeLost; // Track if current trade has already been counted as a loss
        private Dictionary<string, DateTime> _tradeEntryTimes = new Dictionary<string, DateTime>(); // Track when trades were entered
        private Dictionary<string, double> _tradeEntryPrices = new Dictionary<string, double>(); // Track entry prices for validation
        private Dictionary<string, bool> _reversedTrades = new Dictionary<string, bool>(); // Track which trades were reversed
        private HashSet<string> _entryFillReceived = new HashSet<string>(); // So we treat first non-exit execution as entry fill, not Reverse/Time exit
        private bool _vwapExitPending; // Track if VWAP exit has been initiated
        private DateTime _vwapExitAttemptTime; // Track when exit was attempted
        private int _vwapExitAttemptBar; // Track which bar the exit was attempted on

        // Trade result tracking structure
        private class TradeResult
        {
            public bool IsComplete { get; set; } = false;
            public bool IsWin { get; set; } = false;
            public bool IsLoss { get; set; } = false;
            public double EntryPrice { get; set; } = 0;
            public double ExitPrice { get; set; } = 0;
            public DateTime EntryTime { get; set; }
            public DateTime ExitTime { get; set; }
            public int Quantity { get; set; } = 0;
            public string OrderTag { get; set; } = "";
            public MarketPosition MarketPosition { get; set; } = MarketPosition.Flat; // Track if trade was long or short
            public string ExitReason { get; set; } = ""; // "TP1", "TP2", "SL", "TrailingSL", "VWAP", etc.
            public int TPLevelHit { get; set; } = 0; // Which TP level was hit (0 if SL)
            public double PnL { get; set; } = 0;
            public double TimeInTradeMinutes { get; set; } = 0;
        }

        // Drawdown trackers
        private double         _dailyPnlStart;
        private DateTimeOffset _dailyDrawdownTime;
        private bool           _dailyDrawdownBreached;

        // Daily stat structure
        private class DailyStat
        {
            public DateTime Date;
            public double   Pnl;
            public int      Trades;
        }

        // History
        private List<DailyStat> _dailyStats;
        private int             _dailyTradesStartCount;
        private int             _dailyEntryCount; // number of entry signals taken this session (for MaxTradesPerDay)

        // Embedded VWAP calculation (no separate indicator needed)
        private double _vwapCumulativePriceVolume;
        private double _vwapCumulativeVolume;
        private double _vwapCumulativePriceVolumeSquared;
        private DateTime _vwapSessionStart;
        private int _vwapLastProcessedBar = -1;
        private double _vwapLastBarPrice = 0;
        private double _vwapLastBarVolume = 0;
        
        // VWAP values (calculated each bar)
        private double _vwapValue = double.NaN;
        private double _vwapStdDev1Upper = double.NaN;
        private double _vwapStdDev1Lower = double.NaN;
        private double _vwapStdDev2Upper = double.NaN;
        private double _vwapStdDev2Lower = double.NaN;
        private double _vwapStdDev3Upper = double.NaN;
        private double _vwapStdDev3Lower = double.NaN;
        
        // VWAP plots for chart display
        private Series<double> _vwapPlot;
        private Series<double> _vwapStdDev1UpperPlot;
        private Series<double> _vwapStdDev1LowerPlot;
        private Series<double> _vwapStdDev2UpperPlot;
        private Series<double> _vwapStdDev2LowerPlot;
        private Series<double> _vwapStdDev3UpperPlot;
        private Series<double> _vwapStdDev3LowerPlot;

        private Dictionary<string, double> _entryPrices = new Dictionary<string, double>();

        // Discord webhook client
        private static readonly HttpClient _httpClient = new HttpClient();
        private string _lastSentTradeId = "";

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Name                         = "BananaAlgo";
                Calculate                    = Calculate.OnBarClose;
                IsOverlay                    = true;
                EntriesPerDirection          = 1;
                EntryHandling                = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = true;
                ExitOnSessionCloseSeconds    = 30;
                
                // Add VWAP plots for chart display (colors will be set in DataLoaded)
                AddPlot(Brushes.Orange, "VWAP");
                AddPlot(Brushes.Yellow, "StdDev1Upper");
                AddPlot(Brushes.Yellow, "StdDev1Lower");
                AddPlot(Brushes.Cyan, "StdDev2Upper");
                AddPlot(Brushes.Cyan, "StdDev2Lower");
                AddPlot(Brushes.Magenta, "StdDev3Upper");
                AddPlot(Brushes.Magenta, "StdDev3Lower");
                
                // Set Connection Loss Handling based on user parameter
                switch (ConnectionLossHandlingMode)
                {
                    case 0:
                        ConnectionLossHandling = ConnectionLossHandling.KeepRunning;
                        break;
                    case 1:
                        ConnectionLossHandling = ConnectionLossHandling.Recalculate;
                        break;
                    case 2:
                        ConnectionLossHandling = ConnectionLossHandling.StopStrategy;
                        break;
                    default:
                        ConnectionLossHandling = ConnectionLossHandling.Recalculate;
                        break;
                }
                
                DisconnectDelaySeconds = DisconnectDelaySecondsParam;
                RestartsWithinMinutes  = RestartsWithinMinutesParam;
                NumberRestartAttempts   = NumberRestartAttemptsParam;
            }
            else if (State == State.Configure)
            {
                // Force OnBarClose — locked here so the UI properties panel cannot override it.
                // This ensures live trading fills match backtests exactly (1:1 accuracy).
                // Trailing stops still update on every tick in live via OnMarketData.
                Calculate = Calculate.OnBarClose;
                
                VendorLicense("BananaOptions", "BananaAlgo",
                              "https://www.bananaoptions.com", "solaris.trading1@gmail.com");
                
                // Add 1-hour data series for RSI filter (only when RSI is enabled)
                if (UseRSIFilter)
                    AddDataSeries(BarsPeriodType.Minute, 60);
            }
            else if (State == State.DataLoaded)
            {
                // Log primary series so we can confirm bar type (e.g. 1-min). Entry time in real-time = when feed delivers bar close.
                if (BarsPeriods != null && BarsPeriods.Length > 0)
                    DebugPrint($"[BAR TYPE] Primary series: {BarsPeriods[0].BarsPeriodType}, Value={BarsPeriods[0].Value} (real-time entry time = when data feed delivers bar close)");
                _fastEma   = EMA(FastEMAPeriod);
                _slowEma   = EMA(SlowEMAPeriod);
                _atr       = ATR(ATRPeriod);
                _atrSmooth = EMA(_atr, ATRSmoothPeriod);
                _rangeEma  = EMA(RangeEMAPeriod);
                _adx       = ADX(ADXPeriod);
                _adxSmooth = EMA(_adx, ADXSmoothPeriod);
                
                // Initialize RSI on 1-hour timeframe (BarsArray[1]) - only when RSI filter is enabled
                if (UseRSIFilter && BarsArray.Length > 1)
                {
                    _rsi = RSI(Closes[1], RSIPeriod, 1);
                }

                AddChartIndicator(_fastEma);   _fastEma.Plots[0].Brush = Brushes.Cyan;   _fastEma.Plots[0].Width = 5;
                AddChartIndicator(_slowEma);   _slowEma.Plots[0].Brush = Brushes.Pink;   _slowEma.Plots[0].Width = 5;
                AddChartIndicator(_rangeEma);  _rangeEma.Plots[0].Brush = Brushes.White; _rangeEma.Plots[0].Width = 3;

                // Initialize VWAP plots
                _vwapPlot = Values[0];
                _vwapStdDev1UpperPlot = Values[1];
                _vwapStdDev1LowerPlot = Values[2];
                _vwapStdDev2UpperPlot = Values[3];
                _vwapStdDev2LowerPlot = Values[4];
                _vwapStdDev3UpperPlot = Values[5];
                _vwapStdDev3LowerPlot = Values[6];
                
                // Set VWAP plot properties using user-configurable colors
                Plots[0].Brush = VWAPColor;
                Plots[0].Width = 2;
                Plots[1].Brush = StdDev1Color;
                Plots[1].Width = 1;
                Plots[2].Brush = StdDev1Color;
                Plots[2].Width = 1;
                Plots[3].Brush = StdDev2Color;
                Plots[3].Width = 1;
                Plots[4].Brush = StdDev2Color;
                Plots[4].Width = 1;
                Plots[5].Brush = StdDev3Color;
                Plots[5].Width = 1;
                Plots[6].Brush = StdDev3Color;
                Plots[6].Width = 1;

                _dailyStats            = new List<DailyStat>();
                _dailyTradesStartCount = SystemPerformance.AllTrades.Count;

                // Initialize embedded VWAP calculation
                _vwapCumulativePriceVolume = 0;
                _vwapCumulativeVolume = 0;
                _vwapCumulativePriceVolumeSquared = 0;
                _vwapSessionStart = DateTime.MinValue;
                _vwapLastProcessedBar = -1;
                _vwapLastBarPrice = 0;
                _vwapLastBarVolume = 0;

                // Performance: cache objects that never change to avoid per-tick allocation
                int[] lookbacks = { FastEMAPeriod, SlowEMAPeriod, ATRPeriod, ATRSmoothPeriod, RangeEMAPeriod, ADXPeriod, ADXSmoothPeriod, 5 };
                _minBarsRequired = lookbacks.Max() + 10;

                _pnlBackground = new SolidColorBrush(System.Windows.Media.Color.FromArgb(245, 30, 30, 40));
                _pnlBackground.Freeze();
                _pnlFont = new SimpleFont("Segoe UI", 14);

                // Timezone conversion: times are always entered in EST.
                // Convert EST → chart timezone using minute-based offset (handles IST +5:30, etc.)
                int tzOffsetMinutes = GetTZOffsetMinutesFromEST(UserTimeZone);

                int startTotal   = StartHour * 60 + StartMinute + tzOffsetMinutes;
                int endTotal     = EndHour * 60 + EndMinute + tzOffsetMinutes;
                int lastEntTotal = LastEntryHour * 60 + LastEntryMinute + tzOffsetMinutes;

                // Normalize to 0–1439 (minutes in a day)
                startTotal   = ((startTotal % 1440) + 1440) % 1440;
                endTotal     = ((endTotal % 1440) + 1440) % 1440;
                lastEntTotal = ((lastEntTotal % 1440) + 1440) % 1440;

                _cachedStartTs   = TimeSpan.FromMinutes(startTotal);
                _cachedEndTs     = TimeSpan.FromMinutes(endTotal);
                _cachedLastEntry = TimeSpan.FromMinutes(lastEntTotal);
                _cachedBuildEnd  = _cachedStartTs.Add(TimeSpan.FromMinutes(RangeMinutes));
            }
            else if (State == State.Terminated)
            {
            }
        }

        // Performance helper: only prints when ShowDebug is enabled
        private void DebugPrint(string msg)
        {
            if (ShowDebug) Print(msg);
        }

        /// <summary>
        /// Returns the offset in total minutes from EST to the selected chart timezone.
        /// Positive = ahead of EST, negative = behind EST.
        /// Example: CST = -60 (1 hour behind EST), GMT = +300 (5 hours ahead).
        /// </summary>
        private int GetTZOffsetMinutesFromEST(NTChartTimezone tz)
        {
            switch (tz)
            {
                case NTChartTimezone.EST:  return 0;
                case NTChartTimezone.CST:  return -60;
                case NTChartTimezone.MST:  return -120;
                case NTChartTimezone.PST:  return -180;
                case NTChartTimezone.AKST: return -240;
                case NTChartTimezone.HST:  return -300;
                case NTChartTimezone.GMT:  return 300;
                case NTChartTimezone.BST:  return 360;
                case NTChartTimezone.CET:  return 360;
                case NTChartTimezone.CEST: return 420;
                case NTChartTimezone.EET:  return 420;
                case NTChartTimezone.EEST: return 480;
                case NTChartTimezone.MSK:  return 480;
                case NTChartTimezone.GST:  return 540;
                case NTChartTimezone.IST:  return 630;   // UTC+5:30 → +10h30m from EST
                case NTChartTimezone.ICT:  return 720;
                case NTChartTimezone.SGT:  return 780;
                case NTChartTimezone.JST:  return 840;
                case NTChartTimezone.AEST: return 900;
                case NTChartTimezone.AEDT: return 960;
                case NTChartTimezone.NZST: return 1020;
                case NTChartTimezone.NZDT: return 1080;
                default: return 0;
            }
        }

        protected override void OnMarketData(MarketDataEventArgs marketDataUpdate)
        {
            // Only trail on last-price ticks (skip bid/ask updates)
            if (marketDataUpdate.MarketDataType != MarketDataType.Last)
                return;

            // In real-time only: intrabar drawdown/profit target check (every tick) and trailing stops.
            // This ensures MaxDailyDrawdown and StopAfterProfitReached react as soon as the level is hit, not at bar close.
            if (State == State.Realtime)
            {
                if (CheckAndExitOnDailyLimits(marketDataUpdate.Price))
                    return;
                UpdateTrailingStops();
            }
        }

        /// <summary>
        /// Tick-level trailing stop updates (VWAP trail + ATR trail).
        /// Called once per bar from OnBarUpdate (backtests) and every tick from OnMarketData (live).
        /// </summary>
        private void UpdateTrailingStops()
        {
            if (Position.MarketPosition == MarketPosition.Flat || _orderTags == null || _orderTags.Count == 0)
                return;

            // --- VWAP Stop Loss Logic (continuously trails VWAP as stop loss) ---
            if (EnableVWAPEarlyExit)
            {
                double vwap = _vwapValue;
                
                foreach (var tag in _orderTags)
                {
                    if (_tradeResults.ContainsKey(tag) && _tradeResults[tag].IsComplete)
                        continue;
                    
                    double currentSL = _tradeSLPrices.ContainsKey(tag) ? _tradeSLPrices[tag] : _stopPrice;
                    
                    if (Position.MarketPosition == MarketPosition.Long)
                    {
                        bool hasBreakEven = _orderStopLossType.ContainsKey(tag) && !_orderStopLossType[tag];
                        double entryPrice = _entryPrices.ContainsKey(tag) ? _entryPrices[tag] : 0;
                        double breakEvenPrice = 0;
                        if (hasBreakEven && entryPrice > 0)
                            breakEvenPrice = entryPrice + (BreakEvenCushionTicks * TickSize);
                        
                        bool shouldUpdate = false;
                        if (hasBreakEven && breakEvenPrice > 0)
                            shouldUpdate = vwap > breakEvenPrice && vwap < Close[0];
                        else
                            shouldUpdate = vwap > currentSL && vwap < Close[0];
                        
                        if (shouldUpdate)
                        {
                            double effectiveSL = GetEffectiveStopPrice(vwap, Close[0]);
                            DebugPrint($"[VWAP SL] Long: Updating SL for {tag} from {currentSL:F2} to VWAP {vwap:F2} (effective: {effectiveSL:F2}) (market: {Close[0]:F2}){(hasBreakEven ? $" [Overriding break-even at {breakEvenPrice:F2}]" : "")}");
                            SetStopLoss(tag, CalculationMode.Price, effectiveSL, false);
                            _tradeSLPrices[tag] = effectiveSL;
                            if (_orderStopLossType.ContainsKey(tag))
                                _orderStopLossType[tag] = false;
                        }
                    }
                    else if (Position.MarketPosition == MarketPosition.Short)
                    {
                        bool hasBreakEven = _orderStopLossType.ContainsKey(tag) && !_orderStopLossType[tag];
                        double entryPrice = _entryPrices.ContainsKey(tag) ? _entryPrices[tag] : 0;
                        double breakEvenPrice = 0;
                        if (hasBreakEven && entryPrice > 0)
                            breakEvenPrice = entryPrice - (BreakEvenCushionTicks * TickSize);
                        
                        bool shouldUpdate = false;
                        if (hasBreakEven && breakEvenPrice > 0)
                            shouldUpdate = vwap < breakEvenPrice && vwap > Close[0];
                        else
                            shouldUpdate = vwap < currentSL && vwap > Close[0];
                        
                        if (shouldUpdate)
                        {
                            double effectiveSL = GetEffectiveStopPrice(vwap, Close[0]);
                            DebugPrint($"[VWAP SL] Short: Updating SL for {tag} from {currentSL:F2} to VWAP {vwap:F2} (effective: {effectiveSL:F2}) (market: {Close[0]:F2}){(hasBreakEven ? $" [Overriding break-even at {breakEvenPrice:F2}]" : "")}");
                            SetStopLoss(tag, CalculationMode.Price, effectiveSL, false);
                            _tradeSLPrices[tag] = effectiveSL;
                            if (_orderStopLossType.ContainsKey(tag))
                                _orderStopLossType[tag] = false;
                        }
                    }
                }
            }

            // --- ATR Trailing stop logic ---
            if (EnableTrailingSL && _isTrailingSLActive)
            {
                bool requiredTPHit = false;
                if (_requiredTPLevelForTrailing == 0)
                {
                    requiredTPHit = true;
                }
                else
                {
                    foreach (var tag in _orderTags)
                    {
                        if (_tradeResults.ContainsKey(tag) && _tradeResults[tag].IsComplete && _tradeResults[tag].IsWin)
                        {
                            int tpIdx = tag.IndexOf("TP_");
                            if (tpIdx >= 0 && int.TryParse(tag.Substring(tpIdx + 3), out int tpLevel))
                            {
                                if (tpLevel >= _requiredTPLevelForTrailing)
                                {
                                    requiredTPHit = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                
                if (requiredTPHit)
                {
                    double atr = _atr[0] * TrailingSLATRMultiplier;
                    double newStop = _stopPrice;
                    if (Position.MarketPosition == MarketPosition.Long)
                        newStop = Math.Max(_stopPrice, Close[0] - atr);
                    else if (Position.MarketPosition == MarketPosition.Short)
                        newStop = Math.Min(_stopPrice, Close[0] + atr);
                    
                    bool isValidStop = false;
                    if (Position.MarketPosition == MarketPosition.Long)
                        isValidStop = newStop < Close[0];
                    else if (Position.MarketPosition == MarketPosition.Short)
                        isValidStop = newStop > Close[0];
                    
                    if (newStop != _stopPrice && isValidStop)
                    {
                        DebugPrint($"[TRAILING SL] Updating stop from {_stopPrice:F2} to {newStop:F2} at {Time[0]} (market: {Close[0]:F2})");
                        _stopPrice = newStop;
                        foreach (var t in _orderTags)
                        {
                            if (!_tradeResults.ContainsKey(t) || !_tradeResults[t].IsComplete)
                            {
                                double effectiveSL = GetEffectiveStopPrice(_stopPrice, Close[0]);
                                SetStopLoss(t, CalculationMode.Price, effectiveSL, false);
                                _tradeSLPrices[t] = effectiveSL;
                                if (_orderStopLossType.ContainsKey(t))
                                    _orderStopLossType[t] = false;
                            }
                        }
                    }
                    else if (newStop != _stopPrice && !isValidStop)
                    {
                        DebugPrint($"[TRAILING SL] Skipping invalid stop price {newStop:F2} (market: {Close[0]:F2}), keeping current {_stopPrice:F2}");
                    }
                }
                else
                {
                    DebugPrint($"[DEBUG] Trailing SL is enabled but required TP level {_requiredTPLevelForTrailing} not yet hit");
                }
            }
        }

        /// <summary>
        /// Evaluates entry conditions and reverse-on-opposite-signal logic.
        /// Shared between bar-close (primary series) and tick-level processing.
        /// Uses indicator values from the primary series' last bar close + the supplied price/time.
        /// </summary>
        private void EvaluateEntrySignals(double price, DateTime time)
        {
            TimeSpan now = time.TimeOfDay;

            // ORB gate: can't enter if range not locked yet
            if (RequireORB && !_rangeLocked) return;

            bool orbConditionsMet = RequireORB ? (_rangeLocked && _hasBrokenOut) : true;

            // LastEntryHour check: Handle both normal and overnight sessions
            bool withinLastEntryWindow;
            if (_cachedStartTs < _cachedEndTs)
            {
                withinLastEntryWindow = now <= _cachedLastEntry;
            }
            else
            {
                if (now >= _cachedStartTs)
                    withinLastEntryWindow = (_cachedLastEntry >= _cachedStartTs) ? (now <= _cachedLastEntry) : true;
                else
                    withinLastEntryWindow = now <= _cachedLastEntry;
            }

            // Check delay after loss
            bool canEnterAfterLoss = true;
            if (DelayAfterLossMinutes > 0 && _lastLossTime != DateTime.MinValue)
            {
                if ((time - _lastLossTime).TotalMinutes < DelayAfterLossMinutes)
                    canEnterAfterLoss = false;
            }

            // Indicator-derived values (from primary series last bar close)
            double fastEmaSlope   = _fastEma[0] - _fastEma[1];
            double slowEmaSlope   = _slowEma[0] - _slowEma[1];
            double slopeThreshold = EMASlopeThreshold * TickSize;
            bool withinVWAP2StdDev = UseVWAPStdDevFilter
                ? (price <= _vwapStdDev2Upper && price >= _vwapStdDev2Lower) : true;

            // --- New entry ---
            if (orbConditionsMet && Position.MarketPosition == MarketPosition.Flat && withinLastEntryWindow && canEnterAfterLoss)
            {
                bool above      = RequireORB ? (price > _rangeHigh) : false;
                bool below      = RequireORB ? (price < _rangeLow)  : false;
                bool rangeAbove = RequireORB ? (_rangeEma[0] > _rangeHigh) : false;
                bool rangeBelow = RequireORB ? (_rangeEma[0] < _rangeLow)  : false;

                double vwap         = _vwapValue;
                bool priceAboveVWAP = price > vwap;
                bool priceBelowVWAP = price < vwap;

                bool fastEmaSlopeLongOK  = fastEmaSlope > slopeThreshold;
                bool fastEmaSlopeShortOK = fastEmaSlope < -slopeThreshold;
                bool slowEmaSlopeLongOK  = slowEmaSlope > slopeThreshold;
                bool slowEmaSlopeShortOK = slowEmaSlope < -slopeThreshold;
                bool emaSlopeLongOK      = fastEmaSlopeLongOK  && slowEmaSlopeLongOK;
                bool emaSlopeShortOK     = fastEmaSlopeShortOK && slowEmaSlopeShortOK;
                bool bullishEmaZone      = _fastEma[0] > _slowEma[0];
                bool bearishEmaZone      = _fastEma[0] < _slowEma[0];

                bool canTrade = false;
                if (!RequireORB)
                    canTrade = true;
                else if (AllowTradingInRangeAfterBreak)
                    canTrade = true;
                else
                    canTrade = above || below;

                if (canTrade)
                {
                    bool adxOK       = UseADXFilter ? (_adxSmooth[0] >= ADXMinimum) : true;
                    bool longVWAPOK  = AllowReversalTrades ? true : priceAboveVWAP;
                    bool shortVWAPOK = AllowReversalTrades ? true : priceBelowVWAP;

                    bool rsiOK = true;
                    if (UseRSIFilter && _rsi != null && BarsArray.Length > 1)
                    {
                        int rsiBarIndex = CurrentBars[1];
                        if (rsiBarIndex >= 0 && !double.IsNaN(_rsi[0]))
                            rsiOK = true;
                        else
                            rsiOK = false;
                    }

                    if (!RequireORB)
                    {
                        bool longRSIOK  = !UseRSIFilter || (_rsi != null && !double.IsNaN(_rsi[0]) && _rsi[0] >= LongMinimumRSI);
                        bool shortRSIOK = !UseRSIFilter || (_rsi != null && !double.IsNaN(_rsi[0]) && _rsi[0] <= ShortMaximumRSI);
                        if (adxOK && longVWAPOK && withinVWAP2StdDev && emaSlopeLongOK && bullishEmaZone && rsiOK && longRSIOK)
                            EnterEntry(true);
                        else if (adxOK && shortVWAPOK && withinVWAP2StdDev && emaSlopeShortOK && bearishEmaZone && rsiOK && shortRSIOK)
                            EnterEntry(false);
                    }
                    else if (AllowTradingInRangeAfterBreak)
                    {
                        bool longRSIOK  = !UseRSIFilter || (_rsi != null && !double.IsNaN(_rsi[0]) && _rsi[0] >= LongMinimumRSI);
                        bool shortRSIOK = !UseRSIFilter || (_rsi != null && !double.IsNaN(_rsi[0]) && _rsi[0] <= ShortMaximumRSI);
                        if (adxOK && longVWAPOK && withinVWAP2StdDev && emaSlopeLongOK && bullishEmaZone && rsiOK && longRSIOK)
                            EnterEntry(true);
                        else if (adxOK && shortVWAPOK && withinVWAP2StdDev && emaSlopeShortOK && bearishEmaZone && rsiOK && shortRSIOK)
                            EnterEntry(false);
                    }
                    else
                    {
                        bool longRSIOK  = !UseRSIFilter || (_rsi != null && !double.IsNaN(_rsi[0]) && _rsi[0] >= LongMinimumRSI);
                        bool shortRSIOK = !UseRSIFilter || (_rsi != null && !double.IsNaN(_rsi[0]) && _rsi[0] <= ShortMaximumRSI);
                        if (adxOK && above && rangeAbove && longVWAPOK && withinVWAP2StdDev && emaSlopeLongOK && bullishEmaZone && rsiOK && longRSIOK)
                            EnterEntry(true);
                        else if (adxOK && below && rangeBelow && shortVWAPOK && withinVWAP2StdDev && emaSlopeShortOK && bearishEmaZone && rsiOK && shortRSIOK)
                            EnterEntry(false);
                    }
                }
            }

            // --- Exit/Reverse on Opposite Signal logic ---
            if (ReverseOnOppositeSignal && Position.MarketPosition != MarketPosition.Flat)
            {
                bool tp1Hit = false;
                if (_currentTradeTags != null)
                {
                    foreach (var tag in _currentTradeTags)
                    {
                        if (_tradeResults.ContainsKey(tag) && _tradeResults[tag].IsWin)
                        {
                            if (tag.Contains("TP_1"))
                            {
                                tp1Hit = true;
                                break;
                            }
                        }
                    }
                }
                if (!tp1Hit)
                {
                    double vwap         = _vwapValue;
                    bool priceAboveVWAP = price > vwap;
                    bool priceBelowVWAP = price < vwap;
                    bool withinVWAP2StdDevOpp = UseVWAPStdDevFilter
                        ? (price <= _vwapStdDev2Upper && price >= _vwapStdDev2Lower) : true;
                    bool emaSlopeLongOKOpp  = (fastEmaSlope > slopeThreshold)  && (slowEmaSlope > slopeThreshold);
                    bool emaSlopeShortOKOpp = (fastEmaSlope < -slopeThreshold) && (slowEmaSlope < -slopeThreshold);
                    bool bullishEmaZone = _fastEma[0] > _slowEma[0];
                    bool bearishEmaZone = _fastEma[0] < _slowEma[0];
                    bool above      = RequireORB && (price > _rangeHigh);
                    bool below      = RequireORB && (price < _rangeLow);
                    bool rangeAbove = RequireORB ? (_rangeEma[0] > _rangeHigh) : false;
                    bool rangeBelow = RequireORB ? (_rangeEma[0] < _rangeLow)  : false;
                    bool canTrade   = !RequireORB || AllowTradingInRangeAfterBreak || (above || below);
                    bool adxOKOpp       = UseADXFilter ? (_adxSmooth[0] >= ADXMinimum) : true;
                    bool longVWAPOKOpp  = AllowReversalTrades ? true : priceAboveVWAP;
                    bool shortVWAPOKOpp = AllowReversalTrades ? true : priceBelowVWAP;

                    bool rsiOKOpp = true;
                    if (UseRSIFilter && _rsi != null && BarsArray.Length > 1)
                    {
                        int rsiBarIndex = CurrentBars[1];
                        if (rsiBarIndex >= 0 && !double.IsNaN(_rsi[0]))
                            rsiOKOpp = true;
                        else
                            rsiOKOpp = false;
                    }

                    bool oppositeSignal = false;
                    if (Position.MarketPosition == MarketPosition.Long)
                    {
                        if (canTrade)
                        {
                            bool shortRSIOKOpp = !UseRSIFilter || (_rsi != null && !double.IsNaN(_rsi[0]) && _rsi[0] <= ShortMaximumRSI);
                            if (!RequireORB)
                            {
                                if (adxOKOpp && shortVWAPOKOpp && withinVWAP2StdDevOpp && emaSlopeShortOKOpp && bearishEmaZone && rsiOKOpp && shortRSIOKOpp)
                                    oppositeSignal = true;
                            }
                            else if (AllowTradingInRangeAfterBreak)
                            {
                                if (adxOKOpp && shortVWAPOKOpp && withinVWAP2StdDevOpp && emaSlopeShortOKOpp && bearishEmaZone && rsiOKOpp && shortRSIOKOpp)
                                    oppositeSignal = true;
                            }
                            else
                            {
                                if (adxOKOpp && below && rangeBelow && shortVWAPOKOpp && withinVWAP2StdDevOpp && emaSlopeShortOKOpp && bearishEmaZone && rsiOKOpp && shortRSIOKOpp)
                                    oppositeSignal = true;
                            }
                        }
                    }
                    else if (Position.MarketPosition == MarketPosition.Short)
                    {
                        if (canTrade)
                        {
                            bool longRSIOKOpp = !UseRSIFilter || (_rsi != null && !double.IsNaN(_rsi[0]) && _rsi[0] >= LongMinimumRSI);
                            if (!RequireORB)
                            {
                                if (adxOKOpp && longVWAPOKOpp && withinVWAP2StdDevOpp && emaSlopeLongOKOpp && bullishEmaZone && rsiOKOpp && longRSIOKOpp)
                                    oppositeSignal = true;
                            }
                            else if (AllowTradingInRangeAfterBreak)
                            {
                                if (adxOKOpp && longVWAPOKOpp && withinVWAP2StdDevOpp && emaSlopeLongOKOpp && bullishEmaZone && rsiOKOpp && longRSIOKOpp)
                                    oppositeSignal = true;
                            }
                            else
                            {
                                if (adxOKOpp && above && rangeAbove && longVWAPOKOpp && withinVWAP2StdDevOpp && emaSlopeLongOKOpp && bullishEmaZone && rsiOKOpp && longRSIOKOpp)
                                    oppositeSignal = true;
                            }
                        }
                    }
                    if (oppositeSignal)
                    {
                        if (ReverseOnOppositeSignal)
                        {
                            DebugPrint($"[REVERSE] Opposite signal detected. Exiting current position and entering opposite direction.");
                            ExitPosition("ReverseOnOppositeSignal");
                            EnterEntry(Position.MarketPosition == MarketPosition.Long ? false : true);
                        }
                    }
                }
            }
        }

        // Embedded VWAP calculation method
        private void CalculateVWAP()
        {
            if (CurrentBar < 0)
            {
                _vwapValue = double.NaN;
                _vwapStdDev2Upper = double.NaN;
                _vwapStdDev2Lower = double.NaN;
                return;
            }

            DateTime currentTime = Time[0];
            bool shouldReset = false;
            DateTime expectedSessionStart;
            
            // VWAP resets at configured StartHour:StartMinute
            TimeSpan currentTimeOfDay = currentTime.TimeOfDay;
            // Determine the expected session start time based on current time
            if (currentTimeOfDay >= _cachedStartTs)
            {
                expectedSessionStart = currentTime.Date.Add(_cachedStartTs);
            }
            else
            {
                expectedSessionStart = currentTime.Date.AddDays(-1).Add(_cachedStartTs);
            }
            
            // Reset if we haven't started a session yet, or if we've crossed into a new session
            if (_vwapSessionStart == DateTime.MinValue)
            {
                shouldReset = true;
                _vwapSessionStart = expectedSessionStart;
            }
            else if (_vwapSessionStart != expectedSessionStart)
            {
                shouldReset = true;
                _vwapSessionStart = expectedSessionStart;
            }
            
            if (shouldReset)
            {
                _vwapCumulativePriceVolume = 0;
                _vwapCumulativeVolume = 0;
                _vwapCumulativePriceVolumeSquared = 0;
                _vwapLastProcessedBar = -1;
                _vwapLastBarPrice = 0;
                _vwapLastBarVolume = 0;
            }

            // Track if this is a new bar (not just a real-time update)
            bool isNewBar = CurrentBar != _vwapLastProcessedBar;
            
            double typicalPrice = (High[0] + Low[0] + Close[0]) / 3.0;
            double volume = Volume[0];
            
            if (volume == 0)
                volume = 1;
            
            if (isNewBar)
            {
                _vwapCumulativePriceVolume += typicalPrice * volume;
                _vwapCumulativeVolume += volume;
                _vwapCumulativePriceVolumeSquared += typicalPrice * typicalPrice * volume;
                _vwapLastBarPrice = typicalPrice;
                _vwapLastBarVolume = volume;
                _vwapLastProcessedBar = CurrentBar;
            }
            else
            {
                double currentPrice = Close[0];
                _vwapCumulativePriceVolume = _vwapCumulativePriceVolume - (_vwapLastBarPrice * _vwapLastBarVolume) + (currentPrice * _vwapLastBarVolume);
                _vwapCumulativePriceVolumeSquared = _vwapCumulativePriceVolumeSquared - (_vwapLastBarPrice * _vwapLastBarPrice * _vwapLastBarVolume) + (currentPrice * currentPrice * _vwapLastBarVolume);
                _vwapLastBarPrice = currentPrice;
            }
            
            // Calculate VWAP
            double vwap;
            if (_vwapCumulativeVolume > 0)
            {
                vwap = _vwapCumulativePriceVolume / _vwapCumulativeVolume;
            }
            else
            {
                vwap = typicalPrice;
            }
            
            _vwapValue = vwap;

            // Calculate variance and standard deviation
            double expectedXSquared;
            if (_vwapCumulativeVolume > 0)
            {
                expectedXSquared = _vwapCumulativePriceVolumeSquared / _vwapCumulativeVolume;
            }
            else
            {
                expectedXSquared = typicalPrice * typicalPrice;
            }
            
            double variance = expectedXSquared - (vwap * vwap);
            if (variance < 0)
                variance = 0;

            double stdDev = Math.Sqrt(variance);
            if (double.IsNaN(stdDev) || double.IsInfinity(stdDev))
                stdDev = 0;

            // Set standard deviation bands (1, 2, and 3 standard deviations)
            _vwapStdDev1Upper = vwap + stdDev;
            _vwapStdDev1Lower = vwap - stdDev;
            _vwapStdDev2Upper = vwap + (2 * stdDev);
            _vwapStdDev2Lower = vwap - (2 * stdDev);
            _vwapStdDev3Upper = vwap + (3 * stdDev);
            _vwapStdDev3Lower = vwap - (3 * stdDev);
            
            // Update plot values for chart display (skip when no chart)
            if (ChartControl != null && _vwapPlot != null)
            {
                _vwapPlot[0] = vwap;
                _vwapStdDev1UpperPlot[0] = _vwapStdDev1Upper;
                _vwapStdDev1LowerPlot[0] = _vwapStdDev1Lower;
                _vwapStdDev2UpperPlot[0] = _vwapStdDev2Upper;
                _vwapStdDev2LowerPlot[0] = _vwapStdDev2Lower;
                _vwapStdDev3UpperPlot[0] = _vwapStdDev3Upper;
                _vwapStdDev3LowerPlot[0] = _vwapStdDev3Lower;
            }
        }

        /// <summary>
        /// Checks daily loss and profit target against limits; exits position and sets flags if breached.
        /// Called from OnBarUpdate (bar close) and from OnMarketData (every tick in Realtime) for intrabar reaction.
        /// </summary>
        /// <param name="markToMarketPrice">Price used for unrealized PnL (e.g. Close[0] in OnBarUpdate, tick price in OnMarketData).</param>
        /// <returns>True if we breached and called ExitPosition (caller should return).</returns>
        private bool CheckAndExitOnDailyLimits(double markToMarketPrice)
        {
            if (Position.MarketPosition == MarketPosition.Flat || CurrentBar <= 0)
                return false;
            double realizedPnL = SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit - _dailyPnlStart;
            double unrealizedPnL = Position.GetUnrealizedProfitLoss(PerformanceUnit.Currency, markToMarketPrice);
            double totalPnL = realizedPnL + unrealizedPnL;
            double dailyLoss = -Math.Min(0, totalPnL);
            if (dailyLoss >= MaxDailyDrawdown && !_dailyDrawdownBreached)
            {
                _dailyDrawdownBreached = true;
                DebugPrint($"[REALTIME DRAWDOWN] Daily loss limit breached mid-trade! Loss: ${dailyLoss:F2} >= Max: ${MaxDailyDrawdown:F2} (Realized: ${realizedPnL:F2}, Unrealized: ${unrealizedPnL:F2})");
                ExitPosition("MaxDailyLoss_Realtime");
                return true;
            }
            if (StopAfterProfitReached > 0 && !_profitTargetReached)
            {
                double totalProfit = Math.Max(0, totalPnL);
                if (totalProfit >= StopAfterProfitReached)
                {
                    _profitTargetReached = true;
                    DebugPrint($"[REALTIME PROFIT TARGET] Daily profit target reached mid-trade! Profit: ${totalProfit:F2} >= Target: ${StopAfterProfitReached:F2} (Realized: ${realizedPnL:F2}, Unrealized: ${unrealizedPnL:F2})");
                    ExitPosition("ProfitTarget_Realtime");
                    return true;
                }
            }
            return false;
        }

        /// <summary>
        /// Price at which session PnL would equal -MaxDailyDrawdown (realized + unrealized).
        /// Used to combine with strategy stop so only the tighter stop is applied (no double-SL in a dump).
        /// </summary>
        private double GetDailyLossStopPrice()
        {
            if (Position.MarketPosition == MarketPosition.Flat || Position.Quantity <= 0)
                return double.NaN;
            double pointValue = Instrument.MasterInstrument.PointValue;
            if (pointValue <= 0)
                return double.NaN;
            double realizedPnL = SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit - _dailyPnlStart;
            double unrealizedNeeded = -MaxDailyDrawdown - realizedPnL;
            double avgPrice = Position.AveragePrice;
            int qty = Position.Quantity;
            double price;
            if (Position.MarketPosition == MarketPosition.Long)
                price = avgPrice + unrealizedNeeded / (pointValue * qty);
            else
                price = avgPrice - unrealizedNeeded / (pointValue * qty);
            if (TickSize > 0)
                price = Math.Round(price / TickSize) * TickSize;
            if (price <= 0)
                return double.NaN;
            return price;
        }

        /// <summary>
        /// Returns the tighter of strategy stop and daily-loss stop (one combined stop, no double fill).
        /// Long: higher stop = tighter; Short: lower stop = tighter.
        /// </summary>
        /// <param name="strategyStopPrice">Current strategy stop (initial, trailing, VWAP, or BE).</param>
        /// <param name="currentPrice">Market price used to validate daily-loss stop is still in front of price.</param>
        private double GetEffectiveStopPrice(double strategyStopPrice, double currentPrice)
        {
            if (Position.MarketPosition == MarketPosition.Flat || Position.Quantity <= 0 || _dailyDrawdownBreached)
                return strategyStopPrice;
            double dailyLossPrice = GetDailyLossStopPrice();
            if (double.IsNaN(dailyLossPrice))
                return strategyStopPrice;
            double effective;
            if (Position.MarketPosition == MarketPosition.Long)
            {
                if (dailyLossPrice >= currentPrice)
                    effective = strategyStopPrice;
                else
                    effective = Math.Max(strategyStopPrice, dailyLossPrice);
            }
            else
            {
                if (dailyLossPrice <= currentPrice)
                    effective = strategyStopPrice;
                else
                    effective = Math.Min(strategyStopPrice, dailyLossPrice);
            }
            if (effective <= 0)
                return strategyStopPrice;
            return effective;
        }

        protected override void OnBarUpdate()
        {
            // Only process strategy logic on primary series (skip 60-min RSI series)
            if (BarsInProgress != 0)
                return;
            
            // --- Drawdown & Profit Target Check (OnBarUpdate = bar close; in Realtime also run on every tick via OnMarketData) ---
            if (CheckAndExitOnDailyLimits(Close[0]))
                return;
            
            // Reset drawdown/profit flags on new session so the next day can trade
            if (Bars.IsFirstBarOfSession)
            {
                if (_dailyDrawdownBreached)
                    DebugPrint($"[SESSION RESET] Clearing daily drawdown breach flag for new session");
                if (_profitTargetReached)
                    DebugPrint($"[SESSION RESET] Clearing profit target reached flag for new session");
                _dailyDrawdownBreached = false;
                _profitTargetReached = false;
            }
            
            // If drawdown or profit target already breached, block all further processing
            if (_dailyDrawdownBreached || (StopAfterProfitReached > 0 && _profitTargetReached))
                return;
            
            // Robust guard: check both CurrentBar and CurrentBars[BarsInProgress] (uses cached _minBarsRequired)
            if (CurrentBar < _minBarsRequired || CurrentBars[BarsInProgress] < _minBarsRequired) return;

            // Null checks for all indicators
            if (_fastEma == null || _slowEma == null || _rangeEma == null || _atr == null || _atrSmooth == null || _adx == null || _adxSmooth == null)
                return;
            
            // RSI null check (only if RSI filter is enabled)
            if (UseRSIFilter && _rsi == null)
                return;

            // Calculate VWAP values (embedded calculation)
            CalculateVWAP();
            
            // VWAP readiness check
            if (double.IsNaN(_vwapValue) || double.IsNaN(_vwapStdDev2Upper) || double.IsNaN(_vwapStdDev2Lower))
                return;

            // Enforce bar-close only for entry and bar-level logic. If Calculate is ever OnEachTick in real-time, we still enter only when the new bar forms.
            if (!IsFirstTickOfBar)
                return;

            // --- Break-Even Stop Loss Check (for historical data gap protection) ---
            // In historical backtesting, if break-even is set and price gaps past it, manually verify and ensure stop fires
            // This addresses the issue where break-even stops might not fire if price gaps past the level
            if (EnableBreakEvenSL && _breakEvenApplied && Position.MarketPosition != MarketPosition.Flat && _orderTags != null && _orderTags.Count > 0)
            {
                // Check all active contracts to see if any break-even stop was breached
                bool beBreached = false;
                double breachedBEPrice = 0;
                string breachedTag = "";
                
                foreach (var tag in _orderTags)
                {
                    // Skip completed contracts
                    if (_tradeResults.ContainsKey(tag) && _tradeResults[tag].IsComplete)
                        continue;
                    
                    // Check if this contract has a break-even stop (marked as non-initial stop)
                    if (_orderStopLossType.ContainsKey(tag) && !_orderStopLossType[tag] && _tradeSLPrices.ContainsKey(tag))
                    {
                        double beStopPrice = _tradeSLPrices[tag];
                        double entryPrice = _entryPrices.ContainsKey(tag) ? _entryPrices[tag] : 0;
                        
                        // Only check if entry price is valid (indicates this is a break-even, not initial stop)
                        if (entryPrice > 0)
                        {
                            if (Position.MarketPosition == MarketPosition.Long)
                            {
                                // For longs: break-even stop is below entry, check if Low[0] touched or went below it
                                if (Low[0] <= beStopPrice)
                                {
                                    beBreached = true;
                                    breachedBEPrice = beStopPrice;
                                    breachedTag = tag;
                                    DebugPrint($"[BREAKEVEN CHECK] Long break-even breached at {beStopPrice:F2} (Low: {Low[0]:F2}, Entry: {entryPrice:F2}, Tag: {tag})");
                                    break; // Found a breach, no need to check others
                                }
                            }
                            else if (Position.MarketPosition == MarketPosition.Short)
                            {
                                // For shorts: break-even stop is above entry, check if High[0] touched or went above it
                                if (High[0] >= beStopPrice)
                                {
                                    beBreached = true;
                                    breachedBEPrice = beStopPrice;
                                    breachedTag = tag;
                                    DebugPrint($"[BREAKEVEN CHECK] Short break-even breached at {beStopPrice:F2} (High: {High[0]:F2}, Entry: {entryPrice:F2}, Tag: {tag})");
                                    break; // Found a breach, no need to check others
                                }
                            }
                        }
                    }
                }
                
                // If break-even was breached, check if we need to manually trigger exit
                // In historical data, if price gaps past the stop, we need to ensure the stop fires
                if (beBreached && Position.MarketPosition != MarketPosition.Flat)
                {
                    // Check if there's an active stop loss order at the break-even price
                    bool correctBEStopFound = false;
                    foreach (Order order in Account.Orders)
                    {
                        if (order != null && order.Name.ToUpper().Contains("STOP LOSS") && 
                            order.OrderState != OrderState.Filled && order.OrderState != OrderState.Cancelled)
                        {
                            // Check if this stop is at or near the break-even price (within 1 tick)
                            double stopPriceDiff = Math.Abs(order.StopPrice - breachedBEPrice);
                            if (stopPriceDiff <= TickSize)
                            {
                                correctBEStopFound = true;
                                DebugPrint($"[BREAKEVEN CHECK] Found break-even stop loss order: {order.Name}, State: {order.OrderState}, Price: {order.StopPrice}");
                                break;
                            }
                            else
                            {
                                DebugPrint($"[BREAKEVEN CHECK] Found stop loss order but at wrong price: {order.StopPrice:F2} (expected BE: {breachedBEPrice:F2})");
                            }
                        }
                    }
                    
                    // If no correct break-even stop found but break-even was breached, manually trigger exit
                    // This handles cases where:
                    // 1. Original stop loss is still active and fires instead of break-even
                    // 2. Break-even stop wasn't set properly
                    // 3. Historical data gap issue where stops don't fire when price gaps past them
                    if (!correctBEStopFound)
                    {
                        DebugPrint($"[BREAKEVEN GAP FIX] Break-even level {breachedBEPrice:F2} was breached but correct stop not found. Manually triggering exit.");
                        DebugPrint($"[BREAKEVEN GAP FIX] Market: {Close[0]:F2}, Position: {Position.MarketPosition}, Quantity: {Position.Quantity}");
                        
                        // Cancel any existing stop loss orders that aren't at break-even price
                        foreach (Order order in Account.Orders)
                        {
                            if (order != null && order.Name.ToUpper().Contains("STOP LOSS") && 
                                order.OrderState != OrderState.Filled && order.OrderState != OrderState.Cancelled)
                            {
                                double stopPriceDiff = Math.Abs(order.StopPrice - breachedBEPrice);
                                if (stopPriceDiff > TickSize) // This is not the break-even stop
                                {
                                    CancelOrder(order);
                                    DebugPrint($"[BREAKEVEN GAP FIX] Cancelled incorrect stop loss at {order.StopPrice:F2}");
                                }
                            }
                        }
                        
                        // Manually exit at the break-even price to simulate the stop firing
                        // Mark all remaining contracts as complete with break-even exit
                        foreach (var tag in _orderTags.ToList()) // Use ToList() to avoid modification during iteration
                        {
                            if (!_tradeResults.ContainsKey(tag) || !_tradeResults[tag].IsComplete)
                            {
                                if (_tradeResults.ContainsKey(tag))
                                {
                                    _tradeResults[tag].IsComplete = true;
                                    _tradeResults[tag].IsLoss = true; // Break-even with cushion is a small loss
                                    _tradeResults[tag].ExitPrice = breachedBEPrice;
                                    _tradeResults[tag].ExitTime = Time[0];
                                }
                            }
                        }
                        
                        // Exit the entire position
                        if (Position.MarketPosition == MarketPosition.Long)
                            ExitLong("BreakEvenGapFix");
                        else if (Position.MarketPosition == MarketPosition.Short)
                            ExitShort("BreakEvenGapFix");
                    }
                }
            }

            // --- Trailing stops (VWAP + ATR) — runs once per bar here; tick-level in OnMarketData for live ---
            UpdateTrailingStops();

            // Always-in-scope calculations for use throughout the method
            double fastEmaSlope = _fastEma[0] - _fastEma[1];
			double slowEmaSlope = _slowEma[0] - _slowEma[1];
            double slopeThreshold = EMASlopeThreshold * TickSize;
            double vwapUpper2 = _vwapStdDev2Upper;
            double vwapLower2 = _vwapStdDev2Lower;
            // Use VWAP StdDev filter only if enabled, otherwise always allow (set to true)
            bool withinVWAP2StdDev = UseVWAPStdDevFilter ? (Close[0] <= vwapUpper2 && Close[0] >= vwapLower2) : true;

            // --- Session start: record yesterday, reset trackers ---
            if (Bars.IsFirstBarOfSession)
            {
                double cum           = SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit;
                int    totalTrades   = SystemPerformance.AllTrades.Count;
                int    yTrades       = totalTrades - _dailyTradesStartCount;
                double yPnl          = cum - _dailyPnlStart;

                _dailyStats.Add(new DailyStat {
                    Date   = Time[0].Date.AddDays(-1),
                    Pnl    = yPnl,
                    Trades = yTrades
                });
                if (_dailyStats.Count > 5)
                    _dailyStats.RemoveAt(0);

                // reset all
                _dailyPnlStart            = cum;
                _dailyTradesStartCount    = totalTrades;
                _dailyEntryCount          = 0;
                _dailyDrawdownTime        = Time[0];
                _dailyDrawdownBreached    = false;

                if (RequireORB)
                {
                    _rangeHigh       = double.MinValue;
                    _rangeLow        = double.MaxValue;
                    _rangeActive     = false;
                    _rangeLocked     = false;
                    _rangeStartBar   = -1;
                    _rangeTag        = Time[0].Date.ToString("yyyyMMdd");
                    _hasBrokenOut    = false;
                }
                // If TrailingSLAtTPLevel is 0, activate trailing immediately; otherwise wait for TP level
                _isTrailingSLActive = (EnableTrailingSL && TrailingSLAtTPLevel == 0) ? true : false;
                _orderTags.Clear();
                _requiredTPLevelForTrailing = TrailingSLAtTPLevel; // Set the required TP level for trailing (0 = immediate)
                
                // Reset consecutive loss tracking
                _consecutiveLosses = 0;
                _lastLossTime = DateTime.MinValue; // Reset last loss time at session start
                _consecutiveLossStopActive = false;
                _profitTargetReached = false; // Reset profit target flag
                _breakEvenApplied = false; // Reset break-even flag
                _orderStopLossType.Clear();
                _tradeResults.Clear();
                _currentTradeTags.Clear();
                _currentTradeLost = false;
                _tradeEntryTimes.Clear();
                _tradeEntryPrices.Clear();
                _entryFillReceived.Clear();
                _reversedTrades.Clear();
                _tradeEntryBars.Clear(); // Clear entry bars for new session
                _tradeTPPrices.Clear();
                _tradeSLPrices.Clear();
                _vwapExitPending = false; // Reset VWAP exit flag
            }

            // --- Draw PnL box (only when chart is visible and only on bar close to avoid per-tick overhead) ---
            if (ChartControl != null && IsFirstTickOfBar)
            {
                string pnlText = "═══════════════════════════\n";
                pnlText += "      BananaAlgo\n";
                pnlText += "═══════════════════════════\n\n";
                
                pnlText += $"{Instrument.FullName}\n\n";
                
                pnlText += "PnL Last 5 Days:\n";
                foreach (var s in _dailyStats)
                {
                    if (s.Trades > 0)
                    {
                        string pnlValue = s.Pnl >= 0 ? $"+{s.Pnl:C2}" : $"{s.Pnl:C2}";
                        pnlText += $"  {s.Date:MM/dd}: {pnlValue}\n";
                    }
                }

                int todayTrades = SystemPerformance.AllTrades.Count - _dailyTradesStartCount;
                if (todayTrades > 0)
                {
                    double r = SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit - _dailyPnlStart;
                    double u = Position.GetUnrealizedProfitLoss(PerformanceUnit.Currency, Close[0]);
                    double todayPnL = r + u;
                    string todayValue = todayPnL >= 0 ? $"+{todayPnL:C2}" : $"{todayPnL:C2}";
                    pnlText += $"  {Time[0]:MM/dd}: {todayValue}";
                }

                // Add consecutive loss display
                if (EnableConsecutiveLossStop)
                {
                    pnlText += $"\n\nConsecutive Losses: {_consecutiveLosses}/{MaxConsecutiveLosses}";
                    if (_consecutiveLossStopActive)
                        pnlText += "\n[STOPPED]";
                    
                    // Add current trade status
                    if (_currentTradeTags != null && _currentTradeTags.Count > 0)
                    {
                        int completedTrades = 0;
                        int totalTrades = _currentTradeTags.Count;
                        foreach (var tag in _currentTradeTags)
                        {
                            if (_tradeResults.ContainsKey(tag) && _tradeResults[tag].IsComplete)
                                completedTrades++;
                        }
                        double progressPercent = totalTrades > 0 ? (completedTrades * 100.0 / totalTrades) : 0;
                        pnlText += $"\nCurrent Trade: {completedTrades}/{totalTrades} ({progressPercent:F0}%)";
                    }
                }
                
                // Add profit target display
                if (StopAfterProfitReached > 0)
                {
                    double currentProfit = SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit - _dailyPnlStart + 
                                         Position.GetUnrealizedProfitLoss(PerformanceUnit.Currency, Close[0]);
                    double progressPercent = StopAfterProfitReached > 0 ? (currentProfit / StopAfterProfitReached * 100.0) : 0;
                    pnlText += $"\n\nProfit Target: ${currentProfit:F2} / ${StopAfterProfitReached:F2} ({progressPercent:F0}%)";
                    if (_profitTargetReached)
                        pnlText += "\n[PROFIT TARGET REACHED]";
                }

                // Use cached background brush and font (avoids per-tick GDI allocation)
                Draw.TextFixed(this, "PnLBox", pnlText, TextPosition.TopRight, Brushes.White, _pnlFont, Brushes.DarkSlateBlue, _pnlBackground, 100);
            }

            // --- Range / MACD / entry logic ---
            TimeSpan now = Time[0].TimeOfDay;

            // drawdown check
            if (_dailyDrawdownBreached) return;

            // Consecutive loss check
            if (EnableConsecutiveLossStop && _consecutiveLossStopActive) return;

            // Profit target check
            if (StopAfterProfitReached > 0 && _profitTargetReached) return;

            double realT = SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit - _dailyPnlStart;
            double unrl  = Position.GetUnrealizedProfitLoss(PerformanceUnit.Currency, Close[0]);
            double totalPnLBar = realT + unrl;
            double lossD = -Math.Min(0, totalPnLBar); // static from session start
            double profitD = Math.Max(0, totalPnLBar); // Calculate current profit

            if (lossD >= MaxDailyDrawdown) { ExitOnDrawdown("MaxLossHit", lossD); return; }
            
            // Check if profit target has been reached
            if (StopAfterProfitReached > 0 && profitD >= StopAfterProfitReached && !_profitTargetReached)
            {
                _profitTargetReached = true;
                DebugPrint($"[PROFIT TARGET] Daily profit target of ${StopAfterProfitReached:F2} reached. Stopping trading for the session.");
                // Exit any remaining positions
                if (Position.MarketPosition != MarketPosition.Flat)
                    ExitPosition("ProfitTargetReached");
                return;
            }

            // Time window check: Handle both normal sessions (StartHour < EndHour) and overnight sessions (StartHour > EndHour)
            bool inTimeWindow;
            if (_cachedStartTs < _cachedEndTs)
            {
                // Normal session: e.g., 8:30 to 15:00
                inTimeWindow = now >= _cachedStartTs && now < _cachedEndTs;
            }
            else
            {
                // Overnight session: e.g., 17:00 to 15:00 (next day)
                inTimeWindow = now >= _cachedStartTs || now < _cachedEndTs;
            }
            if (!inTimeWindow) { ExitOnTimeWindow(); return; }
            _prevMacd = _macd;
            _macd     = _fastEma[0] - _slowEma[0];

            if (RequireORB && !_rangeLocked)
            {
                if (now >= _cachedStartTs && now < _cachedBuildEnd)
                {
                    if (!_rangeActive) _rangeStartBar = CurrentBar;
                    _rangeActive = true;
                    _rangeHigh   = Math.Max(_rangeHigh, High[0]);
                    _rangeLow    = Math.Min(_rangeLow,  Low[0]);
                    // Removed: Draw.Dot red debug for not locked
                    return;
                }
                if (_rangeActive && now >= _cachedBuildEnd)
                {
                    _rangeLocked = true;
                    // Robustness: If rangeHigh/Low were not set, calculate them from the bars in the range window
                    if (_rangeHigh == double.MinValue || _rangeLow == double.MaxValue)
                    {
                        _rangeHigh = double.MinValue;
                        _rangeLow = double.MaxValue;
                        for (int i = 0; i <= CurrentBar - _rangeStartBar; i++)
                        {
                            _rangeHigh = Math.Max(_rangeHigh, High[i]);
                            _rangeLow = Math.Min(_rangeLow, Low[i]);
                        }
                    }
                    if (ChartControl != null)
                    {
                        Draw.Line(this, $"High_{_rangeTag}", CurrentBar - _rangeStartBar, _rangeHigh, 0, _rangeHigh, Brushes.Lime);
                        Draw.Line(this, $"Low_{_rangeTag}",  CurrentBar - _rangeStartBar, _rangeLow,  0, _rangeLow,  Brushes.Red);
                        // (C) Shade the ORB range
                        Draw.Rectangle(this, $"ORB_{_rangeTag}", false, CurrentBar - _rangeStartBar, _rangeHigh, 0, _rangeLow, Brushes.Transparent, Brushes.Aqua, 20);
                    }
                }
                // Removed: Draw.Dot red debug for not locked
                return;
            }

            // 2. Yellow candle logic (only if ORB is required)
            if (RequireORB)
            {
                bool rangeEmaCrossLong = _rangeEma[0] > _rangeHigh;
                bool rangeEmaCrossShort = _rangeEma[0] < _rangeLow;
                if (rangeEmaCrossLong || rangeEmaCrossShort)
                {
                    if (ChartControl != null)
                    {
                        BarBrushes[0] = Brushes.Yellow;
                        CandleOutlineBrushes[0] = Brushes.Yellow;
                    }
                    // Unlock trading for the session when EMA breaks the range
                    if (_rangeLocked && !_hasBrokenOut)
                        _hasBrokenOut = true;
                }
            }

            // Entry and reversal evaluation (shared with tick-level processing for granular fills)
            EvaluateEntrySignals(Close[0], Time[0]);

            // Remove price-based breakout unlock logic

            // --- EMA slope markers and entry filter variables (only draw on chart) ---
            if (ChartControl != null)
            {
                Brush fastBrush = Brushes.White;
                if (fastEmaSlope > slopeThreshold)
                    fastBrush = Brushes.LimeGreen;
                else if (fastEmaSlope < -slopeThreshold)
                    fastBrush = Brushes.Red;
                Draw.Diamond(this, $"FastEMASlope_{CurrentBar}", false, 0, Low[0] - 50 * TickSize, fastBrush);

                // Slow EMA: dot (now above the candle)
                Brush slowBrush = Brushes.White;
                if (slowEmaSlope > slopeThreshold)
                    slowBrush = Brushes.LimeGreen;
                else if (slowEmaSlope < -slopeThreshold)
                    slowBrush = Brushes.Red;
                Draw.Dot(this, $"SlowEMASlope_{CurrentBar}", false, 0, High[0] + 50 * TickSize, slowBrush);

                // Dynamically update TP/SL lines for all open trades
                if (_currentTradeTags != null)
                {
                    foreach (var tag in _currentTradeTags)
                    {
                        if (_tradeEntryBars.ContainsKey(tag) && _tradeTPPrices.ContainsKey(tag) && _tradeSLPrices.ContainsKey(tag))
                        {
                            int entryBar = _tradeEntryBars[tag];
                            double tpPrice = _tradeTPPrices[tag];
                            double slPrice = _tradeSLPrices[tag];
                            Draw.Line(this, $"TPLine_{tag}", CurrentBar - entryBar, tpPrice, 0, tpPrice, Brushes.Gold);
                            Draw.Line(this, $"SLLine_{tag}", CurrentBar - entryBar, slPrice, 0, slPrice, Brushes.Red);
                        }
                    }
                }
            }
        }

        private void EnterEntry(bool isLong)
        {
            if (MaxTradesPerDay > 0 && _dailyEntryCount >= MaxTradesPerDay)
            {
                DebugPrint($"[ENTRY SKIP] Max trades per day reached ({_dailyEntryCount}/{MaxTradesPerDay}). No new entries this session.");
                return;
            }
            // With 1-min bars, we run when the feed delivers the bar close. If that's 27s into the next minute, entry time will show 6:47:27 (feed delay).
            DebugPrint($"[ENTRY SUBMIT] Bar Time[0]={Time[0]:yyyy-MM-dd HH:mm:ss}, wall clock={DateTime.Now:yyyy-MM-dd HH:mm:ss}, isLong={isLong}");
            DebugPrint($"Checkpoint 9: EnterEntry called, isLong={isLong}");
            if (_orderTags == null) { DebugPrint("Checkpoint 10: _orderTags is null"); return; }
            if (_entryPrices == null) { DebugPrint("Checkpoint 11: _entryPrices is null"); return; }
            _dailyEntryCount++;
            _orderTags.Clear();
            _orderTag  = (isLong ? "L_" : "S_") + _rangeTag + "_" + CurrentBar;
            _entryPrice= isLong ? GetCurrentAsk() : GetCurrentBid();
            _entryAtr  = _atr[0];
            int sizeEach = Contracts / NumTPLevels;
            double pointValue = Instrument.MasterInstrument.PointValue;

            double[] tpPricesArr;
            if (TPSLMode == TPSLMode.ATR)
            {
                _stopPrice = isLong
                    ? _entryPrice - ATRMultiplierSL * _entryAtr
                    : _entryPrice + ATRMultiplierSL * _entryAtr;
                double[] atrTps = { ATRMultiplierTP1, ATRMultiplierTP2, ATRMultiplierTP3, ATRMultiplierTP4, ATRMultiplierTP5 };
                tpPricesArr = new double[5];
                for (int k = 0; k < 5; k++)
                    tpPricesArr[k] = _entryPrice + (isLong ? 1 : -1) * atrTps[k] * _entryAtr;
            }
            else
            {
                // Dollar amount mode: $ to price distance via PointValue and quantity; round to tick
                double slDistance = (pointValue > 0 && Contracts > 0)
                    ? DollarSL / (pointValue * Contracts)
                    : 0;
                _stopPrice = isLong
                    ? _entryPrice - slDistance
                    : _entryPrice + slDistance;
                _stopPrice = TickSize > 0 ? Math.Round(_stopPrice / TickSize) * TickSize : _stopPrice;
                double[] dollarTps = { DollarTP1, DollarTP2, DollarTP3, DollarTP4, DollarTP5 };
                tpPricesArr = new double[5];
                for (int k = 0; k < 5; k++)
                {
                    // Dollar TPs are net (after commission); gross target = net + round-trip commission for this leg
                    double grossTp = (pointValue > 0 && sizeEach > 0)
                        ? dollarTps[k] + 2.0 * CommissionPerContract * sizeEach
                        : 0;
                    double tpDistance = (pointValue > 0 && sizeEach > 0)
                        ? grossTp / (pointValue * sizeEach)
                        : 0;
                    tpPricesArr[k] = _entryPrice + (isLong ? 1 : -1) * tpDistance;
                    tpPricesArr[k] = TickSize > 0 ? Math.Round(tpPricesArr[k] / TickSize) * TickSize : tpPricesArr[k];
                }
            }

            // Reset current trade tracking
            _currentTradeTags.Clear();
            _currentTradeLost = false;

            // (A) Draw entry arrow
            if (ChartControl != null)
            {
                if (isLong)
                    Draw.ArrowUp(this, $"Entry_{CurrentBar}", false, 0, _entryPrice - 2 * TickSize, Brushes.LimeGreen);
                else
                    Draw.ArrowDown(this, $"Entry_{CurrentBar}", false, 0, _entryPrice + 2 * TickSize, Brushes.OrangeRed);
            }

            for (int i = 0; i < NumTPLevels; i++)
            {
                string tag = $"{_orderTag}_TP_{i+1}";
                if (isLong)  EnterLong(sizeEach, tag);
                else         EnterShort(sizeEach, tag);

                double effectiveSL = GetEffectiveStopPrice(_stopPrice, Close[0]);
                SetStopLoss(tag, CalculationMode.Price, effectiveSL, false);
                double tpPrice = tpPricesArr[i];
                SetProfitTarget(tag, CalculationMode.Price, tpPrice);

                _orderTags.Add(tag);
                _currentTradeTags.Add(tag); // Track this trade
                DebugPrint($"[DEBUG] Added trade tag to current set: {tag}, Total current trades: {_currentTradeTags.Count}");
                
                // Store entry bar and prices for this trade
                _tradeEntryBars[tag] = CurrentBar;
                _tradeTPPrices[tag] = tpPrice;
                _tradeSLPrices[tag] = effectiveSL;

                // Draw initial TP/SL lines from entry to current bar (use effectiveSL so chart matches order)
                if (ChartControl != null)
                {
                    Draw.Line(this, $"TPLine_{tag}", CurrentBar - _tradeEntryBars[tag], tpPrice, 0, tpPrice, Brushes.Gold);
                    Draw.Line(this, $"SLLine_{tag}", CurrentBar - _tradeEntryBars[tag], effectiveSL, 0, effectiveSL, Brushes.Red);
                }
                
                // Initialize trade result tracking
                _tradeResults[tag] = new TradeResult
                {
                    OrderTag = tag,
                    EntryPrice = _entryPrice,
                    EntryTime = Time[0],
                    Quantity = sizeEach,
                    IsComplete = false,
                    MarketPosition = isLong ? MarketPosition.Long : MarketPosition.Short
                };
                
                _tradeEntryTimes[tag] = Time[0];
                _tradeEntryPrices[tag] = _entryPrice;
                _entryPrices[tag] = _entryPrice;
                
                DebugPrint($"[DEBUG] Stored entry price {_entryPrice:F2} for {tag}");
                    
                // Track this as initial stop loss (not BE or trailing)
                _orderStopLossType[tag] = true;
            }
            
            // If TrailingSLAtTPLevel is 0, activate trailing immediately when position is opened
            if (EnableTrailingSL && TrailingSLAtTPLevel == 0)
            {
                _isTrailingSLActive = true;
                DebugPrint($"[TRAILING SL] Activated immediately on entry (TrailingSLAtTPLevel = 0)");
            }
        }

        private void ExitOnDrawdown(string signal, double loss)
        {
            DebugPrint($"[LOCKOUT] Loss limit hit: -${loss:F2} at {Time[0]}");
            _dailyDrawdownBreached = true;
            if (Position.MarketPosition != MarketPosition.Flat)
                ExitPosition(signal);
        }

        private void ExitOnTimeWindow()
        {
            if (Position.MarketPosition != MarketPosition.Flat)
                ExitPosition("TimeExit");
        }

        private void ExitPosition(string signal)
        {
            DebugPrint($"[EXIT POSITION START] Signal={signal}, Position={Position.MarketPosition}, Quantity={Position.Quantity}, Time={Time[0]}");
            
            // Exit all open contracts for the current position
            if (Position.MarketPosition == MarketPosition.Flat || Position.Quantity == 0)
            {
                DebugPrint($"[EXIT POSITION] No position to exit - Position={Position.MarketPosition}, Quantity={Position.Quantity}");
                return;
            }

            // Log all current orders before cancelling
            DebugPrint($"[EXIT POSITION] Checking orders - Account.Orders.Count={Account.Orders.Count}, _orderTags.Count={(_orderTags?.Count ?? 0)}");
            int orderCount = 0;
            foreach (Order order in Account.Orders)
            {
                if (order != null)
                {
                    orderCount++;
                    DebugPrint($"[EXIT POSITION] Order {orderCount}: Name={order.Name}, State={order.OrderState}, FromEntrySignal={order.FromEntrySignal}, Quantity={order.Quantity}");
                }
            }

            // First, cancel all active stop loss orders to prevent conflicts
            int cancelledCount = 0;
            if (_orderTags != null && _orderTags.Count > 0)
            {
                DebugPrint($"[EXIT POSITION] Checking {_orderTags.Count} order tags for cancellation");
                foreach (var tag in _orderTags)
                {
                    DebugPrint($"[EXIT POSITION] Processing tag: {tag}");
                    // Get all orders for this entry signal
                    foreach (Order order in Account.Orders)
                    {
                        if (order != null && order.FromEntrySignal == tag && 
                            (order.OrderState == OrderState.Working || order.OrderState == OrderState.Accepted))
                        {
                            // Cancel stop loss and profit target orders
                            if (order.Name.ToUpper().Contains("STOP LOSS") || order.Name.ToUpper().Contains("PROFIT TARGET"))
                            {
                                DebugPrint($"[EXIT POSITION] Attempting to cancel order: {order.Name}, State={order.OrderState}, Tag={tag}");
                                CancelOrder(order);
                                cancelledCount++;
                                DebugPrint($"[EXIT POSITION] Cancelled {order.Name} order for {tag}");
                            }
                        }
                    }
                }
            }
            DebugPrint($"[EXIT POSITION] Cancelled {cancelledCount} orders");

            // Check position again after cancelling orders
            DebugPrint($"[EXIT POSITION] After cancellation - Position={Position.MarketPosition}, Quantity={Position.Quantity}");

            // Exit the position by closing EACH named entry signal
            // NinjaTrader managed approach requires ExitLong(signalName, fromEntrySignal)
            // to match the specific entry signals used in EnterLong/EnterShort
            if (Position.MarketPosition != MarketPosition.Flat && Position.Quantity > 0)
            {
                int exitCount = 0;
                if (_orderTags != null && _orderTags.Count > 0)
                {
                    foreach (var tag in _orderTags.ToList())
                    {
                        string exitSignal = $"{signal}_{tag}";
                        if (Position.MarketPosition == MarketPosition.Long)
                        {
                            DebugPrint($"[EXIT POSITION] Calling ExitLong(exitSignal={exitSignal}, fromEntry={tag})");
                            ExitLong(exitSignal, tag);
                            exitCount++;
                        }
                        else if (Position.MarketPosition == MarketPosition.Short)
                        {
                            DebugPrint($"[EXIT POSITION] Calling ExitShort(exitSignal={exitSignal}, fromEntry={tag})");
                            ExitShort(exitSignal, tag);
                            exitCount++;
                        }
                    }
                }
                
                if (exitCount == 0)
                {
                    // Fallback: no order tags found, try default exit
                    DebugPrint($"[EXIT POSITION WARNING] No order tags found, attempting default ExitLong/ExitShort");
                    if (Position.MarketPosition == MarketPosition.Long)
                        ExitLong(signal);
                    else if (Position.MarketPosition == MarketPosition.Short)
                        ExitShort(signal);
                }
                else
                {
                    DebugPrint($"[EXIT POSITION] Submitted {exitCount} exit order(s) for named entry signals");
                }
            }
            else
            {
                DebugPrint($"[EXIT POSITION ERROR] Cannot exit - Position={Position.MarketPosition}, Quantity={Position.Quantity}");
            }
        }

        private void DrawTextAboveCandle(string text, int barsAgo = 0, Brush brush = null)
        {
            if (ChartControl == null) return; // Skip drawing when no chart (optimization/headless)
            if (brush == null)
                brush = Brushes.White;
            
            // Position text way above the high of the candle for better visibility
            double yPosition = High[barsAgo] + (70 * TickSize);
            Draw.Text(this, $"CandleText_{CurrentBar}_{barsAgo}", text, barsAgo, yPosition, brush);
        }

        private double CalculateTradePnL(TradeResult tradeResult)
        {
            // Get the contract multiplier (point value) for the instrument
            double pointValue = Instrument.MasterInstrument.PointValue;
            
            if (tradeResult.MarketPosition == MarketPosition.Long)
            {
                // For long trades: (ExitPrice - EntryPrice) * Quantity * PointValue
                double pnl = (tradeResult.ExitPrice - tradeResult.EntryPrice) * tradeResult.Quantity * pointValue;
                DebugPrint($"[DEBUG] LONG trade PnL: ({tradeResult.ExitPrice:F2} - {tradeResult.EntryPrice:F2}) * {tradeResult.Quantity} * {pointValue} = {pnl:F2}");
                return pnl;
            }
            else if (tradeResult.MarketPosition == MarketPosition.Short)
            {
                // For short trades: (EntryPrice - ExitPrice) * Quantity * PointValue
                double pnl = (tradeResult.EntryPrice - tradeResult.ExitPrice) * tradeResult.Quantity * pointValue;
                DebugPrint($"[DEBUG] SHORT trade PnL: ({tradeResult.EntryPrice:F2} - {tradeResult.ExitPrice:F2}) * {tradeResult.Quantity} * {pointValue} = {pnl:F2}");
                return pnl;
            }
            else
            {
                // Fallback for unknown position type - try to determine from order tag
                if (tradeResult.OrderTag.StartsWith("L_"))
                {
                    double pnl = (tradeResult.ExitPrice - tradeResult.EntryPrice) * tradeResult.Quantity * pointValue;
                    DebugPrint($"[DEBUG] UNKNOWN position, using LONG calculation from tag: ({tradeResult.ExitPrice:F2} - {tradeResult.EntryPrice:F2}) * {tradeResult.Quantity} * {pointValue} = {pnl:F2}");
                    return pnl;
                }
                else if (tradeResult.OrderTag.StartsWith("S_"))
                {
                    double pnl = (tradeResult.EntryPrice - tradeResult.ExitPrice) * tradeResult.Quantity * pointValue;
                    DebugPrint($"[DEBUG] UNKNOWN position, using SHORT calculation from tag: ({tradeResult.EntryPrice:F2} - {tradeResult.ExitPrice:F2}) * {tradeResult.Quantity} * {pointValue} = {pnl:F2}");
                    return pnl;
                }
                else
                {
                    // Last resort fallback
                    double pnl = (tradeResult.ExitPrice - tradeResult.EntryPrice) * tradeResult.Quantity * pointValue;
                    DebugPrint($"[WARNING] Unknown position type and no position indicator in tag. Using default calculation: ({tradeResult.ExitPrice:F2} - {tradeResult.EntryPrice:F2}) * {tradeResult.Quantity} * {pointValue} = {pnl:F2}");
                    return pnl;
                }
            }
        }

        protected override void OnExecutionUpdate(Execution execution, string executionId, double price,
            int quantity, MarketPosition marketPosition, string orderId, DateTime time)
        {
            string orderTag = execution.Order?.FromEntrySignal ?? "";
            
            if (string.IsNullOrEmpty(orderTag))
            {
                DebugPrint($"[DEBUG] No order tag found for execution: {execution.Order?.Name}");
                return;
            }
            
            DebugPrint($"[EXECUTION] Processing execution for {orderTag}, Order: {execution.Order?.Name}, Price: {price}, Quantity: {quantity}");

            // Initialize trade result if not exists
            if (!_tradeResults.ContainsKey(orderTag))
            {
                _tradeResults[orderTag] = new TradeResult
                {
                    OrderTag = orderTag,
                    EntryPrice = _tradeEntryPrices.ContainsKey(orderTag) ? _tradeEntryPrices[orderTag] : 0,
                    EntryTime = _tradeEntryTimes.ContainsKey(orderTag) ? _tradeEntryTimes[orderTag] : Time[0],
                    Quantity = quantity,
                    IsComplete = false,
                    MarketPosition = MarketPosition.Flat // Will be updated if we can determine position type
                };
                
                // Try to determine market position from order tag
                if (orderTag.StartsWith("L_"))
                    _tradeResults[orderTag].MarketPosition = MarketPosition.Long;
                else if (orderTag.StartsWith("S_"))
                    _tradeResults[orderTag].MarketPosition = MarketPosition.Short;
            }

            var tradeResult = _tradeResults[orderTag];

            // Entry order fill: use actual fill price for correct PnL (don't treat as exit)
            // First execution per tag that isn't TP/SL/VWAP = entry fill; later ones = Reverse/Time exit
            bool isExitOrder = execution.Order != null
                && (execution.Order.Name.ToUpper().Contains("PROFIT TARGET")
                    || execution.Order.Name.ToUpper().Contains("STOP LOSS")
                    || execution.Order.Name.ToUpper().Contains("VWAP"));
            if (!isExitOrder && !tradeResult.IsComplete && !_entryFillReceived.Contains(orderTag))
            {
                _entryFillReceived.Add(orderTag);
                tradeResult.EntryPrice = price;
                tradeResult.Quantity = quantity;
                if (_tradeEntryPrices != null) _tradeEntryPrices[orderTag] = price;
                if (_entryPrices != null) _entryPrices[orderTag] = price;
                DebugPrint($"[ENTRY FILL] {orderTag} filled at {price:F2} (using actual fill for PnL)");
                ValidateCurrentTradeSet();
                return;
            }

            // Handle profit target executions
            if (execution.Order != null && execution.Order.Name.ToUpper().Contains("PROFIT TARGET"))
            {
                // Extract TP level from order tag (fast string parsing, no Regex)
                int tpLevel = 0;
                int tpIdx = orderTag.IndexOf("TP_");
                if (tpIdx >= 0)
                    int.TryParse(orderTag.Substring(tpIdx + 3), out tpLevel);
                
                // Mark this trade as a win
                tradeResult.IsComplete = true;
                tradeResult.IsWin = true;
                tradeResult.ExitPrice = price;
                tradeResult.ExitTime = time;
                tradeResult.ExitReason = $"TP{tpLevel}";
                tradeResult.TPLevelHit = tpLevel;
                tradeResult.TimeInTradeMinutes = (time - tradeResult.EntryTime).TotalMinutes;
                tradeResult.PnL = CalculateTradePnL(tradeResult);
                
                DebugPrint($"[WIN] Profit target hit for {orderTag} at {price}, TP Level: {tpLevel}, PnL: ${tradeResult.PnL:F2}");
                
                // (A) Draw exit arrow for profit target
                if (ChartControl != null)
                    Draw.ArrowDown(this, $"Exit_{CurrentBar}_{orderTag}", false, 0, price + 2 * TickSize, Brushes.Gold);
                
                // Remove WIN drawing here; will be handled in ValidateCurrentTradeSet
                
                // NOTE: Consecutive loss tracking moved to ValidateCurrentTradeSet() 
                // to evaluate TOTAL position PnL after all contracts exit, not individual contract exits

                // Handle break-even and trailing stop logic
                // Apply break-even to remaining contracts when ANY TP is hit
                // IMPORTANT: Always check if break-even is better than current stop, even if VWAP SL has already modified the stop
                if (EnableBreakEvenSL && _orderTags != null && _orderTags.Count > 0)
                {
                    double cushion = BreakEvenCushionTicks * TickSize;
                    bool appliedBreakEven = false;
                    
                    foreach (var t in _orderTags)
                    {
                        // Skip the contract that just hit TP (it's already completed)
                        if (t == orderTag)
                            continue;
                        
                        // Skip contracts that have already been completed
                        if (_tradeResults.ContainsKey(t) && _tradeResults[t].IsComplete)
                            continue;
                        
                        // Apply break-even to contracts - check if break-even is better than current stop
                        if (_entryPrices.ContainsKey(t))
                        {
                            double entryPrice = _entryPrices[t];
                            
                            // Determine position direction from the order tag
                            bool contractIsLong = t.StartsWith("L_");
                            
                            // Calculate break-even price: entry price ± cushion based on position direction
                            double bePrice;
                            if (contractIsLong)
                            {
                                // For long positions: break-even at entry + cushion (protect profit)
                                bePrice = entryPrice + cushion;
                            }
                            else
                            {
                                // For short positions: break-even at entry - cushion (protect profit)
                                bePrice = entryPrice - cushion;
                            }
                            
                            // Get current stop loss price
                            double currentSL = _tradeSLPrices.ContainsKey(t) ? _tradeSLPrices[t] : _stopPrice;
                            
                            // Check if break-even is better than current stop
                            bool beIsBetter = false;
                            if (contractIsLong)
                            {
                                // For longs: higher stop = better protection, so break-even is better if bePrice > currentSL
                                beIsBetter = bePrice > currentSL;
                            }
                            else
                            {
                                // For shorts: lower stop = better protection, so break-even is better if bePrice < currentSL
                                beIsBetter = bePrice < currentSL;
                            }
                            
                            // Validate the break-even price is reasonable and valid for position type
                            bool isValidBE = false;
                            if (contractIsLong)
                                isValidBE = bePrice > 0 && bePrice < Close[0]; // Long: stop must be below market
                            else
                                isValidBE = bePrice > 0 && bePrice > Close[0]; // Short: stop must be above market
                            
                            // Only apply break-even if it's valid AND better than current stop
                            if (isValidBE && beIsBetter)
                            {
                                // CRITICAL: Cancel the existing stop loss order before setting break-even
                                // Otherwise, the original stop loss can fire before the break-even stop
                                bool cancelledOldStop = false;
                                foreach (Order order in Account.Orders)
                                {
                                    if (order != null && order.FromEntrySignal == t && order.Name.ToUpper().Contains("STOP LOSS") &&
                                        (order.OrderState == OrderState.Working || order.OrderState == OrderState.Accepted))
                                    {
                                        CancelOrder(order);
                                        cancelledOldStop = true;
                                        DebugPrint($"[BREAKEVEN] Cancelled existing stop loss order for {t} (was at {currentSL:F2}) before setting break-even");
                                    }
                                }
                                
                                // Set the new break-even stop loss (combined with daily-loss so one effective stop)
                                double effectiveSL = GetEffectiveStopPrice(bePrice, Close[0]);
                                SetStopLoss(t, CalculationMode.Price, effectiveSL, false);
                                // Update the stop loss price in tracking dictionary
                                _tradeSLPrices[t] = effectiveSL;
                                // Mark this as break-even stop (not initial)
                                _orderStopLossType[t] = false;
                                DebugPrint($"[BREAKEVEN] Applied break-even stop at {bePrice:F2} (effective: {effectiveSL:F2}) for {t} (entry: {entryPrice:F2}, cushion: {cushion:F2}, previous SL: {currentSL:F2}, market: {Close[0]:F2}){(cancelledOldStop ? " [Previous SL cancelled]" : "")}");
                                appliedBreakEven = true;
                            }
                            else if (!isValidBE)
                            {
                                DebugPrint($"[BREAKEVEN] Skipping invalid break-even price {bePrice:F2} for {t} (market: {Close[0]:F2}, entry: {entryPrice:F2})");
                            }
                            else if (!beIsBetter)
                            {
                                // Break-even is valid but not better than current stop (e.g., VWAP SL is already better)
                                DebugPrint($"[BREAKEVEN] Skipping break-even for {t} - current SL {currentSL:F2} is better than break-even {bePrice:F2}");
                            }
                        }
                    }
                    if (appliedBreakEven)
                    {
                        _breakEvenApplied = true;
                        DebugPrint($"[BREAKEVEN] Break-even applied to remaining contracts");
                    }
                }
                
                if (EnableTrailingSL && TrailingSLAtTPLevel > 0) // Only check TP levels if not already active (0 = immediate)
                {
                    // Reuse tpLevel already extracted above - no need to parse again
                    DebugPrint($"[DEBUG] TP level hit: {tpLevel}, TrailingSLAtTPLevel: {TrailingSLAtTPLevel}");
                    if (tpLevel >= TrailingSLAtTPLevel)
                    {
                        DebugPrint($"[DEBUG] Activating trailing SL at TP level {tpLevel}");
                        _isTrailingSLActive = true;
                        DebugPrint($"[DEBUG] Trailing SL will now be active on subsequent bars");
                    }
                    else
                    {
                        DebugPrint($"[DEBUG] TP level {tpLevel} hit but trailing requires level {TrailingSLAtTPLevel}. Trailing not yet activated.");
                    }
                }
                // Draw TP line for the duration of the trade
                if (ChartControl != null)
                {
                    int entryBar = _tradeEntryBars.ContainsKey(orderTag) ? _tradeEntryBars[orderTag] : CurrentBar;
                    int exitBar = CurrentBar;
                    Draw.Line(this, $"TPLine_{orderTag}", CurrentBar - entryBar, price, CurrentBar - exitBar, price, Brushes.Gold);
                }
            }
            
            // Handle stop loss executions
            if (execution.Order != null && execution.Order.Name.ToUpper().Contains("STOP LOSS"))
            {
                // Determine exit reason (initial SL, break-even, trailing SL, or VWAP)
                string exitReason = "SL";
                if (_orderStopLossType.ContainsKey(orderTag) && !_orderStopLossType[orderTag])
                {
                    // Check if it was trailing or break-even by comparing to entry
                    double entryPrice = tradeResult.EntryPrice;
                    double slDistance = Math.Abs(price - entryPrice);
                    double initialSLDistance = Math.Abs(_stopPrice - entryPrice);
                    
                    if (Math.Abs(slDistance - initialSLDistance) < TickSize * 2)
                        exitReason = "BreakEven";
                    else
                        exitReason = "TrailingSL";
                }
                else if (EnableVWAPEarlyExit)
                {
                    // Could be VWAP exit - check if VWAP was being used
                    exitReason = "VWAPSL";
                }
                
                // Mark this trade as a loss
                tradeResult.IsComplete = true;
                tradeResult.IsLoss = true;
                tradeResult.ExitPrice = price;
                tradeResult.ExitTime = time;
                tradeResult.ExitReason = exitReason;
                tradeResult.TPLevelHit = 0;
                tradeResult.TimeInTradeMinutes = (time - tradeResult.EntryTime).TotalMinutes;
                tradeResult.PnL = CalculateTradePnL(tradeResult);
                
                DebugPrint($"[LOSS] Stop loss hit for {orderTag} at {price}, Reason: {exitReason}, PnL: ${tradeResult.PnL:F2}");
                
                // Calculate actual PnL to determine if this is a real monetary loss
                double tradePnL = CalculateTradePnL(tradeResult);
                
                // Only update last loss time if the trade actually lost money (negative PnL)
                // This prevents delay after trailing stops or break-even stops that might be in profit
                if (tradePnL < 0)
                {
                    _lastLossTime = time;
                    DebugPrint($"[LOSS] Stop loss hit for {orderTag} at {price} | PnL: ${tradePnL:F2} | Delay after loss activated");
                }
                else
                {
                    DebugPrint($"[STOP HIT] Stop loss hit for {orderTag} at {price} | PnL: ${tradePnL:F2} (profit) | No delay applied");
                }
                
                // (A) Draw exit arrow for stop loss
                if (ChartControl != null)
                {
                    Draw.ArrowDown(this, $"SL_{CurrentBar}_{orderTag}", false, 0, price + 2 * TickSize, Brushes.Red);
                
                    // Draw SL line for the duration of the trade
                    int entryBar = _tradeEntryBars.ContainsKey(orderTag) ? _tradeEntryBars[orderTag] : CurrentBar;
                    int exitBar = CurrentBar;
                    Draw.Line(this, $"SLLine_{orderTag}", CurrentBar - entryBar, price, CurrentBar - exitBar, price, Brushes.Red);
                }
                
                // Remove LOSS drawing here; will be handled in ValidateCurrentTradeSet
                
                // NOTE: Consecutive loss tracking moved to ValidateCurrentTradeSet() 
                // to evaluate TOTAL position PnL after all contracts exit, not individual contract exits
                // This prevents counting a loss when one contract hits SL but others exit profitably
            }
            
            // Handle other exit signals (ReverseOnOppositeSignal, TimeExit, MaxLossHit, etc.)
            if (execution.Order != null && !execution.Order.Name.ToUpper().Contains("PROFIT TARGET") && !execution.Order.Name.ToUpper().Contains("STOP LOSS"))
            {
                // This is likely an exit due to reverse signal, time exit, or other reasons
                if (!tradeResult.IsComplete) // Only process if not already handled
                {
                    tradeResult.IsComplete = true;
                    tradeResult.IsLoss = true; // Treat as loss for reverse signals
                    tradeResult.ExitPrice = price;
                    tradeResult.ExitTime = time;
                    
                    // Calculate actual PnL to determine if this is a real monetary loss
                    double tradePnL = CalculateTradePnL(tradeResult);
                    
                    // Only update last loss time if the trade actually lost money (negative PnL)
                    string exitReason = execution.Order.Name.ToUpper().Contains("REVERSE") ? "Reverse Signal" : 
                                     execution.Order.Name.ToUpper().Contains("TIME") ? "Time Exit" :
                                     execution.Order.Name.ToUpper().Contains("LOSS") ? "Loss Limit" : "Other Exit";
                    
                    if (tradePnL < 0)
                    {
                        _lastLossTime = time;
                        DebugPrint($"[EXIT] {exitReason} for {orderTag} at {price} | PnL: ${tradePnL:F2} | Delay after loss activated");
                    }
                    else
                    {
                        DebugPrint($"[EXIT] {exitReason} for {orderTag} at {price} | PnL: ${tradePnL:F2} (profit) | No delay applied");
                    }
                    
                    // Mark as reversed trade if it's a reverse signal
                    if (execution.Order.Name.ToUpper().Contains("REVERSE"))
                    {
                        _reversedTrades[orderTag] = true;
                        DebugPrint($"[REVERSE] Marked {orderTag} as reversed trade");
                    }
                    
                    // Draw exit arrow for other exits
                    if (ChartControl != null)
                    {
                        Draw.ArrowDown(this, $"Exit_{CurrentBar}_{orderTag}", false, 0, price + 2 * TickSize, Brushes.Orange);
                    
                        // Draw exit line for the duration of the trade
                        int entryBar = _tradeEntryBars.ContainsKey(orderTag) ? _tradeEntryBars[orderTag] : CurrentBar;
                        int exitBar = CurrentBar;
                        Draw.Line(this, $"ExitLine_{orderTag}", CurrentBar - entryBar, price, CurrentBar - exitBar, price, Brushes.Orange);
                    }
                    
                    // Don't count as consecutive loss for reverse signals or other exits
                    DebugPrint($"[DEBUG] {exitReason} exit - not counting as consecutive loss");
                }
            }
            
            // Handle trailing stop updates
            if (EnableTrailingSL && _isTrailingSLActive && Position.MarketPosition != MarketPosition.Flat)
            {
                // Mark all active orders as trailing stops (not initial)
                foreach (var tag in _orderTags)
                {
                    if (_orderStopLossType.ContainsKey(tag))
                        _orderStopLossType[tag] = false;
                }
            }
            
            // Log trade completion
            if (tradeResult.IsComplete)
            {
                double pnl = CalculateTradePnL(tradeResult);
                if (tradeResult.IsWin)
                    DebugPrint($"[TRADE COMPLETE] WIN: {orderTag} | Entry: {tradeResult.EntryPrice:F2} | Exit: {tradeResult.ExitPrice:F2} | PnL: {pnl:F2}");
                else if (tradeResult.IsLoss)
                    DebugPrint($"[TRADE COMPLETE] LOSS: {orderTag} | Entry: {tradeResult.EntryPrice:F2} | Exit: {tradeResult.ExitPrice:F2} | PnL: {pnl:F2}");

                // Discord webhook will be sent in ValidateCurrentTradeSet when all contracts are complete
            }
            
            // Check if all current trades are complete and validate overall result
            ValidateCurrentTradeSet();
            
            // Periodic cleanup of old trade results (keep only last 50 trades)
            if (_tradeResults.Count > 50)
            {
                var oldestTrades = _tradeResults.OrderBy(x => x.Value.EntryTime).Take(_tradeResults.Count - 50);
                foreach (var oldTrade in oldestTrades)
                {
                    _tradeResults.Remove(oldTrade.Key);
                }
                DebugPrint($"[CLEANUP] Removed {oldestTrades.Count()} old trade results");
            }
        }
        
        private bool HasReversedTrades()
        {
            if (_currentTradeTags == null || _currentTradeTags.Count == 0)
                return false;
                
            foreach (var tag in _currentTradeTags)
            {
                if (_reversedTrades.ContainsKey(tag) && _reversedTrades[tag])
                {
                    return true;
                }
            }
            return false;
        }
        
        private void ValidateCurrentTradeSet()
        {
            if (_currentTradeTags == null || _currentTradeTags.Count == 0)
            {
                DebugPrint($"[DEBUG] No current trade tags to validate");
                return;
            }
            
            DebugPrint($"[DEBUG] Validating {_currentTradeTags.Count} trade tags: {string.Join(", ", _currentTradeTags)}");
                
            bool allComplete = true;
            int wins = 0;
            int losses = 0;
            double totalPnl = 0;
            bool anyInitialSL = false;
            int totalContracts = 0;
            double avgEntryPrice = 0;
            double avgExitPrice = 0;
            
            foreach (var tag in _currentTradeTags)
            {
                if (_tradeResults.ContainsKey(tag))
                {
                    var result = _tradeResults[tag];
                    if (!result.IsComplete)
                    {
                        allComplete = false;
                        break;
                    }
                    if (result.IsWin)
                        wins++;
                    else if (result.IsLoss)
                        losses++;
                    double pnl = CalculateTradePnL(result);
                    totalPnl += pnl;
                    totalContracts += result.Quantity;
                    avgEntryPrice += result.EntryPrice * result.Quantity;
                    avgExitPrice += result.ExitPrice * result.Quantity;
                    // Check if this loss was due to initial SL
                    if (result.IsLoss && _orderStopLossType.ContainsKey(tag) && _orderStopLossType[tag])
                        anyInitialSL = true;
                    // Debug logging for individual trade PnL
                    string positionType = result.MarketPosition == MarketPosition.Long ? "LONG" : 
                                       result.MarketPosition == MarketPosition.Short ? "SHORT" : "UNKNOWN";
                    DebugPrint($"[DEBUG] Trade {tag} ({positionType}): Entry={result.EntryPrice:F2}, Exit={result.ExitPrice:F2}, PnL={pnl:F2}");
                }
                else
                {
                    allComplete = false;
                    break;
                }
            }
            
            if (allComplete)
            {
                // Calculate averages
                if (totalContracts > 0)
                {
                    avgEntryPrice /= totalContracts;
                    avgExitPrice /= totalContracts;
                }
                
                DebugPrint($"[TRADE SET COMPLETE] Wins: {wins}, Losses: {losses}, Total PnL: {totalPnl:F2}, Total Contracts: {totalContracts}");
                DebugPrint($"[DEBUG] Avg Entry: {avgEntryPrice:F2}, Avg Exit: {avgExitPrice:F2}, Market Position: {_tradeResults.Values.FirstOrDefault()?.MarketPosition}");
                
                // Only show WIN if net PnL > 0
                if (totalPnl > 0)
                {
                    DrawTextAboveCandle($"WIN (${totalPnl:F2})", 0, Brushes.Green);
                    
                    // Reset consecutive losses on overall win (even if some contracts hit SL)
                    if (_consecutiveLosses > 0)
                    {
                        _consecutiveLosses = 0;
                        DebugPrint($"[CONSECUTIVE LOSS RESET] Overall position was profitable (${totalPnl:F2}). Consecutive losses reset to 0");
                    }
                }
                // Show LOSS if net PnL < 0 and at least one contract was closed by initial SL or reverse signal
                else if (totalPnl < 0 && (anyInitialSL || HasReversedTrades()))
                {
                    bool hasReversed = HasReversedTrades();
                    DebugPrint($"[LOSS DISPLAY] Showing LOSS annotation. Total PnL: {totalPnl:F2}, AnyInitialSL: {anyInitialSL}, HasReversedTrades: {hasReversed}");
                    DrawTextAboveCandle($"LOSS (${totalPnl:F2})", 0, Brushes.Red);
                    
                    // Count as consecutive loss ONLY if overall position PnL is negative
                    // This prevents counting a loss when one contract hits SL but others exit profitably
                    if (EnableConsecutiveLossStop && !_currentTradeLost)
                    {
                        _consecutiveLosses++;
                        _currentTradeLost = true; // Mark this trade set as counted
                        DebugPrint($"[CONSECUTIVE LOSS] Overall position lost ${totalPnl:F2}. Consecutive losses: {_consecutiveLosses}/{MaxConsecutiveLosses}");
                        
                        if (_consecutiveLosses >= MaxConsecutiveLosses)
                        {
                            _consecutiveLossStopActive = true;
                            DebugPrint($"[CONSECUTIVE LOSS STOP] Max consecutive losses ({MaxConsecutiveLosses}) reached. Stopping trading for the session.");
                        }
                    }
                }
                // Otherwise, do not show anything (e.g., all trailing SL or BE exits)
                
                // Send Discord webhook for completed trade set
                if (EnableDiscordWebhooks)
                {
                    DebugPrint($"[WEBHOOK] Sending trade notification for completed trade set. Total PnL: {totalPnl:F2}, Contracts: {totalContracts}");
                    
                    // Create a representative trade result for the entire set
                    var representativeTrade = new TradeResult
                    {
                        IsComplete = true,
                        IsWin = totalPnl > 0,
                        EntryPrice = avgEntryPrice,
                        ExitPrice = avgExitPrice,
                        EntryTime = _tradeEntryTimes.Values.FirstOrDefault(),
                        ExitTime = _tradeResults.Values.Where(r => r.IsComplete).Max(r => r.ExitTime),
                        Quantity = totalContracts,
                        OrderTag = "TRADE_SET",
                        MarketPosition = _tradeResults.Values.FirstOrDefault()?.MarketPosition ?? MarketPosition.Flat
                    };
                    
                    // Send the aggregated data directly instead of using the representative trade
                    DebugPrint($"[WEBHOOK DEBUG] Sending aggregated data: PnL={totalPnl:F2}, Contracts={totalContracts}, Entry={avgEntryPrice:F2}, Exit={avgExitPrice:F2}");
                    SendAggregatedTradeDataToWebService(totalPnl, totalContracts, avgEntryPrice, avgExitPrice, 
                        representativeTrade.MarketPosition, totalPnl > 0, representativeTrade.ExitTime);
                }
                
                // Clear current trade tracking for next trade
                _currentTradeTags.Clear();
                _currentTradeLost = false;
            }
        }
        
        protected override void OnOrderUpdate(Order order, double limitPrice, double stopPrice, 
            int quantity, int filled, double averageFillPrice, OrderState orderState, DateTime time, ErrorCode error, string comment)
        {
            // Log all order updates, especially exit orders
            if (order != null)
            {
                bool isExitOrder = order.Name.ToUpper().Contains("VWAP") || 
                                  order.Name.ToUpper().Contains("EXIT") ||
                                  (order.FromEntrySignal != null && order.FromEntrySignal.Contains("VWAPEarlyExit")) ||
                                  (order.FromEntrySignal == null && (order.Name.ToUpper().Contains("LONG") || order.Name.ToUpper().Contains("SHORT")));
                
                if (isExitOrder || orderState == OrderState.Working || orderState == OrderState.Filled || orderState == OrderState.Cancelled || orderState == OrderState.Accepted)
                {
                    DebugPrint($"[ORDER UPDATE] Name={order.Name}, State={orderState}, FromEntrySignal={order.FromEntrySignal ?? "NULL"}, Qty={quantity}, Filled={filled}, Error={error}, Comment={comment ?? "NULL"}");
                }
            }
            
            // Additional safety check for order state changes (but allow exit orders without FromEntrySignal)
            if (order == null)
                return;
            
            // If order doesn't have FromEntrySignal, it might be an exit order - handle it separately
            if (string.IsNullOrEmpty(order.FromEntrySignal))
            {
                // Check if this is a VWAP exit order
                if (order.Name.ToUpper().Contains("VWAP") || (comment != null && comment.Contains("VWAPEarlyExit")))
                {
                    DebugPrint($"[ORDER UPDATE VWAP EXIT] Name={order.Name}, State={orderState}, Qty={quantity}, Filled={filled}, Error={error}");
                    if (orderState == OrderState.Filled)
                    {
                        DebugPrint($"[VWAP EXIT SUCCESS] Exit order filled successfully!");
                        _vwapExitPending = false; // Reset flag on successful exit
                    }
                    else if (orderState == OrderState.Cancelled || orderState == OrderState.Rejected)
                    {
                        DebugPrint($"[VWAP EXIT FAILED] Exit order {orderState} - Error: {error}");
                        _vwapExitPending = false; // Reset flag so we can try again
                    }
                }
                return;
            }
                
            string orderTag = order.FromEntrySignal;
            
            // Handle order errors that could cause strategy termination
            // Check for "Unable to change order" errors - these are non-fatal and should be handled gracefully
            if (error != ErrorCode.NoError && comment != null)
            {
                string errorMsg = comment.ToLower();
                if (errorMsg.Contains("unable to change order") || 
                    errorMsg.Contains("stop price can't be changed") ||
                    errorMsg.Contains("below the market") ||
                    errorMsg.Contains("above the market"))
                {
                    DebugPrint($"[ORDER ERROR HANDLED] Non-fatal order error for {orderTag}: {error} - {comment}");
                    DebugPrint($"[ORDER ERROR HANDLED] Strategy will continue - this error was handled gracefully");
                    // Don't mark as cancelled/rejected - just log and continue
                    // The order remains in its previous state
                    return; // Exit early to prevent further processing
                }
            }
            
            // Handle cancelled or rejected orders
            if (orderState == OrderState.Cancelled || orderState == OrderState.Rejected)
            {
                DebugPrint($"[ORDER UPDATE] Order {orderTag} was {orderState} (Error: {error}, Comment: {comment})");
                
                // If this was part of a current trade set and got cancelled, we need to handle it
                if (_currentTradeTags != null && _currentTradeTags.Contains(orderTag))
                {
                    // Mark as incomplete trade result
                    if (!_tradeResults.ContainsKey(orderTag))
                    {
                        _tradeResults[orderTag] = new TradeResult
                        {
                            OrderTag = orderTag,
                            EntryPrice = _tradeEntryPrices.ContainsKey(orderTag) ? _tradeEntryPrices[orderTag] : 0,
                            EntryTime = _tradeEntryTimes.ContainsKey(orderTag) ? _tradeEntryTimes[orderTag] : Time[0],
                            Quantity = quantity,
                            IsComplete = false,
                            MarketPosition = MarketPosition.Flat // Will be updated if we can determine position type
                        };
                    }
                    
                    var tradeResult = _tradeResults[orderTag];
                    tradeResult.IsComplete = true;
                    tradeResult.IsLoss = true; // Cancelled/rejected orders are treated as losses
                    tradeResult.ExitPrice = averageFillPrice > 0 ? averageFillPrice : _tradeEntryPrices.ContainsKey(orderTag) ? _tradeEntryPrices[orderTag] : 0;
                    tradeResult.ExitTime = time;
                    
                    // Try to determine market position from order tag
                    if (orderTag.StartsWith("L_"))
                        tradeResult.MarketPosition = MarketPosition.Long;
                    else if (orderTag.StartsWith("S_"))
                        tradeResult.MarketPosition = MarketPosition.Short;
                    
                    DebugPrint($"[CANCELLED/REJECTED ORDER] {orderTag} marked as loss due to cancellation/rejection");
                }
            }
        }

        #region Discord Webhook Methods

        private async void SendDiscordWebhook(string content)
        {
            if (!EnableDiscordWebhooks || string.IsNullOrEmpty(DiscordWebhookUrl))
                return;

            try
            {
                // Create JSON manually since System.Text.Json is not available
                string json = "{\"content\":\"" + content.Replace("\"", "\\\"") + "\",\"username\":\"BananaAlgo\",\"avatar_url\":\"https://www.bananaoptions.com/favicon.ico\"}";
                var content2 = new StringContent(json, Encoding.UTF8, "application/json");

                // Send text only
                var response = await _httpClient.PostAsync(DiscordWebhookUrl, content2);
                if (response.IsSuccessStatusCode)
                {
                    DebugPrint($"[DISCORD] Webhook sent successfully");
                }
                else
                {
                    DebugPrint($"[DISCORD] Webhook failed: {response.StatusCode}");
                }
            }
            catch (Exception ex)
            {
                DebugPrint($"[DISCORD] Error sending webhook: {ex.Message}");
            }
        }

        private async void SendTradeDataToWebService(TradeResult tradeResult, bool isWin)
        {
            if (!EnableDiscordWebhooks)
                return;

            try
            {
                // Calculate total contracts for this trade set (all TP levels)
                int totalContracts = 0;
                double totalPnL = 0;
                double avgEntryPrice = 0;
                double avgExitPrice = 0;
                DateTime tradeTime = tradeResult.ExitTime;
                
                // Aggregate data from all contracts in the current trade set
                if (_currentTradeTags != null)
                {
                    int contractCount = 0;
                    foreach (var tag in _currentTradeTags)
                    {
                        if (_tradeResults.ContainsKey(tag) && _tradeResults[tag].IsComplete)
                        {
                            totalContracts += _tradeResults[tag].Quantity;
                            totalPnL += CalculateTradePnL(_tradeResults[tag]);
                            avgEntryPrice += _tradeResults[tag].EntryPrice * _tradeResults[tag].Quantity;
                            avgExitPrice += _tradeResults[tag].ExitPrice * _tradeResults[tag].Quantity;
                            contractCount++;
                        }
                    }
                    
                    if (contractCount > 0)
                    {
                        avgEntryPrice /= totalContracts;
                        avgExitPrice /= totalContracts;
                    }
                }
                else
                {
                    // Fallback to single trade data
                    totalContracts = tradeResult.Quantity;
                    totalPnL = CalculateTradePnL(tradeResult);
                    avgEntryPrice = tradeResult.EntryPrice;
                    avgExitPrice = tradeResult.ExitPrice;
                }

                // Create comprehensive trade data payload
                var tradeData = new
                {
                    symbol = Instrument.FullName,
                    contracts = totalContracts,
                    pnl = totalPnL,
                    tradeTime = tradeTime.ToString("yyyy-MM-dd HH:mm:ss"),
                    tradeType = tradeResult.MarketPosition == MarketPosition.Long ? "LONG" : "SHORT",
                    entryPrice = avgEntryPrice,
                    exitPrice = avgExitPrice,
                    isWin = isWin,
                    discordWebhookUrl = DiscordWebhookUrl, // Pass the Discord webhook URL to the service
                    strategyName = "BananaAlgo",
                    sessionDate = Time[0].Date.ToString("yyyy-MM-dd"),
                    consecutiveLosses = _consecutiveLosses,
                    maxConsecutiveLosses = MaxConsecutiveLosses,
                    dailyPnL = SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit - _dailyPnlStart,
                    totalTrades = SystemPerformance.AllTrades.Count
                };

                // Create JSON manually
                string json = "{\"symbol\":\"" + tradeData.symbol.Replace("\"", "\\\"") + "\"," +
                             "\"contracts\":" + tradeData.contracts + "," +
                             "\"pnl\":" + tradeData.pnl.ToString("F2") + "," +
                             "\"tradeTime\":\"" + tradeData.tradeTime + "\"," +
                             "\"tradeType\":\"" + tradeData.tradeType + "\"," +
                             "\"entryPrice\":" + tradeData.entryPrice.ToString("F2") + "," +
                             "\"exitPrice\":" + tradeData.exitPrice.ToString("F2") + "," +
                             "\"isWin\":" + tradeData.isWin.ToString().ToLower() + "," +
                             "\"discordWebhookUrl\":\"" + tradeData.discordWebhookUrl.Replace("\"", "\\\"") + "\"," +
                             "\"strategyName\":\"" + tradeData.strategyName + "\"," +
                             "\"sessionDate\":\"" + tradeData.sessionDate + "\"," +
                             "\"consecutiveLosses\":" + tradeData.consecutiveLosses + "," +
                             "\"maxConsecutiveLosses\":" + tradeData.maxConsecutiveLosses + "," +
                             "\"dailyPnL\":" + tradeData.dailyPnL.ToString("F2") + "," +
                             "\"totalTrades\":" + tradeData.totalTrades + "}";

                var content = new StringContent(json, Encoding.UTF8, "application/json");
                var response = await _httpClient.PostAsync(TradeDataWebhookUrl, content);
                
                if (response.IsSuccessStatusCode)
                {
                    DebugPrint($"[WEBHOOK] Trade data sent to web service successfully");
                }
                else
                {
                    DebugPrint($"[WEBHOOK] Failed to send trade data: {response.StatusCode}");
                }
            }
            catch (Exception ex)
            {
                DebugPrint($"[WEBHOOK] Error sending trade data: {ex.Message}");
            }
        }

        private void GenerateAndSendTradeCard(TradeResult tradeResult, bool isWin)
        {
            if (!EnableDiscordWebhooks)
                return;

            try
            {
                // Send trade data to web service for image generation
                SendTradeDataToWebService(tradeResult, isWin);
            }
            catch (Exception ex)
            {
                DebugPrint($"[WEBHOOK] Error sending trade data: {ex.Message}");
                // Fallback to text-only Discord notification
                string message = isWin ? 
                    $"🎉 **WIN** - {Instrument.FullName}\n💰 PnL: ${CalculateTradePnL(tradeResult):F2}\n📊 {tradeResult.MarketPosition} Trade" :
                    $"💸 **LOSS** - {Instrument.FullName}\n💰 PnL: ${CalculateTradePnL(tradeResult):F2}\n📊 {tradeResult.MarketPosition} Trade";
                SendDiscordWebhook(message);
            }
        }

        private string GetStrategyParametersString()
        {
            // Format connection loss handling mode
            string connLossMode = ConnectionLossHandlingMode == 0 ? "KeepRunning" : 
                                 ConnectionLossHandlingMode == 1 ? "Recalculate" : "StopStrategy";
            
            // Build formatted parameter string
            var sb = new StringBuilder();
            sb.AppendLine("**Strategy Parameters:**");
            sb.AppendLine($"```");
            sb.AppendLine($"EMAs: Fast={FastEMAPeriod}, Slow={SlowEMAPeriod}, Range={RangeEMAPeriod}");
            sb.AppendLine($"ATR: Period={ATRPeriod}, Smooth={ATRSmoothPeriod}");
            if (TPSLMode == TPSLMode.ATR)
            {
                sb.AppendLine($"TP/SL Mode: ATR | TPs: {ATRMultiplierTP1}/{ATRMultiplierTP2}/{ATRMultiplierTP3}/{ATRMultiplierTP4}/{ATRMultiplierTP5} ATR | SL: {ATRMultiplierSL} ATR");
            }
            else
            {
                sb.AppendLine($"TP/SL Mode: $ | TPs: ${DollarTP1}/${DollarTP2}/${DollarTP3}/${DollarTP4}/${DollarTP5} | SL: ${DollarSL}");
            }
            sb.AppendLine($"Contracts: {Contracts} | TP Levels: {NumTPLevels}");
            string tzName = UserTimeZone.ToString();
            sb.AppendLine($"Session: {StartHour:D2}:{StartMinute:D2}-{EndHour:D2}:{EndMinute:D2} (EST) | Chart TZ: {tzName} | Range: {RangeMinutes}min");
            sb.AppendLine($"Last Entry: {LastEntryHour:D2}:{LastEntryMinute:D2} (EST)");
            sb.AppendLine($"Risk: Daily=${MaxDailyDrawdown}");
            sb.AppendLine($"Profit Target: ${StopAfterProfitReached} | Max Losses: {MaxConsecutiveLosses}");
            sb.AppendLine($"ORB: {RequireORB} | InRange: {AllowTradingInRangeAfterBreak} | Reversal: {AllowReversalTrades}");
            sb.AppendLine($"BreakEven: {EnableBreakEvenSL} ({BreakEvenCushionTicks} ticks) | Trailing: {EnableTrailingSL} (TP{TrailingSLAtTPLevel}, {TrailingSLATRMultiplier} ATR)");
            sb.AppendLine($"VWAP Exit: {EnableVWAPEarlyExit} | VWAP StdDev Filter: {UseVWAPStdDevFilter}");
            sb.AppendLine($"ADX Filter: {UseADXFilter} (Period={ADXPeriod}, Smooth={ADXSmoothPeriod}, Min={ADXMinimum})");
            sb.AppendLine($"Delay After Loss: {DelayAfterLossMinutes} min | Consecutive Loss Stop: {EnableConsecutiveLossStop} ({MaxConsecutiveLosses})");
            sb.AppendLine($"EMA Slope: {EMASlopeThreshold} | Reverse Signal: {ReverseOnOppositeSignal}");
            sb.AppendLine($"Connection Loss: {connLossMode} | Delay: {DisconnectDelaySecondsParam}s | Restarts: {NumberRestartAttemptsParam}/{RestartsWithinMinutesParam}min");
            sb.AppendLine($"```");
            
            return sb.ToString();
        }

        private async void SendAggregatedTradeDataToWebService(double totalPnL, int totalContracts, double avgEntryPrice, 
            double avgExitPrice, MarketPosition marketPosition, bool isWin, DateTime exitTime)
        {
            if (!EnableDiscordWebhooks)
                return;

            try
            {
                string strategyParams = GetStrategyParametersString();
                DebugPrint($"[WEBHOOK DEBUG] Strategy parameters generated, length: {strategyParams?.Length ?? 0}");
                if (string.IsNullOrEmpty(strategyParams))
                {
                    DebugPrint($"[WEBHOOK DEBUG] WARNING: Strategy parameters string is empty!");
                }
                
                // Create comprehensive trade data payload with aggregated data
                var tradeData = new
                {
                    symbol = Instrument.FullName,
                    contracts = totalContracts,
                    pnl = totalPnL,
                    tradeTime = exitTime.ToString("yyyy-MM-dd HH:mm:ss"),
                    tradeType = marketPosition == MarketPosition.Long ? "LONG" : "SHORT",
                    entryPrice = avgEntryPrice,
                    exitPrice = avgExitPrice,
                    isWin = isWin,
                    discordWebhookUrl = DiscordWebhookUrl,
                    strategyName = "BananaAlgo",
                    sessionDate = Time[0].Date.ToString("yyyy-MM-dd"),
                    consecutiveLosses = _consecutiveLosses,
                    maxConsecutiveLosses = MaxConsecutiveLosses,
                    dailyPnL = SystemPerformance.AllTrades.TradesPerformance.Currency.CumProfit - _dailyPnlStart,
                    totalTrades = SystemPerformance.AllTrades.Count,
                    strategyParameters = strategyParams
                };

                // Create JSON manually - use PascalCase to match C# property name
                string escapedParams = strategyParams?.Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\r", "\\r").Replace("\n", "\\n") ?? "";
                string json = "{\"symbol\":\"" + tradeData.symbol.Replace("\"", "\\\"") + "\"," +
                             "\"contracts\":" + tradeData.contracts + "," +
                             "\"pnl\":" + tradeData.pnl.ToString("F2") + "," +
                             "\"tradeTime\":\"" + tradeData.tradeTime + "\"," +
                             "\"tradeType\":\"" + tradeData.tradeType + "\"," +
                             "\"entryPrice\":" + tradeData.entryPrice.ToString("F2") + "," +
                             "\"exitPrice\":" + tradeData.exitPrice.ToString("F2") + "," +
                             "\"isWin\":" + tradeData.isWin.ToString().ToLower() + "," +
                             "\"discordWebhookUrl\":\"" + tradeData.discordWebhookUrl.Replace("\"", "\\\"") + "\"," +
                             "\"strategyName\":\"" + tradeData.strategyName + "\"," +
                             "\"sessionDate\":\"" + tradeData.sessionDate + "\"," +
                             "\"consecutiveLosses\":" + tradeData.consecutiveLosses + "," +
                             "\"maxConsecutiveLosses\":" + tradeData.maxConsecutiveLosses + "," +
                             "\"dailyPnL\":" + tradeData.dailyPnL.ToString("F2") + "," +
                             "\"totalTrades\":" + tradeData.totalTrades + "," +
                             "\"strategyParameters\":\"" + escapedParams + "\"}";
                
                DebugPrint($"[WEBHOOK DEBUG] JSON length: {json.Length}, Contains StrategyParameters: {json.Contains("StrategyParameters")}");

                var content = new StringContent(json, Encoding.UTF8, "application/json");
                var response = await _httpClient.PostAsync(TradeDataWebhookUrl, content);
                
                if (response.IsSuccessStatusCode)
                {
                    DebugPrint($"[WEBHOOK] Aggregated trade data sent to web service successfully. Total PnL: {totalPnL:F2}, Contracts: {totalContracts}");
                }
                else
                {
                    DebugPrint($"[WEBHOOK] Failed to send aggregated trade data: {response.StatusCode}");
                }
            }
            catch (Exception ex)
            {
                DebugPrint($"[WEBHOOK] Error sending aggregated trade data: {ex.Message}");
            }
        }


        #endregion
    }

    // Trade card data structure (simplified for text-only notifications)
    public class TradeCardData
    {
        public string Symbol { get; set; } = "";
        public int Contracts { get; set; } = 0;
        public double PnL { get; set; } = 0;
        public DateTime TradeTime { get; set; } = DateTime.Now;
        public string TradeType { get; set; } = "";
        public double EntryPrice { get; set; } = 0;
        public double ExitPrice { get; set; } = 0;
    }
}