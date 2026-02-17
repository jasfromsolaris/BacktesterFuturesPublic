// ──────────────────────────────────────────────────────────
// ExportBars — NinjaScript Strategy
// Dumps the exact 1-minute OHLCV data NinjaTrader uses to a file.
//
// HOW TO USE:
// 1. In NinjaTrader, go to: Tools > NinjaScript Editor
// 2. Right-click Strategies > New Strategy, paste this code
// 3. Compile (F5)
// 4. Apply to the SAME chart/instrument you backtested on (MNQ continuous)
// 5. Run once — it writes all bars to the output file
// 6. The file will be at: C:\Users\jazz0\Downloads\BacktesterFutures\NT_BarExport.txt
// ──────────────────────────────────────────────────────────

#region Using declarations
using System;
using System.IO;
using NinjaTrader.Cbi;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.Strategies;
#endregion

namespace NinjaTrader.NinjaScript.Strategies
{
    public class ExportBars : Strategy
    {
        private string filePath = @"C:\Users\jazz0\Downloads\BacktesterFutures\NT_BarExport.txt";
        private StreamWriter writer;

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Description = "Exports bar data to file";
                Name = "ExportBars";
                Calculate = Calculate.OnBarClose;
                BarsRequiredToTrade = 0;
            }
            else if (State == State.Configure)
            {
                // nothing
            }
            else if (State == State.DataLoaded)
            {
                writer = new StreamWriter(filePath, false);
            }
            else if (State == State.Terminated)
            {
                if (writer != null)
                {
                    writer.Flush();
                    writer.Close();
                    writer.Dispose();
                }
            }
        }

        protected override void OnBarUpdate()
        {
            if (writer == null) return;

            // Format: YYYYMMDD HHMMSS;Open;High;Low;Close;Volume
            string line = string.Format("{0:yyyyMMdd HHmmss};{1};{2};{3};{4};{5}",
                Time[0],
                Open[0],
                High[0],
                Low[0],
                Close[0],
                (long)Volume[0]);

            writer.WriteLine(line);
        }
    }
}
