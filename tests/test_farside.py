import unittest
import pandas as pd

from src.data.farside import check_etf_freshness, parse_farside_html, sanitize_etf_df


class TestFarsideParserAndFreshness(unittest.TestCase):
    def test_ignores_summary_table_and_incomplete_total_row(self):
        html_doc = """
        <html><body>
          <table>
            <tr><th>Metric</th><th>Cumulative</th></tr>
            <tr><td>11 Jan 2024</td><td>57,767.0</td></tr>
          </table>
          <table>
            <tr><th>Date</th><th>IBIT</th><th>FBTC</th><th>GBTC</th><th>Total</th></tr>
            <tr><td>10 Dec 2026</td><td>100.5</td><td>20.0</td><td>(161.3)</td><td>(40.8)</td></tr>
            <tr><td>11 Dec 2026</td><td>150.0</td><td>(50.0)</td><td>(297.2)</td><td>(197.2)</td></tr>
            <tr><td>12 Dec 2026</td><td>1,234.5</td><td>10.0</td><td>(50.0)</td><td>-</td></tr>
            <tr><td>13 Dec 2026</td><td>9999.0</td><td>0.0</td><td>0.0</td><td>6000.0</td></tr>
          </table>
        </body></html>
        """
        df = parse_farside_html(html_doc, max_abs_daily_m=5000.0)
        self.assertEqual(len(df), 2)
        self.assertEqual(df["date"].dt.strftime("%Y-%m-%d").tolist(), ["2026-12-10", "2026-12-11"])
        self.assertAlmostEqual(df.iloc[0]["etf_flow"], -40.8)
        self.assertAlmostEqual(df.iloc[1]["etf_flow"], -197.2)

    def test_sanitize_removes_outliers_and_duplicates(self):
        raw = pd.DataFrame(
            [
                {"date": "2024-01-11", "etf_flow": 57767.0},
                {"date": "2026-12-11", "etf_flow": 0.0},
                {"date": "2026-12-11", "etf_flow": -197.2},
            ]
        )
        clean = sanitize_etf_df(raw, max_abs_daily_m=5000.0)
        self.assertEqual(len(clean), 1)
        self.assertEqual(clean.iloc[0]["date"].strftime("%Y-%m-%d"), "2026-12-11")
        self.assertAlmostEqual(clean.iloc[0]["etf_flow"], -197.2)

    def test_freshness_weekend_vs_stale(self):
        df_etf = pd.DataFrame([{"date": pd.Timestamp("2026-12-11"), "etf_flow": -197.2}])  # Friday
        monday_check = check_etf_freshness(df_etf, ref_date=pd.Timestamp("2026-12-14"), max_stale_days=4)
        self.assertEqual(monday_check["calendar_lag_days"], 3)
        self.assertFalse(monday_check["is_stale"])

        stale_check = check_etf_freshness(df_etf, ref_date=pd.Timestamp("2026-12-17"), max_stale_days=4)
        self.assertEqual(stale_check["calendar_lag_days"], 6)
        self.assertTrue(stale_check["is_stale"])


if __name__ == "__main__":
    unittest.main()
