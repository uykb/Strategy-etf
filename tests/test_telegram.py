import unittest
from unittest.mock import MagicMock, patch

from src.notify.telegram import (
    build_flat_message,
    format_footer_blocks,
    send_telegram_message,
)


class TestTelegramNotifications(unittest.TestCase):
    def test_html_escaping_and_no_triple_newlines(self):
        footer = format_footer_blocks(
            fng={"emoji": "😱", "value": 20, "label": "极度恐惧 & <Test>"},
            ahr_info={"ahr_2026": 0.65, "zone_2026": "定投区间 (<1.2)", "gm200": 70000.0},
            hl_ctx={"funding_ann_pct": -15.7, "oi_usd_b": 2.188},
        )
        msg = build_flat_message(
            dt_today="2026-12-14",
            etf_display_str="$-197.2M (12-11)",
            s_sopr=1.01,
            action_str="观望/极轻仓",
            pos_rec_str="≤20%",
            notes=["测试 <标签> & 转义"],
            streak_line="",
            stale_banner="",
            footer_block=footer,
        )
        self.assertIn("&lt;Test&gt;", msg)
        self.assertIn("&amp;", msg)
        self.assertNotIn("\n\n\n", msg)

    @patch("src.notify.telegram._direct_session")
    def test_retries_plain_text_on_html_error_and_raises_on_double_fail(self, mock_session_fn):
        mock_session = MagicMock()
        mock_session_fn.return_value = mock_session

        bad_html = MagicMock(status_code=400, text="Bad Request: can't parse entities")
        ok_plain = MagicMock(status_code=200, text="ok")
        mock_session.post.side_effect = [bad_html, ok_plain]

        self.assertTrue(send_telegram_message("<b>Hello</b>", "123:ABC", "999", dry_run=False))
        self.assertEqual(mock_session.post.call_count, 2)
        second_payload = mock_session.post.call_args_list[1].kwargs["json"]
        self.assertNotIn("parse_mode", second_payload)
        self.assertEqual(second_payload["text"], "Hello")

        # Double failure must raise RuntimeError
        bad_plain = MagicMock(status_code=500, text="Internal Server Error")
        mock_session.post.side_effect = [bad_html, bad_plain]
        with self.assertRaises(RuntimeError):
            send_telegram_message("<b>Hello</b>", "123:ABC", "999", dry_run=False)


if __name__ == "__main__":
    unittest.main()
