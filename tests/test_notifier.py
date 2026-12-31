"""Tests for src/notifications/notifier.py. No test sends a real email: smtplib is always replaced."""

from __future__ import annotations

import contextlib
import io
import os
import smtplib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src.analysis.decision_engine import WAIT, decide, make_settings, read_log
from src.notifications import notifier
from src.notifications.notifier import (
    Account,
    ask_route,
    build_email,
    find_city,
    load_account,
    notify,
    notify_route,
    send_email,
)
from tests.test_decision_engine import FIRST_SEEN, NOW, REPEAT, flight

CITIES = {"YTO": "Toronto", "CUN": "Cancun"}
MORE_CITIES = CITIES | {"YMQ": "Montreal", "TYO": "Tokyo", "DEL": "New Delhi", "NYC": "New York"}
ROUTES = [{"origin": "YTO", "destination": code} for code in ("CUN", "TYO", "DEL", "NYC")]
ACCOUNT = {
    "SMTP_HOST": "smtp.example.com",
    "SMTP_PORT": "587",
    "SMTP_USER": "login@example.com",
    "SMTP_PASSWORD": "abcd efgh",
    "EMAIL_FROM": "sender@example.com",
    "EMAIL_TO": "a@example.com",
}


def one_round(**changes) -> pd.DataFrame:
    """A Buy now, a Price drop, a Wait and a No alert."""
    return decide(pd.DataFrame([
        flight(200, fresh_drop=True, prev_price=250.0, departure_date="2027-02-02", return_date="2027-02-09", **changes),
        flight(100, **changes),
        flight(300, wait_rank=0.95, departure_date="2027-02-03", **changes),
        flight(400, departure_date="2027-02-04", **changes),
    ]))


def one_route(*rows: dict) -> pd.DataFrame:
    """The answers about one route someone asked for, with every flight shown."""
    return decide(pd.DataFrame(rows), repeats=True).assign(send=True)


def text_of(message) -> str:
    return message.get_body(("plain",)).get_content()


class Emails(unittest.TestCase):
    def email(self, decisions: pd.DataFrame, cities: dict | None = None, checked: int | None = None):
        return build_email(decisions[decisions["send"]], CITIES if cities is None else cities, checked)

    def test_summary_first_then_buy_now_then_price_drops(self) -> None:
        message = self.email(one_round(), checked=727)
        self.assertEqual(message["Subject"], "1 flight to buy now: Cancun $100")
        text = text_of(message)
        self.assertTrue(text.startswith("We checked 727 flights. 1 flight is worth buying now, and 1 more just got cheaper."))
        self.assertLess(text.index("BUY NOW"), text.index("JUST GOT CHEAPER"))
        self.assertIn("Toronto to Cancun: $100\n  One way, Mon Feb 1\n  Close to the cheapest", text)
        self.assertIn("Toronto to Cancun: $200 (was $250)\n  Round trip, Tue Feb 2 to Tue Feb 9\n", text)
        self.assertIn("check the price before you book", text)
        self.assertNotIn("$300", text)  # Wait
        self.assertNotIn("$400", text)  # No alert

    def test_no_technical_words(self) -> None:
        text = text_of(self.email(one_round())).lower()
        for word in ("30-day", "average", "median", "mean", "score", "predicted", "expected", "%", "outlier"):
            self.assertNotIn(word, text)

    def test_the_subject_names_two_flights(self) -> None:
        rows = [flight(price, departure_date=f"2027-02-0{day}") for day, price in ((1, 90), (2, 95), (3, 100), (4, 104))]
        self.assertEqual(self.email(decide(pd.DataFrame(rows)))["Subject"], "4 flights to buy now: Cancun $90, Cancun $95 and 2 more")

    def test_only_price_drops(self) -> None:
        message = self.email(decide(pd.DataFrame([flight(150, fresh_drop=True, prev_price=200.0)])))
        self.assertEqual(message["Subject"], "1 flight just got cheaper: Cancun $150")
        self.assertIn("Nothing is a clear buy right now, but 1 flight just got cheaper.", text_of(message))

    def test_notes(self) -> None:
        cases = {
            "below the low": (flight(90), "The cheapest we've seen"),
            "just above the low": (flight(104), "Close to the cheapest we've seen"),
            "a drop that is still dear": (flight(210, fresh_drop=True, prev_price=260.0), "Still expensive for this route"),
            "an outlier": (flight(90, is_outlier=True), "double-check it"),
        }
        for name, (row, words) in cases.items():
            with self.subTest(name):
                self.assertIn(words, text_of(self.email(decide(pd.DataFrame([row])))))
        fair_drop = text_of(self.email(decide(pd.DataFrame([flight(150, fresh_drop=True, prev_price=200.0)]))))
        self.assertNotIn("Still expensive", fair_drop)

    def test_first_time_seen_and_dearer_prices_have_no_was(self) -> None:
        for row in (flight(90, **FIRST_SEEN), flight(90, prev_price=80.0)):
            self.assertNotIn("was", text_of(self.email(decide(pd.DataFrame([row])))).split("BUY NOW")[1])

    def test_html_has_the_same_flights_and_is_escaped(self) -> None:
        page = self.email(one_round(), {"CUN": "<Cancun>"}).get_body(("html",)).get_content()
        self.assertIn("YTO to &lt;Cancun&gt;: $100", page)
        self.assertIn("YTO to &lt;Cancun&gt;: $200", page)

    def test_wait_can_be_sent_too(self) -> None:
        rows = pd.DataFrame([flight(300, wait_rank=0.95)])
        text = text_of(self.email(decide(rows, make_settings({"send": [WAIT]}))))
        self.assertIn("1 flight may get cheaper soon, so it's better to wait.", text)
        self.assertIn("BETTER TO WAIT", text)

    def test_no_alerts_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            build_email(one_round().iloc[:0])


class RouteEmails(unittest.TestCase):
    def email(self, *rows: dict):
        return build_email(one_route(*rows), CITIES, len(rows), asked=True)

    def test_good_prices(self) -> None:
        message = self.email(
            flight(100), flight(95, departure_date="2027-02-02"), flight(200, fresh_drop=True, departure_date="2027-02-03"),
        )
        self.assertEqual(message["Subject"], "Toronto to Cancun: 2 flights to buy now, from $95")
        self.assertTrue(text_of(message).startswith(
            "We checked 3 flights from Toronto to Cancun. 2 flights are worth buying now, and 1 more just got cheaper."
        ))

    def test_without_a_good_price_it_shows_the_cheapest(self) -> None:
        round_trip = {"trip_type": "round_trip", "return_date": "2027-02-09", "route_min_30d": 300.0}
        message = self.email(flight(400, **round_trip), flight(150), flight(140, departure_date="2027-02-02"))
        self.assertEqual(message["Subject"], "Toronto to Cancun: no great price yet, cheapest $140")
        text = text_of(message)
        self.assertIn("Nothing is a clear buy right now, so here are the cheapest flights.", text)
        self.assertIn("In the past month it was as low as $100 one way and $300 round trip.", text)
        self.assertLess(text.index("$140"), text.index("$150"))  # one way first, cheapest first
        self.assertLess(text.index("$150"), text.index("$400"))

    def test_a_price_that_may_fall_says_wait(self) -> None:
        message = self.email(flight(150, wait_rank=0.95))
        self.assertEqual(message["Subject"], "Toronto to Cancun: no great price yet, cheapest $150")
        self.assertIn("1 flight may get cheaper soon, so it's better to wait.", text_of(message))

    def test_a_route_without_a_past(self) -> None:
        text = text_of(self.email(flight(200, route_min_30d=float("nan"), price_vs_route_min_30d=float("nan"))))
        self.assertNotIn("In the past month", text)
        self.assertNotIn("nan", text)

    def test_an_older_price_says_so(self) -> None:
        for days, words in ((0, None), (1, None), (2, "This price is 2 days old, so it may be gone.")):
            with self.subTest(days=days):
                text = text_of(self.email(flight(100, found_at=NOW.normalize() - pd.Timedelta(days=days))))
                self.assertIn(words, text) if words else self.assertNotIn("days old", text)

    def test_no_technical_words(self) -> None:
        text = text_of(self.email(flight(150), flight(160, wait_rank=0.95), flight(100, **REPEAT))).lower()
        for word in ("30-day", "average", "median", "mean", "score", "predicted", "expected", "%", "outlier", "no alert"):
            self.assertNotIn(word, text)


class Asking(unittest.TestCase):
    def ask(self, *typed, routes: list[dict] = ROUTES) -> tuple[str, str]:
        self.screen = io.StringIO()
        with mock.patch("builtins.input", side_effect=typed) as self.input, contextlib.redirect_stdout(self.screen):
            return ask_route(routes, MORE_CITIES)

    def test_a_city_can_be_a_code_a_name_or_part_of_one_name(self) -> None:
        choices = {route["destination"]: MORE_CITIES[route["destination"]] for route in ROUTES}
        cases = {"TYO": "TYO", "tyo": "TYO", " Tokyo ": "TYO", "Canc\u00fan": "CUN", "delhi": "DEL",
                 "new": None, "to": None, "Rome": None}  # "new" fits New York and New Delhi; "to" is too short
        for typed, code in cases.items():
            with self.subTest(typed):
                self.assertEqual(find_city(typed, choices), code)

    def test_asks_from_and_to(self) -> None:
        self.assertEqual(self.ask("toronto", "tokyo"), ("YTO", "TYO"))
        self.assertIn("To can be: Cancun, New Delhi, New York, Tokyo", self.screen.getvalue())

    def test_enter_takes_the_only_city(self) -> None:
        self.assertEqual(self.ask("", "TYO"), ("YTO", "TYO"))
        self.assertIn("Enter for Toronto", self.input.call_args_list[0].args[0])

    def test_asks_again_until_it_is_a_city_we_have(self) -> None:
        self.assertEqual(self.ask("Rome", "toronto", "", "Rome", "tokyo"), ("YTO", "TYO"))
        self.assertIn("We only have prices for: Toronto\n", self.screen.getvalue())
        self.assertEqual(self.screen.getvalue().count("We only have prices for: Cancun, New Delhi, New York, Tokyo"), 2)

    def test_to_only_offers_the_routes_of_that_city(self) -> None:
        routes = ROUTES + [{"origin": "YMQ", "destination": "CUN"}]
        self.assertEqual(self.ask("Montreal", "tokyo", "", routes=routes), ("YMQ", "CUN"))

    def test_stopping_gives_a_short_message(self) -> None:
        for stop in (EOFError, KeyboardInterrupt):
            with self.subTest(stop.__name__), self.assertRaisesRegex(ValueError, "no city was chosen"):
                self.ask("", stop)


class AccountSettings(unittest.TestCase):
    def test_reads_the_environment(self) -> None:
        with mock.patch.dict(os.environ, ACCOUNT | {"EMAIL_TO": "a@example.com, b@example.com,"}):
            account = load_account()
        self.assertEqual((account.host, account.port), ("smtp.example.com", 587))
        self.assertEqual((account.user, account.password), ("login@example.com", "abcdefgh"))
        self.assertEqual((account.sender, account.receivers), ("sender@example.com", ["a@example.com", "b@example.com"]))

    def test_the_error_names_what_is_missing_but_shows_no_value(self) -> None:
        with mock.patch.dict(os.environ, ACCOUNT | {"EMAIL_TO": " "}):
            with self.assertRaises(ValueError) as caught:
                load_account()
        self.assertIn("EMAIL_TO", str(caught.exception))
        self.assertNotIn("abcd", str(caught.exception))

    def test_the_port_must_be_a_number(self) -> None:
        with mock.patch.dict(os.environ, ACCOUNT | {"SMTP_PORT": "tls"}), self.assertRaisesRegex(ValueError, "SMTP_PORT"):
            load_account()

    def test_printing_the_account_hides_the_password(self) -> None:
        with mock.patch.dict(os.environ, ACCOUNT):
            self.assertNotIn("abcdefgh", repr(load_account()))


class Sending(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.log = Path(folder.name) / "decisions.jsonl"
        for patch in (mock.patch.dict(os.environ, ACCOUNT), mock.patch.object(notifier.smtplib, "SMTP"),
                      mock.patch.object(notifier.smtplib, "SMTP_SSL")):
            patch.start()
            self.addCleanup(patch.stop)
        self.server = notifier.smtplib.SMTP.return_value
        for connection in (self.server, notifier.smtplib.SMTP_SSL.return_value):
            connection.__enter__.return_value = connection
            connection.send_message.return_value = {}

    def test_sends_once_and_saves_the_round(self) -> None:
        soon = NOW + pd.Timedelta(hours=1)
        self.assertEqual(notify(one_round(), self.log, soon), "Emailed 2 alerts")
        self.server.login.assert_called_once_with("login@example.com", "abcdefgh")
        self.assertEqual(self.server.send_message.call_args.kwargs["to_addrs"], ["a@example.com"])
        self.assertEqual(len(read_log(self.log)), 4)

        self.assertIn("already handled", notify(one_round(), self.log, soon))
        self.assertEqual(self.server.send_message.call_count, 1)

    def test_the_login_is_only_sent_after_encryption(self) -> None:
        notify(one_round(), self.log, NOW)
        self.assertEqual(notifier.smtplib.SMTP.call_args.args, ("smtp.example.com", 587))
        steps = [call[0] for call in self.server.method_calls]
        self.assertLess(steps.index("starttls"), steps.index("login"))
        self.assertTrue(self.server.starttls.call_args.kwargs["context"].check_hostname)

    def test_no_encryption_means_no_login(self) -> None:
        self.server.starttls.side_effect = smtplib.SMTPNotSupportedError("no STARTTLS")
        with self.assertRaises(smtplib.SMTPException):
            notify(one_round(), self.log, NOW)
        self.server.login.assert_not_called()
        self.server.close.assert_called_once()

    def test_port_465_is_encrypted_from_the_start(self) -> None:
        with mock.patch.dict(os.environ, {"SMTP_PORT": "465"}):
            notify(one_round(), self.log, NOW)
        notifier.smtplib.SMTP.assert_not_called()
        self.assertTrue(notifier.smtplib.SMTP_SSL.call_args.kwargs["context"].check_hostname)
        notifier.smtplib.SMTP_SSL.return_value.send_message.assert_called_once()

    def test_a_failed_email_is_not_saved_so_it_can_be_tried_again(self) -> None:
        self.server.send_message.side_effect = smtplib.SMTPServerDisconnected("connection lost")
        with self.assertRaises(smtplib.SMTPException):
            notify(one_round(), self.log, NOW)
        self.assertTrue(read_log(self.log).empty)

        self.server.send_message.side_effect = None
        self.assertEqual(notify(one_round(), self.log, NOW), "Emailed 2 alerts")

    def test_old_prices_are_not_sent(self) -> None:
        with self.assertRaisesRegex(ValueError, "30 hours old"):
            notify(one_round(), self.log, NOW + pd.Timedelta(hours=30))
        self.server.send_message.assert_not_called()
        self.assertTrue(read_log(self.log).empty)

    def test_a_round_without_alerts_is_saved_but_not_emailed(self) -> None:
        quiet = decide(pd.DataFrame([flight(400)]))
        self.assertIn("No alerts", notify(quiet, self.log, NOW))
        self.server.send_message.assert_not_called()
        self.assertEqual(len(read_log(self.log)), 1)

    def test_a_route_is_emailed_every_time_and_never_saved(self) -> None:
        with mock.patch.object(notifier, "load_city_names", return_value=CITIES), \
             mock.patch.object(notifier, "append_log") as save:
            for _ in range(2):
                sent = notify_route(one_route(flight(400)), NOW)
                self.assertEqual(sent, "Email sent: Toronto to Cancun: no great price yet, cheapest $400")
        self.assertEqual(self.server.send_message.call_count, 2)
        save.assert_not_called()

    def test_old_prices_of_a_route_are_not_sent(self) -> None:
        with self.assertRaisesRegex(ValueError, "30 hours old"):
            notify_route(one_route(flight(100)), NOW + pd.Timedelta(hours=30))
        self.server.send_message.assert_not_called()

    def test_several_receivers_do_not_see_each_other(self) -> None:
        decisions = one_round()
        message = build_email(decisions[decisions["send"]])
        receivers = ["a@example.com", "b@example.com"]
        send_email(message, Account("smtp.example.com", 587, "login", "x", "sender@example.com", receivers))
        self.assertEqual(self.server.send_message.call_args.kwargs["to_addrs"], receivers)
        self.assertEqual(message["To"], "sender@example.com")
        self.assertNotIn("b@example.com", message.as_string())


class Commands(unittest.TestCase):
    """main() with typed answers. The data, the models and the sending are replaced, and .env is never read."""

    def setUp(self) -> None:
        replaced = mock.patch.multiple(
            notifier, load_dotenv=mock.DEFAULT, send_email=mock.DEFAULT, append_log=mock.DEFAULT, _refuse_old_prices=mock.DEFAULT,
            load_routes=mock.Mock(return_value=ROUTES), load_city_names=mock.Mock(return_value=MORE_CITIES),
            route_decisions=mock.Mock(return_value=one_route(flight(100))), latest_decisions=mock.Mock(return_value=one_round()),
        )
        for patch in (mock.patch.dict(os.environ, ACCOUNT), replaced):
            patch.start()
            self.addCleanup(patch.stop)

    def run_main(self, *arguments: str, typed: tuple = ()) -> str:
        screen = io.StringIO()
        with mock.patch("sys.argv", ["notifier", *arguments]), contextlib.redirect_stdout(screen), \
             mock.patch("builtins.input", side_effect=typed) as self.input:
            notifier.main()
        return screen.getvalue()

    def test_asks_from_and_to_then_emails_that_route(self) -> None:
        screen = self.run_main(typed=("toronto", "cancun"))
        self.assertEqual(notifier.route_decisions.call_args.args[:2], ("YTO", "CUN"))
        self.assertEqual(notifier.send_email.call_args.args[0]["Subject"], "Toronto to Cancun: 1 flight to buy now, from $100")
        self.assertIn("Checking Toronto to Cancun", screen)
        self.assertIn("Email sent: Toronto to Cancun", screen)

    def test_preview_asks_but_sends_nothing(self) -> None:
        with mock.patch.dict(os.environ, {"EMAIL_TO": ""}):  # it needs no mail settings either
            screen = self.run_main("--preview", typed=("", "cancun"))
        self.assertIn("Subject: Toronto to Cancun: 1 flight to buy now, from $100", screen)
        notifier.send_email.assert_not_called()

    def test_all_never_asks(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            self.assertIn("Emailed 2 alerts", self.run_main("--all", "--log-file", f"{folder}/log.jsonl"))
        self.input.assert_not_called()
        notifier.append_log.assert_called_once()
        self.assertIn("Subject: 1 flight to buy now", self.run_main("--all", "--preview"))
        notifier.send_email.assert_called_once()

    def test_a_missing_mail_setting_stops_it_before_the_questions(self) -> None:
        with mock.patch.dict(os.environ, {"EMAIL_TO": ""}), self.assertRaisesRegex(SystemExit, "EMAIL_TO"):
            self.run_main(typed=("", "cancun"))
        self.input.assert_not_called()

    def test_stopping_at_a_question_sends_nothing(self) -> None:
        with self.assertRaisesRegex(SystemExit, "Nothing was sent: no city was chosen"):
            self.run_main(typed=("", KeyboardInterrupt))
        notifier.send_email.assert_not_called()


if __name__ == "__main__":
    unittest.main()
