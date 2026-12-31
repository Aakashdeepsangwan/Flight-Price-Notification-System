"""Notifier: emails what the Decision Engine says, about one route you ask for or about every route.

    python -m src.notifications.notifier             ask From and To, then email that route
    python -m src.notifications.notifier --all       every route: email the newest round's alerts
    python -m src.notifications.notifier --preview   only print the email (also with --all)
    python -m src.notifications.notifier --test      send a short test email, to check the setup

`make` lists shorter names for these.

It sends over SMTP, so any email service works (Brevo, Resend, Gmail) without changing the code.
It needs six values in .env (or as GitHub secrets), see .env.example:

    SMTP_HOST, SMTP_PORT       the service's mail server
    SMTP_USER, SMTP_PASSWORD   the login the service gives you: a key made for SMTP, never your
                               normal email password
    EMAIL_FROM                 the address the alerts come from; the service must have confirmed it
    EMAIL_TO                   who gets the alerts; separate several addresses with commas

One route always gets an email, because someone asked: its good prices or, if there are none, its
cheapest flights (route_decisions). Nothing is saved, so asking never changes what --all sends.

--all works in this order:

    1. Stop if this round is already in the log, so running it twice never emails twice.
    2. Stop if the round is older than MAX_ROUND_AGE_HOURS: those prices may be gone.
    3. Send the email. If that fails, stop here with an error, and running it again tries again.
    4. Save the decisions to data/logs/decisions.jsonl. This comes last, so the engine's cooldown
       only counts alerts that were really emailed.

A round without alerts sends no email, but its decisions are still saved.

The email is written for travellers: a short summary, then what to buy, in everyday words. The
numbers behind each answer stay in the engine's `reason` and in the log.
"""

from __future__ import annotations

import html
import json
import os
import smtplib
import ssl
import unicodedata
from dataclasses import dataclass, field
from email.message import EmailMessage
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.analysis.decision_engine import (
    BUY_NOW,
    DEFAULT_LOG,
    DEFAULT_SETTINGS_FILE,
    NO_ALERT,
    PRICE_DROP,
    WAIT,
    append_log,
    latest_decisions,
    load_settings,
    read_log,
    route_decisions,
)
from src.analysis.features import DEFAULT_RUNS_LOG
from src.ingestion.fetch_multi import DEFAULT_ROUTES_PATH, load_routes

SSL_PORTS = (465, 2465)  # encrypted from the first byte; every other port switches to encryption first (STARTTLS)
SMTP_TIMEOUT_SECONDS = 30
MAX_ROUND_AGE_HOURS = 24
CITY_NAMES_FILE = Path("data/reference/cities.json")

STILL_EXPENSIVE = 2.0  # a price this many times the route's 30-day low is called expensive, even after a drop
OLD_PRICE_DAYS = 2  # a price found this many days ago gets a note that it may be gone

# Each answer's heading and what it means for the reader, in the order they appear.
SECTIONS = {
    BUY_NOW: ("Buy now", "These are great prices for their routes."),
    PRICE_DROP: ("Just got cheaper", "Worth a look if you want these dates, but not the best prices we've seen."),
    WAIT: ("Better to wait", "These may get cheaper in the next week."),
    NO_ALERT: ("Cheapest right now", "Not great prices for this route, just the lowest we see."),  # only when asked
}
FOOTER = "Prices are in US dollars and can change quickly, so check the price before you book."


# ------------------------------------------------------------------------- email


def build_email(
    alerts: pd.DataFrame, cities: dict[str, str] | None = None, checked: int | None = None, asked: bool = False
) -> EmailMessage:
    """One email for all the alerts, as plain text and as HTML. It has no sender or receiver yet.

    `checked` is how many flights were checked, for the summary. `asked=True` is for the one route
    someone asked about: the subject and the summary then name that route.
    """
    if alerts.empty:
        raise ValueError("There are no alerts to write about")
    cities = cities or {}
    route = _route(alerts.iloc[0], cities) if asked else None
    order = ["trip_type", "price"] if asked else ["price_vs_route_min_30d", "price"]
    groups = {}
    for answer in SECTIONS:
        rows = alerts[alerts["answer"] == answer].sort_values(order).to_dict("records")
        if rows:
            groups[answer] = rows

    summary = _summary({answer: len(rows) for answer, rows in groups.items()}, checked, route)
    text, page = [summary, ""], [f"<p>{html.escape(summary)}</p>"]
    for answer, rows in groups.items():
        heading, meaning = SECTIONS[answer]
        if answer == NO_ALERT:
            meaning += _past_lows(rows)
        text += [heading.upper(), meaning, ""]
        page.append(f"<h2>{html.escape(heading)}</h2><p>{html.escape(meaning)}</p>")
        for row in rows:
            title, dates, note = _title(row, cities), _dates(row), _note(row)
            text += [title, f"  {dates}", f"  {note}", ""] if note else [title, f"  {dates}", ""]
            lines = "<br>".join(html.escape(line) for line in (dates, note) if line)
            page.append(f"<p><b>{html.escape(title)}</b><br>{lines}</p>")
    text.append(FOOTER)
    page.append(f"<hr><p><small>{html.escape(FOOTER)}</small></p>")

    message = EmailMessage()
    message["Subject"] = _route_subject(groups, route) if route else _subject(groups, cities)
    message.set_content("\n".join(text))
    message.add_alternative(
        f'<html><body style="font-family: Arial, sans-serif; max-width: 640px">{"".join(page)}</body></html>',
        subtype="html",
    )
    return message


def _subject(groups: dict[str, list[dict]], cities: dict[str, str]) -> str:
    """4 flights to buy now: Tokyo $376, Singapore $503 and 2 more (about the most important answer only)"""
    answer, rows = next(iter(groups.items()))
    flights = _count(len(rows))
    start = {BUY_NOW: f"{flights} to buy now", PRICE_DROP: f"{flights} just got cheaper", WAIT: f"{flights} to wait for"}
    named = ", ".join(f"{cities.get(row['destination'], row['destination'])} ${row['price']:,.0f}" for row in rows[:2])
    return f"{start[answer]}: {named}" + (f" and {len(rows) - 2} more" if len(rows) > 2 else "")


def _route_subject(groups: dict[str, list[dict]], route: str) -> str:
    """Toronto to Tokyo: 2 flights to buy now, from $376"""
    if BUY_NOW in groups:
        prices, says = [row["price"] for row in groups[BUY_NOW]], f"{_count(len(groups[BUY_NOW]))} to buy now, from"
    else:
        prices, says = [row["price"] for rows in groups.values() for row in rows], "no great price yet, cheapest"
    return f"{route}: {says} ${min(prices):,.0f}"


def _summary(counts: dict[str, int], checked: int | None, route: str | None = None) -> str:
    """The whole email in one or two sentences. `route` is the one route someone asked about."""
    buy, drop, wait = (counts.get(answer, 0) for answer in (BUY_NOW, PRICE_DROP, WAIT))
    parts = [f"We checked {_count(checked)}{f' from {route}' if route else ''}."] if checked else []
    if buy:
        parts.append(f"{_count(buy)} {'is' if buy == 1 else 'are'} worth buying now" + (f", and {drop} more just got cheaper." if drop else "."))
    elif drop:
        parts.append(f"Nothing is a clear buy right now, but {_count(drop)} just got cheaper.")
    elif route:
        parts.append("Nothing is a clear buy right now, so here are the cheapest flights.")
    if wait:
        parts.append(f"{_count(wait)} may get cheaper soon, so it's better to wait.")
    return " ".join(parts)


def _count(flights: int) -> str:
    return f"{flights:,} flight" + ("" if flights == 1 else "s")


def _route(row: dict | pd.Series, cities: dict[str, str]) -> str:
    """Toronto to Tokyo"""
    return " to ".join(cities.get(row[column], row[column]) for column in ("origin", "destination"))


def _title(row: dict, cities: dict[str, str]) -> str:
    """Toronto to Tokyo: $376 (was $474)"""
    price, before = f"${row['price']:,.0f}", row["prev_price"]
    was = f" (was ${before:,.0f})" if pd.notna(before) and round(before) > round(row["price"]) else ""
    return f"{_route(row, cities)}: {price}{was}"


def _dates(row: dict) -> str:
    """One way, Sun Jan 17"""
    days = [pd.Timestamp(day) for day in (row["departure_date"], row["return_date"]) if day]
    shown = " to ".join(f"{day:%a %b} {day.day}" for day in days)
    return f"{'Round trip' if len(days) == 2 else 'One way'}, {shown}"


def _past_lows(rows: list[dict]) -> str:
    """In the past month it was as low as $540 one way and $980 round trip. (Empty without a past.)"""
    lows = {"round trip" if row["return_date"] else "one way": row["route_min_30d"] for row in rows}
    known = [f"${low:,.0f} {kind}" for kind, low in lows.items() if pd.notna(low)]
    return f" In the past month it was as low as {' and '.join(known)}." if known else ""


def _note(row: dict) -> str:
    """What the reader should know about this price, in everyday words. Empty if there is nothing to add."""
    notes = []
    against_low = row["price_vs_route_min_30d"]
    if row["answer"] == BUY_NOW:
        if against_low < 1:
            notes.append("The cheapest we've seen on this route in the past month.")
        else:
            notes.append("Close to the cheapest we've seen on this route in the past month.")
    elif row["answer"] == PRICE_DROP and against_low >= STILL_EXPENSIVE:
        notes.append("Still expensive for this route, so only if you need these dates.")
    days_old = (row["round_at"].normalize() - row["found_at"].normalize()).days
    if days_old >= OLD_PRICE_DAYS:
        notes.append(f"This price is {days_old} days old, so it may be gone.")
    if row["warning"]:
        notes.append("This flight's price has been moving unusually, so double-check it.")
    return " ".join(notes)


def load_city_names(path: Path = CITY_NAMES_FILE) -> dict[str, str]:
    """City code -> name from the file the collector keeps; without it, emails show the codes."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# ------------------------------------------------------------------------ asking


def ask_route(routes: list[dict[str, str]], cities: dict[str, str]) -> tuple[str, str]:
    """Ask From and To, and return their codes. Only routes we collect prices for can be chosen."""
    origin = ask_city("From", {route["origin"]: cities.get(route["origin"], route["origin"]) for route in routes})
    there = [route["destination"] for route in routes if route["origin"] == origin]
    return origin, ask_city("To", {code: cities.get(code, code) for code in there})


def ask_city(question: str, choices: dict[str, str]) -> str:
    """Ask until the answer is one of the choices (code -> name), and return its code. Enter takes the only choice."""
    names = ", ".join(sorted(choices.values()))
    only = next(iter(choices)) if len(choices) == 1 else None
    if not only:
        print(f"{question} can be: {names}")
    while True:
        try:
            answer = input(f"{question} (Enter for {choices[only]}): " if only else f"{question}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            raise ValueError("no city was chosen") from None
        code = find_city(answer, choices) if answer else only
        if code:
            return code
        print(f"We only have prices for: {names}")


def find_city(answer: str, choices: dict[str, str]) -> str | None:
    """The code of a city typed as "TYO", "tokyo", or a part that fits one name only ("delhi"); else None."""
    typed = _plain(answer)
    for code, name in choices.items():
        if typed in (_plain(code), _plain(name)):
            return code
    fits = [code for code, name in choices.items() if typed in _plain(name)]
    return fits[0] if len(typed) >= 3 and len(fits) == 1 else None


def _plain(text: str) -> str:
    """Lower case and without accents: "Montréal " -> "montreal"."""
    letters = unicodedata.normalize("NFKD", text)
    return "".join(letter for letter in letters if not unicodedata.combining(letter)).casefold().strip()


# ----------------------------------------------------------------------- sending


@dataclass(frozen=True)
class Account:
    """How to reach the email service, and who the alerts go from and to."""

    host: str
    port: int
    user: str
    password: str = field(repr=False)  # never printed
    sender: str
    receivers: list[str]


def load_account() -> Account:
    """The email settings from the environment. Errors name the setting that is wrong, never its value."""
    names = ("SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD", "EMAIL_FROM", "EMAIL_TO")
    values = {name: os.environ.get(name, "").strip() for name in names}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ValueError(f"Set {', '.join(missing)} in your .env file (see .env.example)")
    if not values["SMTP_PORT"].isdigit():
        raise ValueError("SMTP_PORT in your .env file must be a number, such as 587")
    return Account(
        host=values["SMTP_HOST"],
        port=int(values["SMTP_PORT"]),
        user=values["SMTP_USER"],
        password=values["SMTP_PASSWORD"].replace(" ", ""),  # Google shows its app passwords with spaces
        sender=values["EMAIL_FROM"],
        receivers=[address.strip() for address in values["EMAIL_TO"].split(",") if address.strip()],
    )


def _connect(account: Account) -> smtplib.SMTP:
    """An encrypted connection to the mail server, whose certificate is checked before the login is sent."""
    safe = ssl.create_default_context()
    if account.port in SSL_PORTS:
        return smtplib.SMTP_SSL(account.host, account.port, timeout=SMTP_TIMEOUT_SECONDS, context=safe)
    server = smtplib.SMTP(account.host, account.port, timeout=SMTP_TIMEOUT_SECONDS)
    try:
        server.starttls(context=safe)
    except Exception:
        server.close()
        raise
    return server


def send_email(message: EmailMessage, account: Account) -> None:
    """Send one email. Several receivers don't see each other's addresses. Raises if it fails."""
    receivers = account.receivers
    message["From"] = account.sender
    message["To"] = receivers[0] if len(receivers) == 1 else account.sender
    with _connect(account) as server:
        server.login(account.user, account.password)
        refused = server.send_message(message, from_addr=account.sender, to_addrs=receivers)
    if refused:
        print(f"Warning: {len(refused)} of {len(receivers)} addresses were refused")


def notify(decisions: pd.DataFrame, log_file: Path = DEFAULT_LOG, now: pd.Timestamp | None = None) -> str:
    """Email one round's alerts and save its decisions; returns what happened. Order: see the module docstring."""
    round_at = decisions["round_at"].iloc[0]
    if (read_log(log_file)["round_at"] == round_at).any():
        return f"The round of {round_at:%b %d %H:%M} UTC was already handled, so nothing was sent"
    _refuse_old_prices(round_at, now)

    alerts = decisions[decisions["send"]]
    if len(alerts):
        send_email(build_email(alerts, load_city_names(), len(decisions)), load_account())
    append_log(decisions, log_file)
    return f"Emailed {len(alerts)} alerts" if len(alerts) else "No alerts in this round, so no email was sent"


def notify_route(decisions: pd.DataFrame, now: pd.Timestamp | None = None) -> str:
    """Email the answers about the one route someone asked for (route_decisions); returns what happened."""
    _refuse_old_prices(decisions["round_at"].iloc[0], now)
    message = build_email(decisions[decisions["send"]], load_city_names(), len(decisions), asked=True)
    send_email(message, load_account())
    return f"Email sent: {message['Subject']}"


def _refuse_old_prices(round_at: pd.Timestamp, now: pd.Timestamp | None) -> None:
    age = ((now or pd.Timestamp.now(tz="UTC")) - round_at) / pd.Timedelta(hours=1)
    if age > MAX_ROUND_AGE_HOURS:
        raise ValueError(f"The newest prices are {age:.0f} hours old, so nothing was sent. Get new ones first (git pull)")


# --------------------------------------------------------------------------- run


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Ask From and To, then email what the Decision Engine says about that route")
    parser.add_argument("--runs-log", type=Path, default=DEFAULT_RUNS_LOG)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS_FILE)
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--all", action="store_true", help="don't ask: email the new alerts of every route, and save them")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--preview", action="store_true", help="only print the email: send and save nothing")
    action.add_argument("--test", action="store_true", help="send a short test email")
    args = parser.parse_args()
    load_dotenv()

    try:
        if args.test:
            account = load_account()
            message = EmailMessage()
            message["Subject"] = "Flight alerts: test"
            message.set_content("It works. Your flight alerts will arrive at this address.")
            send_email(message, account)
            print(f"Test email handed to {account.host} for {len(account.receivers)} address(es). Check the inbox, and spam")
            return

        settings, cities = load_settings(args.settings), load_city_names()
        if args.all:
            decisions = latest_decisions(args.runs_log, settings, args.log_file)
        else:
            if not args.preview:
                load_account()  # a missing mail setting should stop it before the questions, not after them
            origin, destination = ask_route(load_routes(DEFAULT_ROUTES_PATH), cities)
            route = _route({"origin": origin, "destination": destination}, cities)
            print(f"Checking {route}. This takes about 15 seconds...", flush=True)
            decisions = route_decisions(origin, destination, args.runs_log, settings)
        if not args.preview:
            print(notify(decisions, args.log_file) if args.all else notify_route(decisions))
            return
    except smtplib.SMTPAuthenticationError as error:
        reply = error.smtp_error.decode(errors="replace") if isinstance(error.smtp_error, bytes) else error.smtp_error
        raise SystemExit(
            "Nothing was sent: the email service refused the login. Check SMTP_USER, and that SMTP_PASSWORD is "
            f"the SMTP key (not the API key or your normal password). It said: {error.smtp_code} {reply}"
        )
    except (ValueError, smtplib.SMTPException, OSError) as error:
        raise SystemExit(str(error) if args.preview else f"Nothing was sent: {error}")

    alerts = decisions[decisions["send"]]
    print(f"PREVIEW, nothing was sent. Round of {decisions['round_at'].iloc[0]:%b %d %H:%M} UTC\n")
    if alerts.empty:
        print("No alerts in this round, so there would be no email")
        return
    message = build_email(alerts, cities, len(decisions), asked=not args.all)
    print(f"Subject: {message['Subject']}\n\n{message.get_body(('plain',)).get_content()}")


if __name__ == "__main__":
    main()
