# How a notification is sent

| Command | What it does |
|---|---|
| `make notify` | Asks From and To, then emails that route. It always sends an answer. |
| `make preview` | The same, but only shows the email on the screen. |
| `make notify-all` | Emails the new alerts of every route. No alerts, no email. |

Run `make update` first: prices older than 24 hours are not sent.

## One route: `make notify`

```mermaid
flowchart TD
    A["make notify"] --> B["Asks From and To<br>(the routes in config/routes.json)"]
    B --> C["decision_engine.py runs the models<br>on the newest round"]
    C --> D["Answers for every flight of this route<br>with a price found in the last 3 days"]
    D --> E{"One way and round trip:<br>is there a Buy now?"}
    E -->|yes| F["Show the good prices"]
    E -->|no| G["Show the 3 cheapest flights,<br>and any price that just dropped"]
    F --> H{"Prices older<br>than 24 hours?"}
    G --> H
    H -->|yes| X["Stop: get<br>new prices first"]
    H -->|no| I["User's inbox"]

    classDef good fill:#2e7d32,color:#fff,stroke:#1b5e20
    classDef stop fill:#b71c1c,color:#fff,stroke:#7f0000
    class I good
    class X stop
```

- **Prices seen before count too.** `make notify-all` skips them because you were already told, but for someone who asks they are news.
- **Nothing is saved,** so asking never changes what `make notify-all` sends.

## Every route: `make notify-all`

```mermaid
flowchart TD
    A["GitHub Actions<br>collects new prices"] --> B[("data/<br>price history")]
    B -->|make update| C["make notify-all"]

    subgraph engine ["decision_engine.py"]
        D["Run the models on the newest round"] --> E{"Answer for<br>each flight"}
        E -->|Buy now| F{"User checks:<br>their route? within max price?<br>not sent in the last 3 days,<br>or cheaper now?"}
        E -->|Price drop| F
        E -->|"Wait / No alert"| G["Not sent"]
        F -->|no| G
        F -->|yes| H["Marked to send"]
    end

    C --> D
    S["config/alerts.json<br>settings"] --> E
    S --> F
    H --> I{"Round already<br>handled?"}
    G --> I
    I -->|yes| X["Stop: never<br>email twice"]
    I -->|no| J{"Prices older<br>than 24 hours?"}
    J -->|yes| Y["Stop: get<br>new prices first"]
    J -->|no| K{"Any flights<br>marked to send?"}
    K -->|yes| M["Write one email:<br>summary, Buy now,<br>Just got cheaper"]
    M --> N["Send through the email service<br>(SMTP, login from .env)"]
    N -->|sent| O["User's inbox"]
    N -->|failed| Z["Stop: not saved,<br>run it again to retry"]
    N -->|sent| P[("data/logs/<br>decisions.jsonl")]
    K -->|"no: no email"| P
    P -.->|"past alerts, for the 3-day check"| F

    classDef good fill:#2e7d32,color:#fff,stroke:#1b5e20
    classDef stop fill:#b71c1c,color:#fff,stroke:#7f0000
    classDef file fill:#1565c0,color:#fff,stroke:#0d47a1
    class H,O good
    class X,Y,Z stop
    class B,P,S file
```

- **`python -m src.notifications.notifier --all --preview`** only prints this email: nothing is sent or saved.
- **The log is written last,** so only alerts that were really emailed count for the 3-day check.
