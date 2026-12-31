# Short names for the commands of this project. Type `make` to see them.

PYTHON := .flight_notifier/bin/python
NOTIFIER := $(PYTHON) -m src.notifications.notifier

.DEFAULT_GOAL := help
.PHONY: help install update notify preview notify-all test-email report test

help:  ## Show this list
	@grep -E '^[a-z-]+:.*## ' $(firstword $(MAKEFILE_LIST)) | awk -F ':.*## ' '{printf "  make %-11s %s\n", $$1, $$2}'

install:  ## Create the Python environment and install the packages (once)
	test -x $(PYTHON) || python3.11 -m venv .flight_notifier
	$(PYTHON) -m pip install -r requirements.txt

update:  ## Get the newest prices
	git pull

notify:  ## Ask From and To, then email that route
	@$(NOTIFIER)

preview:  ## Ask From and To, but only show the email here
	@$(NOTIFIER) --preview

notify-all:  ## Email the new alerts of every route
	@$(NOTIFIER) --all

test-email:  ## Send a short test email, to check the mail settings
	@$(NOTIFIER) --test

report:  ## Were the predictions of the last weeks right?
	@$(PYTHON) -m src.monitoring.predictions

test:  ## Run the tests
	$(PYTHON) -m unittest discover tests
