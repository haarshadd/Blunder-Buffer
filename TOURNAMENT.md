# Blunder Buffer tournament guide

## Public dashboard

[GitHub Pages](https://haarshadd.github.io/Blunder-Buffer/) serves the last successful
build independently of the local server. The Actions workflow checks public Lichess and
ChessManager results at 07, 22, 37 and 52 minutes past each hour, UTC. Jobs can be delayed
or skipped and scheduled jobs can be disabled after 60 days of repository inactivity.
The Actions tab also supports a manual run. A provider outage leaves cached data marked
with its observation time. The calendar distinguishes future tournament starts from
later rounds of events already underway.

The tournament menu and Upcoming calendar follow the current or next round
advertised by the Lichess top broadcast index. The worker checks published
pairings before the start time. This index covers a selection of broadcasts.
The hosted worker checks up to ten additional rounds per build. It prioritizes
published boards and imminent rounds while reserving a third of checks for
the oldest attempts. Rate limits can reduce the batch. Deferred rounds show a
queued status or the last check time. New forecasts appear
on the first successful scheduled check after the pairing is visible there.

Cracovia Group A uses its original exported T0 forecast pack. New local
broadcasts use the active pregame champion and match FIDE IDs to WhiteFideId
and BlackFideId tags in historical PGNs. Only completed games from earlier
days count. A missing ID never borrows a similar name. Resolved local T0
snapshots with IDs also count, once per game. The opening expert uses
matching ECO history for T1. Restart the worker after in-place PGN corrections.

The pregame policy is provisional and has not been calibrated on holdout games.

| History on the board | T0 weight | Elo weight |
| --- | ---: | ---: |
| Both players have at least 20 games | 100% | 0% |
| Both have at least 5, with at least one under 20 | 50% | 50% |
| One has at least 20 and the other fewer than 5 | 25% | 75% |
| Other rated pairings | 0% | 100% |

The public worker uses these estimates for published and hypothetical pairings
when a matching local export exists. Generate it before the round starts with
`python -m cloud.export --round-id gLCdCr71` (Gambit example). The local audit
prints counts and dates. Only the file in `cloud/forecasts/` is for publication.
It contains a tournament ID, timestamp, public player/rating keys, methods and
rounded probabilities. The hosted job cannot run private models or discover
new local histories. It defaults to Elo until an export is published for
that roster. A changed rating or identity invalidates the corresponding forecast.
Coverage counts both color assignments for each possible matchup. The open board
counts describe the posted draw only. No hypothetical games enter the ledger.

For Elo, given the expected score S for White with
a 25-point color bonus, draw probability is 1.2 S (1-S). Subtract half the
draw probability from S and 1-S for the White and Black win probabilities.
These are heuristic assumptions, independent of titles, local history, time
controls and positions. Missing ratings leave a board unscored. The worker
never creates a forecast for a game first seen with a result.

Automatic projections use 2,000 trials for supported individual Swiss events
(up to 140 players and 12 rounds) and single round-robins (up to 40 players).
They require consecutive numbered rounds from round one with the same fully
rated field. Swiss draws and tie-breaks are estimates for the broadcast field.
Round-robins average unpublished colors and share tied firsts equally. A partial
broadcast, format change or missed earlier draw can leave only board forecasts.
The hosted schedule cache keeps previous rounds while the event remains listed.

Run `python -m cloud.export` **locally** with the trained models and project database
to refresh the original Cracovia matchup probabilities. Review the resulting forecast JSON before committing. The build reads public
inputs only and uses a temporary public standings cache. No model weights, historical
feature tables, prediction ledger or credentials are required by the hosted worker.
It recomputes projections with fixed matchup forecasts and new results. Run the
local worker for opening updates, ledger resolution and learning. Hosted what-if
picks filter the published trial sample, so rare combinations may have few matches.

## Start the local dashboard

The dashboard starts its own monitor. With the local database and saved model
artifacts in place, run this from the project root in the project environment.

```powershell
python -m dashboard --port 8766 --watch Jl3qfdOm
```

Open [the local dashboard](http://127.0.0.1:8766/). Replace the example Lichess
broadcast tournament ID to follow another event. Omit `--watch` to follow events
already in the database. Use `--offline` to disable upstream polling.

The dashboard process owns the monitor, so closing the browser tab leaves it running.
Stopping the server or suspending the machine pauses updates. Restarting the server
checks earlier rounds and resumes new ones. It checks Lichess every 60 seconds by
default, then refreshes linked ChessManager results and round sheets every five
minutes. The dashboard checks monitor status every 15 seconds and reprojects after
each successful poll. Retries back off on Lichess rate limits. Use `--interval 120`
to slow polling. The monitor only reads public pages and writes to the local database.

## Projections and data quality

Pick a board outcome under **What if?** to change the forecast. The table shows
changes in first-place probability in percentage points. Reset restores the model.
The simulation keeps confirmed results fixed and samples recorded opening
probabilities (T1), falling back to T0. Future boards use batched baseline and
momentum predictions with the active pregame network. Form is frozen at the
snapshot date. Hypothetical results never enter the prediction ledger.

When Lichess links ChessManager, the monitor caches round sheets and published
standings. The dashboard cross-checks points through the last scored round,
shows awarded byes and adds missing published boards. Players are matched by
normalized name, round and color. Check any disagreement warnings before using
a forecast. A published result can settle an open prediction. Existing resolved
forecasts remain immutable. When neither feed provides a result, a known
pairing remains open. Unlisted games and penalties cannot be reconstructed.

Swiss projections seed by rating, split score brackets, float players, repair
rematches, and use color history. The latest published field includes players
with recorded byes. An odd simulated field awards one point to the lowest
eligible player. A tournament director may use different seeding, acceleration,
withdrawal, float and color rules. This is a forecasting algorithm, not a
certified pairing engine. Other formats project published boards only.

Supported tie-breaks in organizer order are Buchholz Cut 1, Buchholz,
Sonneborn–Berger, progressive scores, direct encounter for complete tied
groups, wins and Black wins. Ties remaining after these criteria use a seeded
draw. The default is the first three criteria. Unplayed games use the player's
own score as a proxy. Bye categories, forfeits and recursive direct encounter
may differ from the arbiter's calculations. Projections are estimates, not
official standings. Limits are 250 players, 30 rounds, and 10,000 runs with
additional memory limits for large fields.

## Historical repair and promotion safeguards

`python -m core.repair_ledger` fixes mismatched resolution timestamps for the three
historical expert backfills whose original prediction dates agree with the game table.
It also restores missing labels and scores and demotes the legacy test champion.
It preserves the audit rows, checks a database backup alongside the original before
writing, and skips already repaired databases. Stop other writers before restoring
a backup, as it predates any newer live results.

## Lichess broadcasts and live replay

Run from the repository root with the saved expert and meta artifacts installed.
Use the broadcast **tournament** ID and the one-based position of the round in
the tournament's round list. Repeat `--round` to follow multiple rounds.

```powershell
python -m workers.realtime_chess --source lichess_broadcast --tournament-id YOUR_TOUR_ID --round 1 --poll 60
```

The worker polls public PGN exports. It records T0 on first observation of an
unfinished game, even when moves have already been played. T0 ignores moves
and ECO. T1 uses the first available ECO header or a recognized local prefix
of at least four plies. Later opening revisions leave T1 unchanged. A game
first seen after completion only resolves existing forecasts.

Each forecast and its feature snapshot are committed together. Resolution
makes the snapshot eligible for replay through a join on event and model ID.
Earlier forecasts without snapshots remain auditable but cannot be replayed
as live features. Historical context excludes the game date because the
historical dataset lacks reliable within-day ordering.

Retraining is manual. Choose a holdout boundary with enough completed games
for the current model on each side. The date below is illustrative.

```powershell
python train_meta.py --layer pregame --holdout-start 2026-12-01
python train_meta.py --layer opening --holdout-start 2026-12-01
```

Use the same `--db-path` for polling and training if overriding the default.
Training requires historical features and out-of-fold expert predictions.
It takes up to 6,000 high-surprise and 6,000 other resolved live samples
before the cutoff, plus up to 3,000 historical games. A disjoint historical
slice checks regression. The current and candidate artifacts are scored on
the same live holdout. The default gate requires 100 resolved holdout games per stage. This is a
minimum sample guard, not a statistical significance test. The trainer reloads each
saved challenger before promotion. The registry blocks missing or invalid regression
metrics, duplicate IDs, and promotion against a superseded incumbent.

The `pregame` and `opening` registry layers fall back to the original model
files until the first promotion. Subsequent forecasts load the promoted
artifact from `saved_models/<model_version_id>.pkl`. Keep that directory and
the database together. The old experimental `meta` layer is independent.
