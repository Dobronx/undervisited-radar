# Undervisited Radar

An offline forecaster for the make.fun bounty "Undervisited Radar: Rank
the Next Roblox Breakout". It reads one snapshot of game records and
names the games under 25,000 total visits most likely to reach 100,000
total visits within the 30 days after the snapshot.

## How it runs

The grader runs `main.py` (Python 3.13, standard library only) once per
test case with the case mounted at `/input/<id>.in`; the program writes
`{"ranked": [...]}` to `/output/<id>.out` — at most 10 eligible game
ids, surest first, possibly an empty list. `INPUT_DIR` / `OUTPUT_DIR`
environment variables override the two folders for local runs. A run
takes well under a second and is byte-for-byte deterministic.

## How it decides

Fitted offline on the 12 public practice snapshots shipped in the
bounty kit (weights are constants in `main.py`):

1. **Features** per eligible game: recent daily level (mean of the last
   3 days), last day, a log-linear growth slope over the days with
   visits, a 30-day growth projection, a one-day-spike measure (a lone
   spike day is not allowed to set the level, because spikes fade),
   favorites share, average session length, age, plus two whole-week
   regime features — platform-wide drift and the median slope of
   established games — because quiet, normal and viral weeks behave
   differently.
2. **Margin**: a ridge regression on `log1p(visits gained over the next
   30 days)` yields z, how many residual standard deviations the game's
   projected gain sits above the gain it still needs.
3. **Probability**: a logistic model over the features plus z estimates
   each game's breakout probability.
4. **List length**: a seeded Monte-Carlo over the top 40 candidates'
   probabilities (plus a Poisson background for the rest) picks the
   list length 0–10 with the highest expected contest score. A longer
   list dilutes the score when few games break out, and any pick scores
   zero on a week where nothing breaks out, so the answer can be the
   empty list.

On the 12 practice snapshots this scores 1.00, 1.00, 1.00 on the three
no-breakout weeks and passes the 0.4 bar on 5 of the 9 breakout weeks
(the other four score 0.21–0.27); the brief's worked example is answered
exactly. Known limits: games that are flat at the snapshot and only
start rising inside the following 30 days leave no signal to find, and
very young launches are intrinsically hard to call — the model misses
some of both, as the practice results show.
