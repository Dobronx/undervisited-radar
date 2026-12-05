# Undervisited Radar

Ranks the Roblox games in a snapshot that sit under 25,000 total visits by
how likely they are to pass 100,000 visits within the next 30 days, and
writes the top candidates (at most 10, possibly none) as a ranked shortlist.

Built for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout"
bounty ($500 in USDC):
https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4
Repository: https://github.com/Dobronx/undervisited-radar
Referral code: 0j1kzyhy

## How to run

Python 3.13, standard library only, no network. The program reads every
`<id>.in` snapshot in `/input` and writes `{"ranked": [...]}` to the matching
`/output/<id>.out`. The directories can be overridden with the `INPUT_DIR`
and `OUTPUT_DIR` environment variables. Runs are deterministic: two runs
over the same snapshot write the same bytes.

## How it works

1. **Trajectory features** per eligible game (visits < 25,000): recent daily
   level, log-scale growth slopes over 14 and 7 days, acceleration, momentum,
   a spike-guarded 30-day projection of the daily level (the growth slope is
   shrunk toward flat when few days carry visits, and a lone spike day may
   not set the level), favorites share, average session length, age, and how
   far the game sits from the 100,000 mark.
2. **Week-regime features** shared by the snapshot: the platform's drift,
   the median slope of established (>= 25,000 visits) games, the median
   slope of all games, and the share of eligible games running hot — plus
   interactions between a game's projection and the regime, because the
   same rocket fizzles in a dead week and flies in a viral one.
3. **Two fitted models** (weights are constants in `main.py`, fitted offline
   on the 12 public practice snapshots whose 30-day outcomes ship with the
   bounty kit): a ridge regression predicting log1p(next-30-day gain),
   whose margin over the gain a game still needs — in residual sigmas — is
   the game's z; and a logistic model over the features, z and Phi(z)
   giving a breakout probability for every eligible game.
4. **Pick-length policy**: a seeded Monte-Carlo samples breakout sets from
   those probabilities (with a Poisson background for the field beyond the
   top 40) and picks the list length 0–10 with the best expected contest
   pass profile. Quiet weeks therefore get short lists, viral weeks full
   ones, and a week where nothing is likely to break out gets an empty
   list — which is the only answer that scores on such a week.
5. **Tiny snapshots** (at most 5 eligible games, the shape of the brief's
   worked example) bypass the model: every game whose own projection
   clears 100,000 is named.

## Known limits

- Some games are flat at the snapshot and only start rising inside the 30
  days after it; nothing in the snapshot shows them, and no program can
  name them reliably.
- The fitted weights come from 12 simulated practice weeks, so they carry
  that sample's noise; the model is deliberately regularised and its
  list-length policy is conservative on borderline weeks.
