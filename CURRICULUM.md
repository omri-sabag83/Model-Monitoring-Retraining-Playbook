# Model Monitoring & Retraining Playbook — Learning Program

**Goal:** a hands-on command of what happens to a predictive model after it is
put to use: tracking its performance over time, telling the two kinds of drift
apart, deciding when the model needs retraining, and showing with real numbers
whether a retrained model is better. Every part is worked through on real data,
with the detection code written from scratch.

**Starting point:** a Data Analyst background, with the Scikit-Learn Playbook
done (train/test splits, random forests, honest evaluation) and the A/B Testing
Playbook done (confidence intervals, the bootstrap). New ground here: a model's
life *after* launch, where the data keeps arriving and the world it predicts
can change.

**Scope boundary:** this is the analyst's side of production models: analysing,
testing and explaining their performance, and generating leads for improving
them. Building deployment pipelines, schedulers or monitoring infrastructure is
production engineering and is out of scope. No dedicated monitoring tools are
used: every check is written with numpy, pandas, scipy and scikit-learn.

---

## Progress

`🟩🟩🟩🟩🟩🟩🟩🟩` **100% complete (8/8 modules)**

⬜ Not started · 🟨 In progress · 🟩 Completed

| # | Module | Data | Status | Completed On |
|---|--------|------|--------|---------------|
| 1 | Why Models Decay | Bike Sharing (shared) | 🟩 Completed | 2026-12-20 |
| 2 | Data Drift | Bike Sharing (shared) | 🟩 Completed | 2026-12-21 |
| 3 | Concept Drift | Bike Sharing (shared) | 🟩 Completed | 2026-12-23 |
| 4 | Monitoring Before the Outcomes Arrive | Bike Sharing (shared) | 🟩 Completed | 2026-12-23 |
| 5 | Thresholds and Alerts | Bike Sharing (shared) | 🟩 Completed | 2026-12-25 |
| 6 | Retraining Strategies | Bike Sharing (shared) | 🟩 Completed | 2026-12-26 |
| 7 | Champion vs. Challenger | Bike Sharing (shared) | 🟩 Completed | 2026-12-27 |
| 8 | Capstone: A Monitoring Report | Bike Sharing (shared) | 🟩 Completed | 2026-12-29 |

---

## How this program works

Each module has:
- **Concepts**: what you need to understand, not just recite
- **Why it matters**: the real-world consequence of not knowing it, in analyst terms
- **Worked example**: a concrete illustration on real data
- **Resources**: optional, time-boxed, verified links; the in-module content is
  designed to be enough on its own
- **Exercise type**: delivered fully worked and explained, for review (the same
  convention as the earlier playbooks)
- **Interview angle**: how it tends to come up in analyst interviews

**Standards applied in every notebook:** findings tagged **Observation** (what
the data shows), **Hypothesis** (a proposed explanation, not yet tested) or
**Conclusion** (what the evidence supports). A model is never graded on hours it
was trained on. Every printed statistic gets a plain-English sentence.

**One shared dataset:** UCI Bike Sharing (Fanaee-T, 2013, licensed CC BY 4.0,
which allows reuse with attribution). Every hour of Capital Bikeshare, the
bike-share system of Washington, DC, from 1 January 2011 to 31 December 2012:
the hour's weather, its time, and the number of bikes rented in it. Why this
dataset: its two years hold both kinds of drift for real, not planted. The
seasons move the weather the model sees, and from 2011 to 2012 the system got
busier at the same weather.

---

## The timeline every module replays

Each step is tagged:
- **[in real life]**: a step a real team takes with a model in use.
- **[only in this module]**: a step that is possible only because the whole of
  2011 and 2012 is already in the file.

1. **[in real life]** A team trains a model on the hours from 1 January to 31 May
   2011. The model predicts an hour's rentals from its weather and time.
2. **[in real life]** Before launch, the team grades the model on the hours of June
   2011, which it never trained on: the **launch check**. Its error is the
   reference that later months are compared with.
3. **[in real life]** The model goes live on 1 July 2011. Each day, the real
   rentals of the day before arrive, so each month the team can grade the month
   just ended.
4. **[only in this module]** The 18 live months, July 2011 to December 2012, are
   already in the file, so a module can grade them all in one go, as if each one
   had just ended.

The 3 time frames (the training hours, the launch check, the live months) and the model are fixed once in `common.py`, so every module uses
the same hours and the same starting model.

---

## <u>Module 1 — Why Models Decay</u>

**Concepts**
- A model **in production**: trained once on past data, then used on data that
  keeps arriving
- **Monitoring**: grading the model again each month, on that month's real
  outcomes, against a **reference**: its error at the **launch check** (June 2011), a grade
  taken before launch on hours the model never trained on
- Three grades per month: **MAE** (mean absolute error: how far off the
  predictions are), **bias** (the average error with its sign kept: which way
  the model leans) and **relative error** (MAE as a share of the month's average
  rentals)
- **Decay**: the error rising after launch. Two possible causes: **data drift**
  (the inputs move) and **concept drift** (the same inputs lead to a different
  outcome)
- Is a rise beyond chance? Resampling a month's days gives the range its MAE
  moves in by chance alone. A month is beyond chance when its whole range sits
  above the launch check's range

**Why it matters**
A model's launch grade describes the past. An analyst asked "is the model still
good?" needs a monthly grade set against that reference, and needs to tell a
model that got worse from a month that was simply busier.

**Worked example**
A random forest trained on January to May 2011 predicts rentals per hour. Its
MAE is 32.7 rentals per hour at the launch check (June 2011), and reaches 134.7
in October 2012. From October 2011 on, every month's rise is beyond chance. In
2012 the model predicts too few in 8 or 9 of every 10 hours. June 2011 and June
2012 had similar temperatures and got similar
predictions (182.0 and 180.8 rentals per hour on average), but real rentals rose
from 199.3 to 281.7.

**Resources**
- [Data Distribution Shifts and Monitoring](https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html)
  (Chip Huyen, 2022, lecture notes for Stanford's course CS 329S, verified).
  Read the sections *Causes of ML System Failures* and *Types of Data
  Distribution Shifts*, ~40 min.

**Exercise type:** read-the-monitoring-table cases: given the monthly grades,
find what a statement claims that the grades do not show.

**Interview angle:** "Your model's error went up after launch. How do you tell
whether the model got worse or the month was just different?" / "What would you
track for a model that's already in use?"

---

## <u>Module 2 — Data Drift</u>

**Concepts**
- **Data drift**: the inputs the model meets move away from its training inputs
- Comparing one month's inputs with a reference period, column by column: the
  **population stability index** (PSI) and the **Kolmogorov–Smirnov test** (KS),
  both written by hand
- Why a test that is "significant" at hundreds of hours a month can flag a shift
  too small to matter, and what to report instead
- A line for size that fits the reference: the **reference's own spread**, each
  of the reference's months against the whole reference

**Why it matters**
Inputs can be checked the day they arrive, long before the outcomes are known.
Knowing which columns moved, and by how much, is the first lead when a model's
error rises.

**Worked example**
Each graded month's inputs against the training hours (January to May 2011).
Temperature's PSI is above the usual 0.10 line in every graded month, but so are
the training hours' own months against the whole training period (0.55 to 3.56).
Above that spread, temperature drifted in 9 months: the summers of both years.
The time columns stay near 0. The drift does not follow the decay (the MAE rising
after launch): July 2011, with the largest temperature PSI, has an MAE of 36.0
rentals per hour, and the highest MAE, 134.7 (October 2012), is in a month within
the spread. In March 2012, humidity's cumulative
share of hours is never more than 0.065 from the training hours' (the KS gap, D):
smaller than any training month's own gap, yet it gets a p-value of 0.011 at the
month's 743 hours (0.81 at 100 hours).

**Resources**
- [Data Distribution Shifts and Monitoring](https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html)
  (Chip Huyen, 2022, verified). Read the section *Detecting Data Distribution
  Shifts* (its parts *Statistical methods* and *Time scale windows for detecting
  shifts*), ~10 min.
- [Kolmogorov-Smirnov Goodness-of-Fit Test](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35g.htm)
  (NIST/SEMATECH e-Handbook of Statistical Methods, section 1.3.5.16, verified).
  Read *Definition* and *Characteristics and Limitations of the K-S Test*,
  ~10 min. It describes the one-sample version; this module uses the two-sample
  version, which compares two sets of hours the same way.
- [Statistical Properties of Population Stability Index](https://scholarworks.wmich.edu/dissertations/3208)
  (Bilal Yurdakul, Western Michigan University, 2018, verified). Read the
  abstract only, ~3 min: the PSI rules of thumb, and why they are conventions,
  not tests.

**Exercise type:** drift-or-noise statements: given a claim about a column's PSI
or test result, find what it claims that the output does not show.

**Interview angle:** "How would you check whether the data coming into a model
has changed?"

---

## <u>Module 3 — Concept Drift</u>

**Concepts**
- **Concept drift**: hours with the same inputs get a different outcome than
  before
- Splitting a month's change in error into the part due to its mix of inputs
  and the part due to a changed relationship (the rate vs. mix split)
- Mechanism vs. real-world cause: the data can show *that* rentals rose for the
  same kind of hour, not *why*

**Why it matters**
Data drift and concept drift call for different responses. Under concept drift
the relationship the model learned is out of date, so it must be trained again
on newer data, even for inputs it saw often. Under data drift alone the
relationship still holds: the model needs examples only of the inputs it rarely
saw.

**Worked example**
Each month of June to December 2011 against the same month of 2012, the hours
split into 48 groups (hour of the day × working day or not). In September the
MAE rose from 37.6 to 127.5 rentals per hour: the change in the groups' shares
of hours (the mix) moved it by −1.0, the change inside the groups (the rate) by
+90.9. In all 7 pairs the mix moves the MAE by at most 1.0 either way. In
September 2012 every one of the 48 groups had more rentals than a year earlier,
while the model's predictions for them barely moved: far more rentals than the
learned relationship gives for those hours.

**Resources**
- [Data Distribution Shifts and Monitoring](https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html)
  (Chip Huyen, 2022, verified). Read the section *Types of Data Distribution
  Shifts*, ~7 min: covariate shift (her name for data drift), label shift, and
  concept drift, "same input, different output".

**Exercise type:** which-drift-is-it cases: given a claim about why the error
rose, find what it claims that the output does not show.

**Interview angle:** "What's the difference between data drift and concept
drift, and why does it matter which one you have?"

---

## <u>Module 4 — Monitoring Before the Outcomes Arrive</u>

**Concepts**
- Outcomes often arrive late (a loan defaults months after it is granted)
- What can be watched in the meantime: the inputs, and the distribution of the
  model's own predictions
- What those early signals can and cannot warn about

**Why it matters**
In many real uses, waiting for the outcomes means finding a broken model months
too late. An analyst needs to know which early signals to trust.

**Worked example**
**[only in this module]** The rentals of the 18 live months are held back, as if
they arrived months late. Before they arrive, the inputs raise an alarm in 14
months and the mix of the model's predictions in 2, the two Julys; the average
prediction of each month from June to December 2012 is within 13.5 rentals per
hour of the same month of 2011. Once the rentals arrive, 15 months turn out to have decayed: a
month with an alarm from the inputs decayed no more often than a month without
one, and the predictions' mix caught 1 of the 15.

**Resources**
- [Data Distribution Shifts and Monitoring](https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html)
  (Chip Huyen, 2022, verified). Read the section *Natural Labels and Feedback
  Loop*, ~4 min: how long the outcomes take to arrive (the feedback loop length),
  and why outcomes that take weeks or months do not help to find a problem early.

**Exercise type:** early-warning cases: given a claim about what an early signal
showed, find what it claims that the output does not show.

**Interview angle:** "The outcomes take six months to arrive. How do you monitor
the model until then?"

---

## <u>Module 5 — Thresholds and Alerts</u>

**Concepts**
- Setting a threshold for "the model has decayed" from the launch period's own
  ups and downs
- False alarms vs. late alarms: the trade-off every threshold makes
- Choosing a threshold by the cost of each mistake: only the ratio of the 2
  costs decides
- Season: a month can look worse only because it is a different time of year

**Why it matters**
An alert that fires every month gets ignored; one that never fires misses the
decay. The threshold is a choice that must be justified with numbers.

**Worked example**
2,000 months built from June 2011's days, none of them decayed, give 4
thresholds on a month's MAE, from the 90th percentile (35.34 rentals per hour) to the 100th percentile (39.87). In the 18 live months every threshold fires from
October 2011 on; they differ only in July to September 2011. On built years, 12
months with no decay and then 12 with a decay that starts small, the 95th
percentile fires falsely in 0.47 of the no-decay years and catches the decay after
2.00 months on average; the 100th percentile fires falsely in 0.01 of them and
waits 3.30 months. Priced, the 2 mistakes pick the rule by the ratio of their
costs alone: the 100th percentile is cheapest while 1 month of decay costs less
than 0.18 false alarms, the 90th percentile once it costs more than 2.55. A month only 1.3 times busier than June,
with no decay, crosses every MAE line.

**Resources**
- [Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/)
  (Google's Site Reliability Workbook, chapter 5, 2018, verified; an SLO, service
  level objective, is a target for how reliable a service must be). Read the
  section *Alerting Considerations*, ~2 min: the 4 things to weigh in any alert,
  precision (the share of alerts that were real), recall (the share of real
  problems alerted), detection time (how soon the alert fires) and reset time (how
  long it keeps firing after the problem is fixed).

**Exercise type:** set-the-threshold cases.

**Interview angle:** "How would you decide when a model's performance drop is
big enough to act on?"

---

## <u>Module 6 — Retraining Strategies</u>

**Concepts**
- Retraining = fitting the same kind of model again on newer data
- Never vs. on a schedule (every month, every quarter) vs. when an alert fires
- Which hours to train on: all history, or a recent window only
- The trade-offs: error, number of retrainings, and stability of the predictions

**Why it matters**
"Just retrain it" is not a plan. How often, on which data and on what signal
are decisions with costs, and they can be compared on past data before any is
chosen.

**Worked example**
Real re-fits on the bike data, each strategy replayed over the 18 live months.
Retraining every month on all the hours so far lowers the average MAE from 81.7
(never retrained) to 59.4; training on the last 3 months only lowers it to 43.3,
but has the highest MAE of the 4 choices in November 2012.
On the last 3 months, retraining only when Module 5's threshold fires reaches
45.5 with 11 retrainings, vs. 43.3 with 18 every month; every quarter reaches
54.6 with 6 retrainings.

**Resources**
- [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
  (Martin Zinkevich, Google, verified). Read Rule #8, *Know the freshness
  requirements of your system*, in the section *Monitoring*, ~2 min: how much
  performance drops when a model is a day, a week or a quarter old decides how
  often it must be updated.

**Exercise type:** pick-the-strategy cases.

**Interview angle:** "How often should this model be retrained, and how would
you decide?"

---

## <u>Module 7 — Champion vs. Challenger</u>

**Concepts**
- The **champion** (the model in use) and a **challenger** (a retrained or new
  model), graded on the same hours neither trained on
- Whether the challenger's lead is beyond chance: the bootstrap
- A swap rule written before the comparison is run

**Why it matters**
A retrained model is not better by default. Swapping models on a lead that luck
alone can produce adds risk without adding value.

**Worked example**
Before October 2011, a challenger trained on June to August 2011 missed September
2011 by 2.9 fewer rentals per hour than the model in use, but the gap's range from
the bootstrap of September's days ran from −2.4 to +7.9: its lowest value is below
the swap rule's minimum gain of 1 rental per hour, so the rule kept the champion.
Replayed at 5 decision points, the version the rule chose had the lower average
MAE over the next 3 months at 2 of the 5 decision points.

**Resources**
- [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
  (Martin Zinkevich, Google, verified). Read Rule #24, *Measure the delta between
  models*, in the section *Human Analysis of the System*, ~2 min: before users see
  a new model, run it and the model in use on the same inputs and measure how
  different the results are; a model compared with itself should show a
  difference close to 0.

**Exercise type:** swap-or-keep cases.

**Interview angle:** "A data scientist says the new model is better. What do you
check before it replaces the old one?"

---

## <u>Module 8 — Capstone: A Monitoring Report</u>

**Concepts**
- One month's monitoring report, built from Modules 1 to 7: what changed, why,
  how sure we are, and what to do
- Research leads: what the report suggests trying next to improve the model

**Why it matters**
The analyst's output is not a chart but a decision and the evidence for it,
written for the team that owns the model.

**Worked example**
A monitoring report on October 2012 for version 1, the model trained on January
to May 2011 and never retrained. Its MAE (mean absolute error, its average miss
in rentals per hour) was 134.7, 4.1 times its MAE at the launch check (June 2011,
graded before it went live), and every month since October 2011 is worse beyond
chance. Two inputs drifted a little (humidity and wind speed). Against October
2011, almost the whole rise in MAE is a change inside the same kind of hour
(+87.7 of +88.4), not a change in the mix of hours: concept drift, the same
inputs now bringing more rentals. A version retrained on July to September 2012
missed October by 45.5, beyond chance better, so the report says replace version
1, then retrain on the last 3 months every month.

**Resources**
- [Revised Guidance on Model Risk Management](https://www.federalreserve.gov/supervisionreg/srletters/SR2602a1.pdf)
  (Federal Reserve, FDIC and OCC, the US bank regulators, SR letter 26-2, April
  2026, verified). Read *Outcomes Analysis* and *Ongoing Model Monitoring* in
  section V, pages 9 to 10, ~3 min: what a bank is expected to check on a model
  in use, and that a model that no longer performs as expected may need
  adjustment or redevelopment.

**Exercise type:** the report itself, delivered fully worked.

**Interview angle:** "Walk me through how you'd report on a model's performance
to the team that owns it."
