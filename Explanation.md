# Feature Engineering — Analysis & Justification

**Dataset:** `claim_use_case_dataset.xlsx` — 2,880 insurance claims × 35 columns
**Task:** predict claim approval (`status`: Completed vs Declined)
**Final feature set:** 8 tabular + 128 text = **136 features**
**Performance:** ROC-AUC **0.726** · PR-AUC **0.420** (base rate 0.157)

Every decision in this document is backed by a measurement. Nothing is kept on intuition alone.

---

## Table of contents

1. [Dataset overview](#1-dataset-overview)
2. [Data quality findings](#2-data-quality-findings)
3. [The two running examples](#3-the-two-running-examples)
4. [Columns we DROP and why](#4-columns-we-drop-and-why)
5. [Columns we KEEP and why](#5-columns-we-keep-and-why)
6. [New features we CREATE and why](#6-new-features-we-create-and-why)
7. [The text pipeline explained](#7-the-text-pipeline-explained)
8. [Validation methodology](#8-validation-methodology)
9. [Results](#9-results)
10. [Known limitations](#10-known-limitations)

---

## 1. Dataset overview

Device-protection (ADLD) claims for an anonymised OEM ("WUAWEI") across three European markets.

| property | value |
|---|---|
| rows | 2,880 |
| columns | 35 |
| target | `status` — Completed / Declined |
| class balance | 2,427 Completed / **453 Declined** = **15.73% decline rate** |
| countries | NL 1,533 · SE 1,211 · FI 136 |
| languages | Dutch, Swedish, Finnish (narratives are **not** in English) |
| date range | policies starting 2021-12-15 → 2024-12-07 |

### Decline rate by category

| feature | value | n | decline rate |
|---|---|---|---|
| **claimType** | Accidental Damage | 2,715 | 15.5% |
| | Liquid Damage | 67 | 19.4% |
| | Theft | 98 | 20.4% |
| **country** | NL | 1,533 | 17.4% |
| | FI | 136 | 16.2% |
| | SE | 1,211 | 13.5% |
| **policyStatus** | Active | 2,849 | 15.6% |
| | **Grace Period** | 28 | **28.6%** |
| | InActive | 3 | 0.0% |
| **coverage** | ADLD | 2,211 | 15.9% |
| | ADLD/THEFT | 669 | 15.1% |

### Temporal drift

Decline rate is stable through 2023, then climbs sharply:

| quarter | n | decline rate |
|---|---|---|
| 2022Q1 – 2023Q4 | ~2,700 | 12–18% |
| 2024Q1 | 100 | 15.0% |
| 2024Q2 | 37 | **24.3%** |
| 2024Q3 | 31 | **35.5%** |
| 2024Q4 | 21 | **42.9%** |

Sample sizes are small (n=21–37), so this shouldn't be over-read — but it justifies a temporal holdout and makes drift monitoring a genuine production requirement rather than boilerplate.

---

## 2. Data quality findings

Five problems that would silently corrupt a naive pipeline.

### 2.1 Mixed date types in a single column

| column | datetime objects | `dd/mm/yyyy` strings |
|---|---|---|
| `policyStartDate` | 1,216 | 1,664 |
| `policyEndDate` | 1,216 | 1,664 |
| `purchaseDate` | 1,262 | 1,618 |

A default `pd.to_datetime()` misreads day/month on the string half — `03/04/2023` becomes March 4th instead of April 3rd. **Fix:** explicit `dayfirst` format list, then assert zero nulls after parsing.

### 2.2 Mixed currency with no currency column ⚠️

| country | median `rrp` | max `rrp` | median `excessFee` |
|---|---|---|---|
| FI | 1,449 | 3,099 | 59 |
| NL | 1,449 | 3,199 | 59 |
| **SE** | **14,990** | **43,888** | **619** |

**SE/NL median ratio = 10.35 ≈ the SEK/EUR exchange rate.** Sweden is priced in **SEK**, NL and FI in **EUR**. Nothing in the schema declares this.

Fed raw, a tree learns the split `rrp > 5000` and appears to discover *"expensive devices get declined more."* It has actually discovered **"is this claim Swedish."** That is a spurious feature that breaks the moment the country mix shifts.

### 2.3 Duplicate claims with contradictory labels ⚠️

| metric | value |
|---|---|
| rows sharing an `issueDesc` with another row | 157 |
| distinct duplicate groups | 75 |
| **groups containing BOTH a Completed and a Declined row** | **64** |

Inspecting one: identical policy, device, narrative, dates and fee — differing only in `channel` and `status`.

```
status      excessFee   rrp    policyStart  claimType           channel        model
Completed     369.0    2790.0  2022-10-20   Accidental Damage   Email          WUAWEI-AAA71
Declined      369.0    2790.0  2022-10-20   Accidental Damage   Online Portal  WUAWEI-AAA71
```

These are the **same claim re-submitted through a second channel** after being declined.

**Two consequences:**
1. A random train/test split **leaks** — validation must be group-aware on (narrative + policy).
2. It is **irreducible label noise** that caps achievable accuracy. No model can separate those two rows. This is why every model family plateaus around 0.72 AUC.

### 2.4 Mojibake in text columns

`productDesc` is double-encoded UTF-8: `WUAWEI Care+ Vahinkovauriot, Nestevauriot sekÃƒÂ¤ Varkaus`. Must be repaired before any text reaches an LLM or an embedding model.

### 2.5 PII pre-masked

Names and pronouns are scrubbed and replaced with `***`. Sanity-checked: masking density does **not** leak the target (correlation with `y` = 0.043). Worth citing as an existing privacy control in the design document.

### 2.6 No claim/incident date

We have policy start, policy end, and purchase date — but **not when the claim was filed**. So "days into the policy at time of claim" — normally one of the strongest features in claims modelling — is not computable. `policyStatus` is a weak proxy.

> **This is the #1 data request to make of the upstream team.**

---

## 3. The two running examples

Used throughout this document to make every feature concrete.

### Claim A — DECLINED (Netherlands)

> *"I was using the phone normally and I also have the official WUAWEI cover which was attached to it at the moment. I was switching from the small screen to the bigger screen when watching Brazil vs South *** at World Cup. Eventually when I opened it I saw the…"*

```
productName    : NL_ADLD_1Y_UPFRONT_SMARTPHONE_Q4B4
country/coverage: NL / ADLD          claimType: Accidental Damage
deviceType     : NaN  ← missing!     policyStatus: Active
rrp            : 1799.0  (EUR)       excessFee: NaN
policyStart    : 2022-08-23          purchaseDate: 2022-08-23
```

### Claim B — APPROVED (Sweden)

> *"[I] took the phone from [pocket] when [I] was getting out and [I] slipped when [I] was going to put [it] in my pocket and it fell down with the screen onto the concrete floor so the glass got a couple of impact cracks in the upper right corner"*

```
productName    : SE_MANDATORY_ADLD_12M_UPFRONT_SMARTPHONE
country/coverage: SE / ADLD          claimType: Accidental Damage
deviceType     : NaN  ← missing!     policyStatus: Active
rrp            : 15490.0 (SEK)       excessFee: 619.0 (SEK)
policyStart    : 2022-02-28          purchaseDate: 2022-03-03
```

**Read them as a human and you already know the answer.** Claim B names a **discrete event with a cause** — slipped, fell, concrete, cracks. Claim A describes a phone used **normally** with damage **noticed** — no event, no cause. That is the entire decision boundary.

---

## 4. Columns we DROP and why

**21 of 35 columns dropped.** Grouped by reason.

### Tier 1 — Zero information (6 columns)

| column | evidence |
|---|---|
| `deviceCost` | `0` in all 2,880 rows |
| `make` | `WUAWEI` in all rows |
| `relationship` | `self` in all rows |
| `smashed` | only `False` or null — never once `True` |
| `frontOrBackCamera` | only `False` or null — never once `True` |
| `oldBalanceRRP` | **byte-identical to `balanceRRP` in all 2,880 rows** |

A constant column has zero variance and cannot correlate with anything.

> **Note for the data owner:** `oldBalanceRRP` *should* encode "balance before this claim" — a genuinely useful feature. The export duplicated the column instead. If the real pre-claim balance exists upstream, it is worth requesting.

**Measured cost of keeping them:** PR-AUC 0.360 → 0.357. Harmless but useless.

### Tier 2 — Redundant (4 columns)

Functional dependency test — does column A determine column B?

| dependency | strength | meaning |
|---|---|---|
| `productDesc` → `coverage` | **1.000** | perfectly determines |
| `productDesc` → `country` | **1.000** | perfectly determines |
| `productName` → `country` | **1.000** | perfectly determines |
| `productName` → `pn_device` | **1.000** | perfectly determines |
| `productName` ↔ `productCode` | 0.97 / 0.98 | near-bijective |
| `model` → `pn_device` | 0.983 | almost determines |

| column | why dropped |
|---|---|
| `productDesc` | exactly `country` × `coverage` written in the local language — 12 values for 3 countries × 2 coverages. Also carries the mojibake. |
| `productCode` | 97% bijective with `productName`. Two IDs for one thing. |
| `model` | 363 categories, **116 appearing exactly once**. Highest Cramér's V (0.43) in the dataset — which is precisely the tell for memorisation, not signal. 98.3% determined by device class. |
| `balanceRRP` | only fed `balance_ratio` and `prior_claim`, both of which we cut (see §6.3). |

**Measured cost of keeping them:** PR-AUC 0.360 → **0.332**. This is the one group that actively *hurts* — high-cardinality IDs invite overfitting on 453 positives.

### Tier 3 — No significant signal (11 columns)

| column | Cramér's V | χ² p-value | verdict |
|---|---|---|---|
| `channel` | 0.026 | **0.73** | noise |
| `retailerName` | 0.068 | **0.15** | not significant |

`channel` carries an additional hazard: it is the column that *differs* between duplicate re-submitted claims, so it is entangled with the label-noise artifact rather than with genuine risk.

`retailerName`'s apparent spread is small-sample illusion — `EVOLLIS` shows 33% decline on n=21, `BREDA SES` 0% on n=4.

**The 9 device-diagnostic booleans** — `turnOnOff`, `touchScreen`, `smashed`, `frontCamera`, `backCamera`, `frontOrBackCamera`, `audio`, `mic`, `buttons`, `connection`, `charging`:

| column | single-feature AUC |
|---|---|
| `touchScreen` | 0.566 |
| `audio` | 0.526 |
| `mic` | 0.518 |
| `frontCamera` | 0.516 |
| `turnOnOff` | 0.511 |
| `backCamera` | 0.509 |

All barely above chance (0.500). Three are effectively constant: `buttons` is `True` 7 times, `connection` and `charging` once each.

**Worse — they contradict themselves.** Among duplicate rows representing *the same physical claim*, these flags disagree in 43–55 of the 75 groups. The same broken phone gets different answers depending on who filled the form. That is measurement noise, not signal.

**Measured effect of dropping them:** PR-AUC 0.360 → **0.370**.

> *Honesty note: that gain sits within the fold-to-fold noise band (±0.028), so this is not a claim that dropping them improves the model. It is a claim that they demonstrably do not help, plus principled reasons (non-significance, internal inconsistency) to remove them.*

### The headline justification for dropping

Same model, same folds, different feature sets:

| feature set | ROC-AUC | PR-AUC |
|---|---|---|
| **all 35 raw columns**, no engineering | 0.682 | 0.321 |
| lean engineered set (36 features) | 0.709 | 0.360 |
| minimal engineered set (26 features) | **0.710** | **0.362** |

**Dropping two-thirds of the columns makes the model better**, +0.04 PR-AUC (13% relative). With only ~453 minority examples, every junk column is another opportunity to fit noise.

---

## 5. Columns we KEEP and why

**14 of 35 columns touched**, in three roles.

### 5.1 Used directly as features (6)

| column | what it is | why keep it |
|---|---|---|
| `country` | NL / SE / FI | the market — and the **currency key** that makes money features interpretable |
| `coverage` | ADLD or ADLD/THEFT | **the boundary of what can legitimately be claimed.** A theft claim on an ADLD-only policy is an automatic decline |
| `claimType` | Accidental / Liquid / Theft | the customer's own framing of the event |
| `policyStatus` | Active / Grace Period / InActive | closest available proxy for *"was the policy in force?"* |
| `issueDesc` | free-text narrative | **the most predictive column in the dataset**, 100% populated |
| `other` | supplementary note | 22% populated, concatenated onto `issueDesc` |

**On `coverage` and `claimType` despite weak marginal signal** (V=0.008 p=0.65, and V=0.029 p=0.30):

They matter only in **interaction**. Alone they are flat; combined they encode hard rules:

| combination | n | decline rate |
|---|---|---|
| WEARABLE + Accidental Damage | 47 | **44.7%** |
| LAPTOP + Accidental Damage | 42 | **28.6%** |
| SMARTPHONE + Theft | 90 | 20.0% |
| SMARTPHONE + Accidental Damage | 2,540 | 14.7% |
| Theft + SE | 43 | **34.9%** |
| Liquid Damage + NL | 42 | **23.8%** |

Trees find interactions — that is precisely what they are for.

### 5.2 Used as ingredients only (4)

These never reach the model themselves. They build something else, then are discarded.

| column | feeds | why it can't be used raw |
|---|---|---|
| `deviceType` | → `device_class` | **48.4% null** (1,394 rows) |
| `productName` | → `device_class` | 134 unique strings — as a raw category it invites overfitting |
| `excessFee` | → `excessFee_eur`, `excess_ratio` | **mixed currency** |
| `rrp` | → `rrp_eur`, `excess_ratio` | **mixed currency** |

### 5.3 Used for the pipeline, not as features (4)

| column | used for |
|---|---|
| `policyStartDate` | temporal train/test split · drift monitoring |
| `policyEndDate` | same |
| `purchaseDate` | same |
| `status` | **the target** → `y = (status == "Declined")` |

Date-derived features were tested and did not earn a place (§6.4) — but the dates themselves remain operationally essential, and still require correct parsing as a **data-correctness** fix.

---

## 6. New features we CREATE and why

**Only three things are genuinely engineered.** Two exist because the raw data is broken; one is the single derived feature that measurably earns its keep.

### 6.1 `device_class` — rescuing a 48%-missing column

**The problem:** `deviceType` is null in **1,394 of 2,880 rows (48.4%)**. Both running examples have `deviceType = NaN`.

**The observation:** `productName` is not a name — it is a **structured code**:

```
SE _ MANDATORY _ ADLD _ 12M _ UPFRONT _ SMARTPHONE
│    │            │      │     │         └─ device class  ← it's right there
│    │            │      │     └─ payment mode
│    │            │      └─ term length
│    │            └─ coverage
│    └─ sale type
└─ country
```

**The fix:**
```python
device_class = deviceType.fillna(parsed_from_productName) \
                         .replace({"WEARABLES": "WEARABLE", "SMARTPHONES": "SMARTPHONE"})
```

**The result:**

| metric | value |
|---|---|
| rows where `deviceType` was null | 1,394 |
| **recovered from `productName`** | **1,388 (99.6%)** |
| conflicts where both present | **20** of 1,486 |
| **existing values corrected** | **20** |
| final completeness | 48.4% null → **99.8% complete** |

**On the 20 conflicts** — every one is `deviceType = SMARTPHONE` against a `productName` that
names the actual product (`WEARABLE_WATCH6`, `TABLET_TABS9`). The product code carries the model
name as corroboration; `deviceType` looks like an uncorrected form default. **We trust
`productName` on conflict**, so `device_class = pn_device.fillna(deviceType)` — not the reverse.

This matters more than 20 rows suggests: those rows carry a **30% decline rate**, so labelling
them SMARTPHONE would dilute precisely the high-risk pocket the feature exists to isolate.

**Why it matters — this is where the signal concentrates:**

| device_class | n | decline rate |
|---|---|---|
| **WEARABLE** | 54 | **46.3%** |
| **LAPTOP** | 50 | **30.0%** |
| SMARTPHONE | 2,678 | 14.9% |
| TABLET | 83 | 13.3% |

A smartwatch claim is **3× more likely to be declined** than a phone claim. Without this parse we would be blind to that pattern on half the dataset.

**Both examples:** `deviceType = NaN` → `device_class = SMARTPHONE` (recovered).

### 6.2 `excessFee_eur` / `rrp_eur` — the currency fix

```python
rate = country.map({"SE": 11.3, "NL": 1.0, "FI": 1.0})
excessFee_eur = excessFee / rate
rrp_eur       = rrp / rate
```

**Applied to our examples:**

| | Claim A (NL) | Claim B (SE) |
|---|---|---|
| raw `rrp` | 1,799 | **15,490** ← looks 8.6× bigger |
| **`rrp_eur`** | **1,799** | **1,371** ← actually *smaller* |

Claim B's device looked 8.6× more expensive. After conversion it is revealed as the **cheaper** device. That inversion is the entire point.

**Measured:**

| approach | ROC-AUC | PR-AUC |
|---|---|---|
| raw money, no currency fix | 0.713 | 0.369 |
| **currency-converted to EUR** | 0.718 | 0.379 |
| ratios + percentile ranks (5 features) | 0.717 | 0.370 |
| **EUR + `excess_ratio`** | **0.724** | **0.384** |

A single conversion beat an entire block of five engineered ratio/rank features.

### 6.3 `excess_ratio` — the one derived feature that earns its place

```python
excess_ratio = excessFee / rrp
```

**Why it is not redundant with `excessFee_eur`:** it is a **different quantity**. `excessFee_eur` is *how much* the customer pays; `excess_ratio` is *what share of the device's value* that represents. €200 excess on a €300 phone and on a €2,000 laptop are entirely different propositions.

**Why it earns its place:**

| metric | value |
|---|---|
| single-feature AUC | **0.6036** — strongest numeric in the dataset |
| mean for Completed claims | 0.069 |
| mean for Declined claims | **0.111** |

**Economic interpretation:** when the excess is a large fraction of device value, claiming is barely worth the trouble — so the population of people who claim anyway is systematically different.

Also **currency-free by construction**: SEK/SEK and EUR/EUR both yield a plain fraction.

**Claim B:** 619 / 15,490 = **0.040** → the customer pays 4% of device value.

### 6.4 What we tested and CUT

Every candidate below was built, measured, and rejected.

#### Date features — cut

Tested on a **forward-in-time** split (train ≤ 2023-06-30, test after — n=2,171 / 709):

| date option | temporal PR-AUC |
|---|---|
| **no date features at all** | **0.380** |
| raw timestamps | 0.368 |
| derived durations (`policy_days`, `dev_age_days`) | 0.359 |
| durations + `start_year` | 0.373 |

**Neither option earns a place.** Not raw timestamps, not derived durations.

> **Important trap:** in *random* CV, raw timestamps scored 0.381 — the best of the group. On the temporal split they collapse to 0.368. A timestamp split is a **memorised calendar cutoff** ("policies after Aug 2022") that cannot generalise forward by construction. This is exactly why the temporal test exists.

#### Product term features — cut

| variant | ROC-AUC | PR-AUC |
|---|---|---|
| without product terms | 0.720 | 0.375 |
| + `pn_term_months` | 0.722 | 0.380 |
| + `pn_mandatory` + `pn_discount` | 0.720 | 0.375 |
| + `pn_payment` (categorical) | 0.719 | 0.377 |

All within noise. Cut.

> **We still parse `productName`** — but for `device_class` only. Everything else the parse produces is discarded.

#### `pn_generation` — cut (but a genuine finding)

While building the examples, Claim A's `productName` revealed a parser gap: `1Y` is an alternate encoding for `12M`, which my regex missed, creating a phantom NaN group of 556 rows with a 22.3% decline rate.

Investigating it surfaced a real pattern — newer catalogue generations decline far more often:

| `pn_generation` | n | decline rate |
|---|---|---|
| none (older catalogue) | 2,407 | **14.3%** |
| Q4B4 | 259 | **24.7%** |
| Q5B5 | 209 | **20.6%** |
| Q6B6 | 5 | 60% *(n too small)* |

But in-model it made no difference (AUC 0.722 → 0.715, PR-AUC 0.382 → 0.385). **Cut from the feature set — but documented, because it is a real business signal worth reporting to the product team.**

**General lesson:** a "missing" value is often not missing — it is *a different encoding convention*, and the convention itself is data.

#### Text surface features — cut

| variant | ROC-AUC | PR-AUC |
|---|---|---|
| full set (with `desc_len`, `desc_words`, `has_other`) | 0.719 | 0.383 |
| − drop `desc_len`, `desc_words` | 0.716 | 0.382 |
| − drop `has_other` | 0.717 | 0.379 |
| **− drop all three** | **0.722** | 0.377 |

The hypothesis was "people writing longer descriptions may be over-explaining a weak claim." Plausible — and false. Declined claims average 275 characters vs 255 for approved. Noise. **Cut.**

#### Regex damage flags — cut from the model, retained for explanation

Five multilingual regex patterns encoding the domain rule that **ADLD covers sudden accidental damage, not gradual wear or manufacturing defects**:

| flag | matches | decline rate: absent → present |
|---|---|---|
| `f_sudden` | *gevallen, tappade, trillade, straat, golvet, betonggolvet* | 22.6% (n=1,181) → **10.9%** (n=1,699) |
| `f_gradual` | *maanden, langzaam, börjat, gamla, started, normally* | 14.5% (n=2,726) → **37.7%** (n=154) |
| `f_defect` | *garantie, nooit gevallen, aldrig tappat, uit zichzelf* | 15.3% (n=2,760) → **25.8%** (n=120) |
| `f_water` | liquid vocabulary | corroborates `claimType` |
| `f_theft` | *politie, polisanmälan, gestolen* | corroborates `claimType` |

**Applied to our examples:**

| | Claim A (declined) | Claim B (approved) |
|---|---|---|
| narrative | *"using the phone **normally**… eventually I **saw**"* | *"**slipped**… **fell** with the screen onto the **concrete floor**"* |
| `f_sudden` | **0** | **1** |
| `f_gradual` | **1** | 0 |

The flags fire exactly as a human assessor would read them.

**But measured in the full model:**

| variant | ROC-AUC | PR-AUC |
|---|---|---|
| no flags | **0.720** | 0.375 |
| + 5 regex flags | 0.716 | 0.376 |

**Zero contribution.** Once TF-IDF and embeddings are present, they already contain everything the flags were capturing.

> **Correction on record:** an earlier ablation measured these flags contributing PR-AUC 0.317 → 0.260 — but that was on a **tabular-only** model with no dense text representation. In the full model the contribution is nil. The earlier framing overstated their value.

**Decision: cut from the model features, but compute at explanation time** inside the GenAI layer. They are the only text feature a human can read:

> *"This claim was flagged because the description indicates damage developing over time, which the ADLD policy does not cover — it covers sudden accidental damage."*

That is an explanation a customer can act on and an adjuster can verify. Running a regex on one claim's text at explanation time costs nothing and keeps the feature pipeline clean.

---

## 7. The text pipeline explained

### 7.1 Why text must become numbers

A machine learning model **cannot read**. LightGBM's entire vocabulary is questions like *"is feature #7 greater than 0.4?"* There is no "greater than" for a sentence.

So the narrative must be converted into a **row of numbers**. That is all "text features" means.

**Step 0 — the two text columns are glued into one:**

```python
txt = issueDesc + " || " + other
```

`other` is only populated in 22% of rows and reads as more of the same story, so it is concatenated rather than treated separately.

### 7.2 What TF-IDF is

**TF-IDF turns text into a table by counting terms — weighting rare ones more heavily than common ones.**

- **TF** (*Term Frequency*) — how often does this term appear in **this** document?
- **IDF** (*Inverse Document Frequency*) — how rare is this term across **all** documents?

Multiply them. The intuition: *a term common everywhere tells you nothing; a rare term is informative.*

#### Worked example — 3 tiny claims, word-level

```
doc0: "telefoon gevallen op straat"           (phone fell on street)
doc1: "telefoon gevallen op de grond"         (phone fell on the ground)
doc2: "scherm werkt langzaam sinds maanden"   (screen works slowly since months)
```

**Step 1 — build the vocabulary.** 11 unique words → **11 columns**:

```
['de', 'gevallen', 'grond', 'langzaam', 'maanden', 'op', 'scherm', 'sinds', 'straat', 'telefoon', 'werkt']
```

> *This is the key mechanism: vocabulary size becomes the number of columns.*

**Step 2 — fill the table:**

| | de | gevallen | grond | langzaam | maanden | op | scherm | sinds | straat | telefoon | werkt |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **doc0** | 0.00 | 0.46 | 0.00 | 0.00 | 0.00 | 0.46 | 0.00 | 0.00 | **0.60** | 0.46 | 0.00 |
| **doc1** | 0.52 | 0.39 | **0.52** | 0.00 | 0.00 | 0.39 | 0.00 | 0.00 | 0.00 | 0.39 | 0.00 |
| **doc2** | 0.00 | 0.00 | 0.00 | **0.45** | **0.45** | 0.00 | **0.45** | **0.45** | 0.00 | 0.00 | **0.45** |

**The weighting at work:**
- `gevallen` appears in doc0 **and** doc1 → common → weight 0.46 / 0.39
- `straat` appears only in doc0 → rare → weight **0.60**

And note doc2 shares **zero** columns with doc0/doc1 — a model instantly sees it is a different kind of claim.

### 7.3 Why character fragments, not words

We use `analyzer="char_wb", ngram_range=(3,5)` — 3-to-5 character chunks, not words.

The word `gevallen` becomes:

```
' ge', ' gev', ' geva', 'gev', 'geva', 'geval', 'eva', 'eval', 'evall',
'val', 'vall', 'valle', 'all', 'alle', 'allen', 'lle', 'llen', 'len'
```

**Three reasons:**

1. **Nordic languages inflect heavily.** Swedish "dropped" appears as `tappade`, `tappades`, `tappat`, `tappa`. As whole words those are four unrelated columns; as fragments they all share `tapp`, `appa` — related for free, no dictionary, no language detection.
2. **Three languages, one vectoriser.** No per-language tokenizer needed.
3. **The `***` PII masks.** Character fragments step around them gracefully; word-splitting chokes.

### 7.4 What happens on the real data

```
input:   2,880 claims
output:  matrix of 2,880 rows × 31,510 columns
```

| metric | value |
|---|---|
| columns created | **31,510** |
| sparsity | **98.87% zeros** |
| avg non-zero fragments per claim | 355 |

31,510 columns against 2,880 rows is 11× more columns than rows — guaranteed overfitting.

### 7.5 SVD — the compression step

SVD (Singular Value Decomposition) finds the directions carrying the most information and discards the rest:

```
31,510 columns  ──SVD──►  64 columns    (retains 24.3% of variance)
```

**Demonstrated on the toy example — 11 columns squeezed to 2:**

```
doc0 ("fell on street")   ->  [ 0.878,  0.000]
doc1 ("fell on ground")   ->  [ 0.878,  0.000]   ← identical to doc0
doc2 ("slowly, months")   ->  [-0.000,  1.000]   ← far away
```

Two numbers preserved the distinction perfectly. The two accident claims landed in the same spot; the gradual-damage claim landed elsewhere.

The discarded 75% of variance is mostly noise — one-off fragments appearing in a single claim and never again.

**SVD width tuning:**

| components | PR-AUC |
|---|---|
| 32 | 0.358 |
| **64** | **0.362** |
| 128 | 0.344 |

64 is the optimum. Above it, 2,880 rows cannot support the dimensionality and it overfits.

### 7.6 Embeddings — the second representation

TF-IDF has one fatal blind spot: **it sees only letters, never meaning.**

Tested on the same accident written in two languages:

```
NL: "de telefoon is op de grond gevallen en het scherm is gebarsten"
SE: "telefonen tappades i golvet och skarmen sprack"

shared words:       { }      ← empty set
TF-IDF similarity:  0.090    ← "these are unrelated"
```

They describe an **identical event**.

An **embedding model** — a small neural network pre-trained on billions of sentences across ~50 languages — converts any sentence into 384 numbers representing its *meaning*:

```
doc0 -> [0.019, 0.043, -0.021, -0.009, ... 380 more]
```

**Cross-language similarity, same sentences:**

| pair | TF-IDF | **Embeddings** |
|---|---|---|
| Dutch vs Swedish (same accident) | 0.090 ✗ | **0.885** ✓ |
| Dutch vs English (same accident) | 0.022 ✗ | **0.962** ✓ |
| Swedish vs English (same accident) | 0.028 ✗ | **0.900** ✓ |

**And it separates concepts automatically:**

| | NL-dropped | SE-dropped | NL-gradual | SE-gradual |
|---|---|---|---|---|
| **NL-dropped** | 1.000 | **0.885** | 0.389 | 0.110 |
| **SE-dropped** | 0.885 | 1.000 | 0.251 | 0.202 |
| **NL-gradual** | 0.389 | 0.251 | 1.000 | **0.533** |

The two "dropped" sentences cluster; the two "gradual" sentences cluster; the groups sit far apart. **The embedding model automatically discovered the sudden-vs-gradual distinction that required hand-written regex** — across languages, unprompted.

### 7.6b Which embedding model? — measured on this dataset

The embedding model is a *choice*, not a fixed component. Four candidates benchmarked on the actual claims (8 tabular + 64 TF-IDF + 64 embedding SVD, group-aware 5-fold, 3-seed averaged):

| model | dims | params | ROC-AUC | PR-AUC | CPU encode time |
|---|---|---|---|---|---|
| `paraphrase-multilingual-MiniLM-L12-v2` | 384 | 118M | 0.709 | 0.380 | **119s** |
| `paraphrase-multilingual-mpnet-base-v2` | 768 | 278M | 0.708 | 0.392 | 837s |
| **`intfloat/multilingual-e5-large`** ✅ | **1024** | **560M** | **0.726** | **0.420** | **883s** |
| `BAAI/bge-m3` | 1024 | 568M | **0.731** | **0.428** | 58,627s ⚠️ |

**This is the single largest accuracy gain of any decision in this analysis.**

| upgrade | PR-AUC gain | relative |
|---|---|---|
| MiniLM → e5-large | **+0.040** | **+10.5%** |
| MiniLM → BGE-M3 | **+0.048** | **+12.6%** |

Both sit well outside the ±0.03 fold-to-fold noise band, so these are real gains rather than favourable draws.

**Recommendation: `multilingual-e5-large`.**

BGE-M3 scores marginally higher (+0.008 PR-AUC) but took **58,627s — 16.3 hours — versus 883s (14.7 min) for e5-large.** That is a **66× cost** for a gain inside the noise band.

> ⚠️ **Caveat on the BGE-M3 timing:** it is almost certainly a configuration artifact, not an inherent model cost. BGE-M3 defaults to an **8,192-token** context window in `sentence-transformers`, while our narratives are ~205 characters. Setting `max_seq_length=512` should reduce encoding time by well over an order of magnitude. **This is worth re-testing** — if BGE-M3 encodes in comparable time to e5-large once capped, it becomes the better choice on raw accuracy.

**Practical notes:**
- e5-large requires a `"query: "` prefix on each input for symmetric similarity tasks (applied in the benchmark above).
- Both models are open-weight and **self-hostable**, preserving the GDPR posture described in §7.9.
- 560M params runs comfortably on CPU; no GPU needed for a dataset this size.

**Models considered and not benchmarked:**

| model | why not tested |
|---|---|
| Qwen3-Embedding-8B | #1 MTEB multilingual (70.6) but 8B params — needs a GPU to serve |
| NVIDIA Nemotron-3-Embed-1B | #1 on RTEB, 2048 dims, covers NL/SE/FI — 1.14B params, GPU-preferred |
| OpenAI `text-embedding-3-large` | 64.6 MTEB, **explicitly weak on European languages**; also sends EU claim text offshore (§7.9) |
| Cohere `embed-v4` | strongest commercial multilingual option at $0.12/M — but same GDPR concern |
| Nordic-specific (KB-BERT, etc.) | outperform multilingual models on Scandinavian benchmarks, but would require 3 models + language detection, and kill cross-lingual transfer for Finland's 136 claims |

> **Cost note:** at 2,880 claims (~170K tokens), *any* paid API costs roughly **$0.02 total**. Cost is not the deciding factor at this scale — **GDPR and reproducibility are** (§7.9). Cost only becomes material at production volume, where embeddings are recomputed on every retrain and every prediction.

### 7.7 Where 128 comes from

```
issueDesc  ─┐
            ├─► one text ─┬─► char TF-IDF (31,510) ─► SVD(64) ─► 64 numbers
other      ─┘             └─► MiniLM embeddings (384) ─► SVD(64) ─► 64 numbers
                                                                    ─────────
                                                                    128
```

**128 = 64 + 64.** Two conversion methods, 64 dimensions each. It has nothing to do with there being 2 text columns — those are glued into one text first.

### 7.8 Why both representations, not one

| | char TF-IDF | embeddings |
|---|---|---|
| sees | exact letters | meaning |
| NL vs SE, same accident | 0.09 ✗ | 0.885 ✓ |
| exact wording precision | ✓ sharp | blurry |
| deterministic / inspectable | ✓ | ✗ |
| helps Finland's 136 claims | barely | ✓ |
| needs model download | no | 90 MB |

**Measured — columns, accuracy and training time together:**

| configuration | columns | ROC-AUC | PR-AUC | train time |
|---|---|---|---|---|
| tabular only | 8 | 0.631 | 0.259 | 2.0s |
| raw embeddings, no SVD | **392** | 0.699 | 0.355 | 8.4s |
| embeddings → SVD64 | 72 | 0.689 | 0.357 | **4.2s** |
| TF-IDF → SVD64 | 72 | 0.693 | 0.339 | 12.4s |
| **BOTH → 128** | **136** | **0.724** | **0.384** | 13.3s |
| raw TF-IDF, no SVD | 27,689 | 0.682 | 0.324 | 60.9s |

**Three conclusions:**

1. **SVD does not add columns — it removes them.** "Embeddings without SVD" is **392 columns**; the full combined pipeline is **136**. Skipping compression *triples* the width.
2. **SVD saves time and improves accuracy.** 384 raw → 8.4s; compressed to 64 → **4.2s**, with PR-AUC unchanged. Raw TF-IDF at 27,689 columns took 61s and scored **worse** (0.324 vs 0.339) — compression strips one-off fragments the model would otherwise memorise.
3. **TF-IDF adds +0.029 PR-AUC (~8% relative) for ~9 seconds.** Embeddings are lossy by design — they capture *"this is warranty-ish"*; TF-IDF captures *"the word `garantie` is literally present."* Insurance decisions hinge on specific vocabulary, so both matter.

### 7.9 Why embeddings run locally, not via API

| consideration | detail |
|---|---|
| **GDPR** ⚠️ | These are **EU claim narratives** (NL/SE/FI). Sending them to a third-party US API makes that vendor a **data processor** — requiring a DPA, a transfer mechanism, and a lawful basis. Local inference keeps them inside the VPC. |
| **Cost at scale** | Embeddings are recomputed on every retrain and every prediction. Free locally; per-call forever via API. |
| **Reproducibility** | API models are deprecated and silently updated, shifting features underneath you. Pinned local weights give byte-identical vectors in two years — directly relevant to the MLOps requirement. |
| **Latency** | ~24 ms/claim in-process (119s for all 2,880 on CPU) vs a network round-trip plus rate limits in the prediction path. |

> **The split I would defend: local embeddings for features, frontier LLM for explanations.** Different jobs, different tools. The GenAI explanation step is genuine reasoning where model quality matters; feature extraction is not.

*(AWS Bedrock offers in-region embeddings as a managed middle path if self-hosting is unattractive.)*

---

## 8. Validation methodology

Everything above depends on measuring honestly. Four rules:

### 8.1 Group-aware cross-validation — mandatory

```python
StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
groups = issueDesc + "|" + policyStartDate + "|" + model
```

**Why:** 157 rows are re-submitted duplicate claims. A random split places the Completed copy in train and the Declined copy in test, and the model appears to score well by memorising. Group-aware splitting keeps them together.

### 8.2 Average over multiple seeds

Single-seed results swing by ±0.02 on this dataset. Two examples from this analysis where a single seed was misleading:

| config | single seed | **4-seed average** |
|---|---|---|
| 8-feature minimal | 0.724 / 0.384 | **0.708 / 0.375** |
| 24-feature set | 0.720 / 0.383 | **0.705 / 0.374** |

Both single-seed numbers were favourable draws. Conclusions here are drawn from seed-averaged results.

### 8.3 PR-AUC as the primary metric

At a 15.7% base rate, ROC-AUC is optimistic and dominated by the majority class. **PR-AUC** reflects what we care about: can we actually find the declines? Baseline PR-AUC = 0.157 (the base rate).

### 8.4 Temporal holdout as a production-realism check

Train on policies starting ≤ 2023-06-30 (n=2,171, 15.1% decline), test after (n=709, 17.6% decline). This is what catches features that look good in random CV but cannot generalise forward — as it did for raw timestamps.

---

## 9. Results

### 9.1 The final feature set

**8 tabular + 128 text = 136 features**

```
CATEGORICAL (5)   country · coverage · device_class · claimType · policyStatus
                  → passed as pandas `category` dtype; LightGBM splits natively,
                    no one-hot, and NaN gets its own learned routing direction

NUMERIC (3)       excessFee_eur · rrp_eur · excess_ratio

TEXT (128)        64 char-TF-IDF SVD components
                  64 embedding SVD components
                     └─ model: intfloat/multilingual-e5-large (1024-dim, self-hosted)
                        see §7.6b for the benchmark behind this choice
```

**Headline: ROC-AUC 0.726 · PR-AUC 0.420** — against a 0.157 base rate, and 0.259 for the same tabular features with no text.

### 9.2 Feature-set comparison (4-seed averaged)

| config | tabular features | ROC-AUC | PR-AUC |
|---|---|---|---|
| **A. minimal (chosen)** | **8** | **0.708** | **0.375** |
| B. + dates + product terms | 11 | 0.702 | 0.369 |
| C. earlier 24-feature set | 24 | 0.705 | 0.374 |

**8 features perform identically to 24.** Parsimony wins on maintenance, monitoring surface, and overfitting risk.

### 9.3 Model family comparison

All group-aware 5-fold, tabular + text:

| model | ROC-AUC | PR-AUC |
|---|---|---|
| random baseline | 0.500 | 0.157 |
| regex rules only, no learning | 0.631 | 0.250 |
| Logistic Regression (tabular) | 0.656 | 0.306 |
| Random Forest (tabular) | 0.673 | 0.303 |
| HistGradientBoosting (tabular) | 0.645 | 0.316 |
| LightGBM (tabular) | 0.649 | 0.310 |
| CatBoost (tabular) | 0.670 | 0.333 |
| TF-IDF + LogReg (text only) | 0.702 | 0.330 |
| LogReg + TF-IDF-SVD64 | 0.705 | 0.367 |
| CatBoost native `text_features` | 0.704 | 0.353 |
| LightGBM + text (MiniLM embeddings) | 0.709 | 0.380 |
| **LightGBM + text (e5-large embeddings) — chosen** | **0.726** | **0.420** |
| LightGBM + text (BGE-M3 embeddings) | 0.731 | 0.428 |

The final two rows differ only in the embedding model (§7.6b) — the tabular features and TF-IDF block are identical.

### 9.4 Contribution of each block

| feature set | PR-AUC |
|---|---|
| tabular only (8 features) | 0.259 |
| + text, MiniLM embeddings | 0.380 |
| **+ text, e5-large embeddings** | **0.420** |

**Text delivers a 62% relative improvement.** It is not one feature family among several — it is the model.

Note the split within that gain: moving from *no text* to *MiniLM text* is +0.121; upgrading the embedding model alone is a further **+0.040**. Both steps matter, and the second was nearly missed — see §10.2.

### 9.5 Is the model actually useful?

ROC-AUC 0.72 sounds modest until you examine how it distributes risk. Out-of-fold risk deciles:

| decile | n | decline rate | lift vs base |
|---|---|---|---|
| 0 (safest) | 288 | 5.2% | 0.33× |
| 5 | 288 | 13.2% | 0.84× |
| 8 | 288 | 26.0% | 1.66× |
| **9 (riskiest)** | 288 | **44.1%** | **2.80×** |

The top decile is **8.5× riskier** than the bottom.

**Operating points for triage:**

| policy | volume auto-approved | declines missed |
|---|---|---|
| auto-approve safest **50%** | 50% | 117 / 453 (**8.1%**) |
| auto-approve safest 60% | 60% | 155 / 453 (9.0%) |
| auto-approve safest 70% | 70% | 195 / 453 (9.7%) |
| auto-approve safest 80% | 80% | 251 / 453 (10.9%) |

> **The right framing is not "predict the decision" — it is "triage the queue and produce a calibrated confidence score."** Auto-approving the safest half clears 50% of the queue with no human touch; routing the top two deciles to adjusters puts 20% of volume in front of humans containing 45% of all declines.
>
> This framing is both the honest read of a 0.72-AUC model **and** what makes the GenAI explanation layer necessary rather than decorative.

Calibration: **Brier score 0.124**.

---

## 10. Known limitations

State these explicitly rather than burying them.

### 10.1 Slice performance is uneven ⚠️

Out-of-fold AUC by segment:

| slice | n | AUC |
|---|---|---|
| SE | 1,211 | 0.721 |
| NL | 1,533 | 0.702 |
| **FI** | 136 | **0.561** |
| Online Portal | 2,687 | 0.715 |
| **Email** | 133 | **0.528** |
| Accidental Damage | 2,715 | 0.710 |
| **Theft** | 98 | **0.616** |
| **Liquid Damage** | 67 | **0.590** |
| SMARTPHONE | 2,698 | 0.705 |
| **TABLET** | 74 | **0.504** |

The model works on the majority segment (Dutch/Swedish smartphone accidental-damage claims via the portal) and is **near-random on Finland, on email intake, and on theft/liquid claims**.

**Implications:**
- A single global threshold would systematically under-serve those groups → a **fairness** issue for the responsible-AI section.
- These segments are the natural brief for the **optional synthetic-generation task** — generate exactly these underrepresented patterns.

### 10.2 There is an accuracy ceiling — but it was lower than we assumed

**A correction worth recording.** Through most of this analysis, every model family plateaued around **0.72 AUC / 0.38 PR-AUC** regardless of capacity, and the conclusion drawn was that **label noise** set a hard ceiling — 64 duplicate-narrative groups carry contradictory outcomes, and no model can separate two identical rows with different labels.

That reasoning was used to predict that a better embedding model would buy "+0.01–0.02 PR-AUC at best." **It bought +0.048** (§7.6b) — outside the noise band, and a 12.6% relative gain.

**The lesson:** the plateau was real, but it was not the *data's* ceiling — it was the ceiling imposed by a small, dated (2021) embedding model. A shared bottleneck across model families can look exactly like an irreducible limit. It was only distinguishable by changing the component every configuration had in common.

**What still holds:** label noise is genuinely irreducible, and it is why performance lands near 0.43 PR-AUC rather than 0.80. Fine-tuning a transformer on 2,880 rows with 453 positives remains a bad idea. But the ceiling should be treated as **empirical, not theoretical** — worth re-probing whenever a shared component changes.

**Open item:** BGE-M3 scored highest (0.428) but its 16.3-hour CPU encode is likely a `max_seq_length` misconfiguration rather than a real cost. Re-testing with the context capped at 512 tokens is the highest-value remaining experiment.

### 10.3 Temporal generalisation degrades modestly

| validation | ROC-AUC | PR-AUC |
|---|---|---|
| random group CV | 0.719 | 0.383 |
| **forward-in-time split** | **0.668** | **0.317** |

Expected degradation, not collapse — the model generalises forward. But combined with the 2024 decline-rate climb (§1), it is concrete evidence for the drift-monitoring requirement.

### 10.4 Possible label leakage in `excessFee`

`excessFee` is null in only 6 rows — but **5 of those 6 were declined (83% vs a 15.7% base rate)**.

n=6 is far too small to act on, but it raises the right question: **is `excessFee` assigned at policy sale, or during claim assessment?** If it is set when a claim is approved for repair, it is **post-decision information** and using it is leakage.

Evidence says mostly safe — it is populated on declined claims too, and is single-valued per product for 49% of products, as one would expect of a policy attribute. **But this must be confirmed with the business owner before shipping**, and recorded in the assumptions section.

### 10.5 Missing incident date

No claim/incident date means the strongest feature in conventional claims modelling — *time from policy inception to incident* — cannot be computed. `policyStatus` is a weak substitute.

---

## Appendix: full column disposition

| # | column | disposition | reason |
|---|---|---|---|
| 1 | `excessFee` | → `excessFee_eur`, `excess_ratio` | mixed currency |
| 2 | `rrp` | → `rrp_eur`, `excess_ratio` | mixed currency |
| 3 | `balanceRRP` | **drop** | fed only cut features |
| 4 | `oldBalanceRRP` | **drop** | identical to `balanceRRP` |
| 5 | `productName` | → `device_class` | structured code; raw form overfits |
| 6 | `productDesc` | **drop** | = country × coverage, local language |
| 7 | `coverage` | **KEEP** | claim validity boundary |
| 8 | `productCode` | **drop** | 97% bijective with `productName` |
| 9 | `policyStartDate` | pipeline only | split + drift monitoring |
| 10 | `policyEndDate` | pipeline only | split + drift monitoring |
| 11 | `policyStatus` | **KEEP** | Grace Period → 28.6% decline |
| 12 | `retailerName` | **drop** | p = 0.15, not significant |
| 13 | `deviceType` | → `device_class` | 48.4% null |
| 14 | `make` | **drop** | constant |
| 15 | `model` | **drop** | 363 categories, 116 singletons |
| 16 | `purchaseDate` | pipeline only | split + drift monitoring |
| 17 | `deviceCost` | **drop** | constant (0) |
| 18 | `relationship` | **drop** | constant ("self") |
| 19 | `channel` | **drop** | p = 0.73, noise |
| 20 | `claimType` | **KEEP** | interacts with device class |
| 21 | `country` | **KEEP** | market + currency key |
| 22 | `status` | **TARGET** | → `y` |
| 23 | `turnOnOff` | **drop** | AUC 0.511, self-contradictory |
| 24 | `touchScreen` | **drop** | AUC 0.566, self-contradictory |
| 25 | `smashed` | **drop** | constant (False/null) |
| 26 | `frontCamera` | **drop** | AUC 0.516 |
| 27 | `backCamera` | **drop** | AUC 0.509 |
| 28 | `frontOrBackCamera` | **drop** | constant (False/null) |
| 29 | `audio` | **drop** | AUC 0.526 |
| 30 | `mic` | **drop** | AUC 0.518 |
| 31 | `buttons` | **drop** | `True` in 7 rows |
| 32 | `connection` | **drop** | `True` in 1 row |
| 33 | `charging` | **drop** | `True` in 1 row |
| 34 | `other` | **KEEP** (text) | concatenated to `issueDesc` |
| 35 | `issueDesc` | **KEEP** (text) | most predictive column |

**Summary: 6 kept directly · 4 as ingredients · 4 for pipeline · 21 dropped.**

---

*All metrics produced with group-aware `StratifiedGroupKFold(5)`, seed-averaged where stated. Baseline PR-AUC = 0.157 (the class base rate).*
