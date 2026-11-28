# Humanize Shakespeare test

The stock revision pass reproduced the reported limitation. Its changes were structural and it produced no dramatic speech. I then tested a staged adaptation of the same factual brief. This report records the actual differences between the runs.

## The five plays

I extracted speech from all five acts of each Folger Shakespeare Library edition and ingested the results into a separate Humanize profile. The plain-text samples kept the speech order, speakers, and verse line breaks. The XML metadata and editorial front matter stayed outside the profile. The manifest supplies the edition URL, corpus hashes, act counts, and Humanize document ID. [Folger Shakespeare Library downloads](https://www.folger.edu/explore/shakespeares-works/download/)

| Work | Speaker turns | Verse line elements | Humanize ID |
|---|---:|---:|---:|
| Hamlet | 1,138 | 2,922 | 1 |
| King Lear | 1,064 | 2,625 | 2 |
| Macbeth | 649 | 2,203 | 3 |
| Othello | 1,182 | 2,905 | 4 |
| The Tempest | 647 | 1,782 | 5 |

Humanize found speaker changes, stage directions, questions, short lines, and sentence continuations in all five works. The median short dialogue line had eight words and the median turn was one line. The adaptation plan JSON records exact source spans for the measured features and observed turn openers.

## What changed

| Run | Changes | Multi-speaker scenes | Lines with a 10-syllable reading | Scenes with line continuation |
|---|---|---:|---:|---:|
| V0 · stock revision | 29 optional paragraph breaks and 1 optional sentence split applied. | 0 / 7 | — | 0 / 7 |
| V1 | Added staged dialogue, scene directions, speaker turns, and a fact record copied verbatim. | 7 / 7 | 5 / 32 | 1 / 7 |
| V2 | Fed back line lengths and tightened the verse target. More lines reached ten syllables. The speeches were end-stopped. | 7 / 7 | 38 / 42 | 0 / 7 |
| V3 | Editorial rehearsal after two timed-out automated attempts. Reworked line continuations, props, and replies, then submitted the script to Humanize for validation. | 7 / 7 | 42 / 42 | 7 / 7 |

The evidence ZIP includes the actual prompts, accepted machine-readable outputs, complete version text, and unified diffs. The same 14 factual blocks appear verbatim in every staged pass. The two successful automated passes used GPT-6 Luna Extra High and recorded zero tool-use events. Both third-pass model requests timed out after 240 seconds each and wrote no candidates. The final verse had a direct editorial pass which Humanize then validated. The two failed requests and their recorded outcomes are in the ZIP.

## One scene across the staged passes

These excerpts come from the scene on U.S. equity exposure. The index weight and custodial holdings stayed in the adjacent fact record.

**V1**

```text
CLERK:
A benchmark’s weight tells where its measure leans.

MERCHANT:
It does not tell whose purse bears every share.

WATCH:
Where booked, who bears the risk, where sales are made—
Three questions, three ledgers. Which one proves the claim?
```

**V2**

```text
CLERK:
One index weighs the market, not the purse.
It tells no hand that owns the measured share.

MERCHANT:
A book may lodge the shares in foreign rooms.
Their sales can cross the map's dividing lines.

WATCH:
Who bears the risk? The record may mislead.

CLERK:
The keeper's place may differ from the hand.
```

**V3**

```text
CLERK:
Within this book the shares are writ by place
Where they are kept; whose hand they feed lies hid.

MERCHANT:
Show me the hand that takes the loss, good clerk.
Where earn they bread? Look, here the book is mute.

WATCH:
This weight tells how the market leans; thy book
Can tell thee where they lie; ask who is bound.
```

## Final review

The acceptance test required seven multi-speaker scenes, a plausible ten-syllable reading for at least 85% of spoken lines, line continuation in at least four scenes, 14 verbatim factual blocks, and zero matching eight-word runs from the five samples. Humanize validated the scene structure, fact record, and copied sequences. The local meter check used CMUdict plus a few period-word readings. The table uses each run’s original result. The final pass also recognizes common possessives. Ten syllables alone cannot establish meter or original pronunciation. [Carnegie Mellon Pronouncing Dictionary](https://github.com/cmusphinx/cmudict) · [Folger on hearing Shakespeare’s verse](https://www.folger.edu/podcasts/shakespeare-unlimited/hearing-a-play-della-gatta/)

As a comparator, the same dictionary check found a possible ten-syllable reading for 49 of 120 systematically sampled Folger line elements. It could not resolve at least one word in 21 of those lines. The percentage target is an editorial constraint on the new verse, so corpus comparison relied on additional traits such as alternation and abrupt replies.

### Reading the final scenes

The staged reading uses the most transferable traits from the five samples. Each scene turns on a question or challenge that prompts a reply. A recurring set of objects gives the speeches a physical action. The dialogue crosses line breaks within a turn and uses brief questions to force a change of argument. Archaisms are light and functional, including “ere,” “Nay,” “writ,” and “doth.”

| Scene | The dramatic turn |
|---|---|
| Changing of the Houses | The Clerk’s key opens the room. The Watch makes the speakers reckon with the hand that still holds the seal. |
| The Purse and the Rate | The Watch asks whether taxing the loaf gives Congress control of rates. The Clerk points to a separate balance. |
| The Neighbours at the Gate | The Watch treats one tariff as a verdict on all shares. The others answer with the links in the supply chain and the local stalls. |
| Whose Gold Lies Here? | The Merchant asks who bears the loss. The Watch answers by distinguishing what a benchmark weighs from what a custody book records. |
| The Dollar Crosses the Sea | The same wind fills one sail and drives another vessel toward the rocks. Different balance sheets face different effects. |
| Three Endings, Yet Unplayed | Each turn advances a different condition. The exchange ends on a question about cost and fear, with no prediction of the winning scenario. |
| What the Watch Must Mark | A question about when words become deeds leads to the Watch’s instructions to follow votes, accounts, and actual changes. |

Two representative readings illustrate the intended stress alongside the syllable counts.

- “the KEY / is THEIRS / that LETS / them IN / the ROOM”
- “is BOUND / by LINKS / to WHEELS / be YOND / our SIGHT”

These are plausible spoken readings, and the rest of the script allows variation in delivery. The comparison covers this deck and its staged style. It does not establish that normal Humanize prose revisions can handle every form or voice.

This is a documented reading against the five-work profile and formal checks. A blind attribution test was outside this run.

## Repeat the comparison

Stage the Folger-normalized samples in a separate Humanize profile and confirm the extraction. Run prepare_revision and apply_revision on baseline.txt. For the staged passes, call prepare_adaptation with the scenes from source-brief.json, then call apply_adaptation with the same scenes, the returned plan ID, and the candidate scenes. The evidence package contains the rehearsal script and recorded inputs and outputs.
