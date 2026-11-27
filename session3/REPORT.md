# Does Response-Format Handling Change Qwen Reranking of a Fixed FAR-Trans Candidate Pool?

**Student:** Valentina Aleksandrovna Plastinina | **Team:** IHTFS | **Date:** 2026-11-27
**Assignment:** Project Session 3 / Homework 3 — Test Your Project Idea (Ranker track)
**Repository:** github.com/PlastininaVA/hse-llm4rec-26-ihtfs
**Experiment commit:** `84090fc` (branch `main`, `session3/`)
**Experiment code/commit:** workspace `far-trans-hw3` (local), inference notebook `src/hw3_inference.ipynb`

## Abstract

I continue the team's Ranker study: does an open-weight LLM reranker improve mean
nDCG@10 over reciprocal rank fusion (RRF) when both rank the same 50-candidate
pool for 100 FAR-Trans users? In Session 2 every Qwen response was Markdown-fenced
and rejected by a strict JSON validator, so the LLM silently used the RRF fallback
and the comparison was inconclusive. This homework runs a fresh Qwen2.5-1.5B
inference and compares two response-handling mechanisms on the *same* saved
answers: a strict whole-text `json.loads` (the Session-2 behavior) and a robust
extractor that strips the outer fence. Fixing the format lets 86/100 model rankings
enter evaluation, yet Qwen (nDCG@10 0.026642) still does not beat RRF (0.035536) on
this teaching sample. The negative result is reproducible — it matches the Session-2
post-hoc value exactly — and it is reported as such.

## 1. Introduction

The project predicts which assets a customer will buy next, using only information
available before a prediction date; the common output is a Top-10 list scored by
nDCG@10 against future purchases [1]. nDCG@10 measures ranking accuracy, not
profitability. A customer's *most recent* purchase and their *most frequent* sector
can disagree; a language model might weight these differently, but it can only
reorder assets that are already in its candidate list.

**Research question (Ranker track, intervention = response-format handling).** For
the deterministic 100-user FAR-Trans teaching cohort, does Qwen2.5-1.5B-Instruct
reranking — evaluated with a robust JSON extractor — improve mean nDCG@10 over the
RRF control on the same frozen candidate pool, and does the choice of response
parser change that conclusion?

**Ablation (one component, same saved responses).** I remove one component of the
response-handling pipeline: the robust extraction. Re-parsing the *same* Qwen
answers with the Session-2 strict validator isolates the contribution of the
format-handling layer, holding model, prompt, candidates and initial order fixed.

**Importance.** The question asks whether a simpler, cheaper rule-based pipeline
(RRF) is enough once the candidate set is fixed, and whether a formatting fix —
not a model change — is what actually moves the result. A recommendation product
owner deciding whether to add LLM inference needs to know both whether the LLM adds
value and whether observed losses are real or an artefact of output parsing.

## 2. Related Work

| Study (authors, year, venue) | Method | Data & evaluation | Limitation / connection |
|---|---|---|---|
| Sanz-Cruzado, Droukas, McCreadie, 2024, Fin-RecSys [1] | FAR-Trans; transaction, price, hybrid recommenders | Purchase nDCG / return | Six-month protocol excludes prior buys; our teaching task allows repeats |
| Hou et al., 2024, ECIR [2] | LLM candidate reranking; prompt-bias studies | MovieLens, Amazon Games | Closest method; no financial assets, no RRF control |
| Cormack, Clarke, Buettcher, 2009, SIGIR [3] | RRF fusion of ranked lists | TREC / LETOR | Our non-LLM control; not tuned for finance |
| Bao et al., 2023, RecSys [4] | TALLRec LLM alignment | Movies/books | Requires tuning; my study is zero-shot |

**Nearest prior work and gap.** Hou et al. [2] showed LLM reranking is sensitive to
input and candidate presentation. I did not find the same LLM-versus-RRF comparison
on a recency-aware FAR-Trans pool under the course's repeat-purchase rule, in
particular isolating the *response-format parsing* step. This is a narrow gap in
the reviewed work, not a claim that no related study exists.

## 3. Method

**Data and split.** Public FAR-Trans release [5]; source-file SHA-256 hashes match
Session 2 exactly (e.g. `transactions.csv` `358871fa…`). Teaching protocol: 100
warm users, cutoff `2021-06-01`, 30-day future-Buy label window, repeats allowed,
empty truth scored zero. 11 of 100 users have future purchases.

**Fixed candidate pool and control.** For each user I freeze a pool of 50 assets:
top-20 by latest Buy, top-20 by CBF, top-10 by popularity, deduplicated, filled to
50 by descending RRF score with `k=60` [3]. The RRF Top-10 within that pool is the
non-LLM control and also the fallback for any invalid model answer. Candidates and
their initial order are identical across all compared methods.

**Intervention.** Qwen2.5-1.5B-Instruct [6], revision `989aa79…` (pinned, same as
Session 2), greedy decoding, `max_new_tokens=96`, FP16. Each user's prompt reuses
the frozen Session-2 template (prompt SHA-256 `2b8db1e5…`): the same history,
feature tokens and source ranks, with opaque per-user aliases; future labels are
never in the input. Inference ran on a Colab T4 GPU (`torch`/`transformers` 5.22.1)
because the corporate network blocks HuggingFace locally; the notebook reads the
frozen prompts and writes one raw response per user.

**Two response-handling mechanisms (main vs ablation).** Both are applied to the
*same* saved raw answers, so the comparison never changes the model output:
- `qwen_fixed` (main): robust extractor — strips an outer Markdown fence, then the
  first JSON object — then validates a 10-unique-in-pool alias list.
- `qwen_strict` (ablation): Session-2 behavior — whole-text `json.loads` — then the
  same validation. This removes exactly the fence-handling component.

Invalid answers under either mechanism fall back to that user's RRF Top-10 and are
counted, not dropped. The candidate set and its initial order are never modified.

## 4. Experiments

Results on the same 100 users, cutoff and labels. nDCG@10 is the all-user macro
mean (empty truth = 0) with the nonempty-mean and count reported separately.
Full-precision values are in `outputs/eval_main/metrics.json`.

| Method | Users | Nonempty | nDCG@10 all | nDCG@10 nonempty | Fallbacks |
|---|---:|---:|---:|---:|---:|
| Popularity | 100 | 11 | 0.0286 | 0.2599 | 0 |
| CBF | 100 | 11 | 0.0201 | 0.1827 | 0 |
| Latest buy | 100 | 11 | 0.0277 | 0.2520 | 0 |
| Latest buy or sell | 100 | 11 | 0.0271 | 0.2464 | 0 |
| RRF (control) | 100 | 11 | 0.0355 | 0.3231 | 0 |
| Qwen strict (ablation) | 100 | 11 | 0.0355 | 0.3231 | 100 |
| Qwen fixed (main) | 100 | 11 | 0.0266 | 0.2422 | 14 |

`qwen_strict` accepted 0/100 responses (all were Markdown-fenced) and therefore
equals RRF — this reproduces Session 2. `qwen_fixed` accepted 86/100; its 14
fallbacks are 9 wrong-count and 5 out-of-pool-alias answers (the model returned
a valid JSON object but not 10 in-pool aliases). Coverage, the mean fraction of a
user's future purchases present in the 50-candidate pool over the 11 nonempty
users, is 0.682 — about two thirds, matching Session 2's diagnostic.

**LLM comparison scope.** The provided "LLM comparison" here is the project's own
Qwen2.5-1.5B reranker with RRF as its matched control (the initial candidate
order), which is the LLM already central to the team's Ranker question. The
separate instructor `far-trans-llm` ranker baseline uses a different model
(Qwen3-1.7B) and a different candidate set, so it was intentionally not added in
this homework (constraint: no additional models); it can be included in a later
session if needed.

**Result.** Fixing the response format lets Qwen's own rankings enter the
evaluation, yet Qwen (0.0266) still scores below RRF (0.0355) and below the recency
baselines on both means. The fallback values 0.026642/0.242200 equal the Session-2
post-hoc fence-removal values exactly, so this negative result reproduces.

**Ablation interpretation.** The ablation shows that the parser choice *is*
decisive for coverage (0 vs 86 accepted) but *not* for the headline conclusion:
neither strict nor robust handling lets Qwen beat RRF. The format bottleneck masked
the LLM's real (weaker) rankings in Session 2; removing it exposes, rather than
creates, the loss.

**Failure analysis.** 14/100 robust-parsed users fell back to RRF (9 wrong count,
5 out-of-pool alias). These are model-format errors, not retrieval errors: the pool
already contained ~2/3 of relevant assets. For many users Qwen changed the order
but not the set of top items; overall it re-ranked 86 users, moved relevant items
to worse positions on average, and did not change the conclusion on any of the 11
nonempty users where RRF was already strong.

**Runtime.** Generation for 100 users took 332.9 s total (mean 3.33 s, median
3.25 s per user) on a Colab T4 GPU with FP16; mean input length 3292 tokens, mean
output 82 tokens. Preprocessing (pool/prompt build) is offline and takes seconds.
Recommendation generation, not training, is what this time measures.

**Verification (personal).** I hand-computed nDCG@10 for user `870E814DB274CFA95600`
from the definition. Truth = {`GRS014003032`, `GRS191213008`}; IDCG =
1/`log2`(2)+1/`log2`(3) = 1.630930. `qwen_fixed` hits only rank 1 (DCG 1.0) →
0.613147; RRF hits ranks 1 and 8 (DCG 1.315465) → 0.806574. Both match the pipeline
to 6 decimals (`outputs/verification_ndcg.json`). I also confirmed the frozen-pool
invariants (50 candidates, RRF ⊆ pool, fallback on malformed input) and that source
hashes match Session 2.

## 5. Discussion

**Team discussion.** The team (Roman Zenin, Evgeny Evseev) fixed the Ranker
direction in Session 1; Session 2 concluded that all Qwen outputs were rejected as
fenced JSON and that "enforcing the response format" was the stated next check. In
this homework I implemented that check: a fresh inference run plus a parser ablation
on identical saved responses. The decision to keep the frozen Session-2 prompt and
pool, and to vary only the parsing layer, was joint; I ran the inference, the
evaluation and the hand-check myself.

**Meaning of the result.** A negative result is valid and expected here: on this
small teaching sample a small frozen LLM does not improve a fixed-pool ranking over
RRF. The formatting fix changed *coverage* (how many LLM rankings enter) but not
the *ranking conclusion* (RRF still wins). This isolates the response-format layer
from the model contribution, which was the point of the ablation.

**Threats.** Only 11 users have future purchases, so the nonempty mean rests on
little data. The pool already limits recall (~0.68 coverage), so any reorderer is
bounded by candidate selection, not ordering. The cloud runtime used transformers
5.22.1 while Session 2 used 4.57.6; model revision, prompt and decoding are
identical, but byte-level tokenizer drift is possible. Real asset names may activate
pretrained knowledge; no external retrieval was used.

**Next.** Before the final benchmark, repeat on the larger warm cohort and confirm
the parser-robustness result; optionally test whether a stricter JSON prompt
reduces the 14 fallbacks. No improvement claim is made.

**Repository coordination.** The team's "shared" repository is currently a member's
personal repository (`evevseev/hse-llm4rec-26-ihtfs`); I requested collaborator
access there. For now each member works locally and in their own repository; this
session's code and results live in my personal repository
(`PlastininaVA/hse-llm4rec-26-ihtfs`, commit `84090fc`) and will be merged into the
shared repository once access is granted. The README team list has been updated to
include all members.

## 6. AI Usage Disclosure

I used the Nessy CLI coding agent for data setup, pool/preprocessing reuse, the
evaluation script, the cloud inference notebook, and report drafting. Inference ran
in a Google Colab notebook prepared by the agent; the saved `responses.jsonl` was
generated by Qwen2.5-1.5B-Instruct and is preserved. The nDCG@10 hand-check and the
pool-invariant checks are independent of the pipeline. What I trusted without
re-checking: the exact byte-level equivalence of tokenizer behaviour across the two
transformers versions, and the dataset's original provenance (documented in the
release). The session export accompanying this report is the tool-native log.

## References

[1] J. Sanz-Cruzado, N. Droukas, R. McCreadie, "FAR-Trans: An Investment Dataset for Financial Asset Recommendation," Fin-RecSys, 2024. [Online]. Available: arXiv:2407.08692.
[2] Y. Hou et al., "Large Language Models are Zero-Shot Rankers for Recommender Systems," ECIR, 2024. [Online]. Available: arXiv:2305.08845.
[3] G. V. Cormack, C. L. Clarke, S. Buettcher, "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods," SIGIR, pp. 758–759, 2009.
[4] K. Bao et al., "TALLRec: An Effective and Efficient Tuning Framework to Align Large Language Model with Recommendation," RecSys, pp. 1007–1014, 2023.
[5] University of Glasgow, "FAR-Trans: An Investment Dataset for Financial Asset Recommendation," public dataset. [Online]. Available: https://researchdata.gla.ac.uk/1658/.
[6] Qwen Team, "Qwen2.5-1.5B-Instruct," model card. [Online]. Available: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct.