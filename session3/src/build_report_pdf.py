#!/usr/bin/env python3
"""Render the HW3 (Session 3) FAR-Trans report as a PDF using reportlab.

Page limit: <=5 pages excluding References, matching homework3.md. Uses the
same Arial Unicode font and layout approach as the earlier course reports.
"""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, PageBreak)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "plastinina_valentina_session3_report.pdf")

FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
pdfmetrics.registerFont(TTFont("ArialUni", FONT))

styles = getSampleStyleSheet()
TITLE = ParagraphStyle("TitleX", parent=styles["Title"], fontName="ArialUni",
                       fontSize=15, leading=19, alignment=TA_CENTER, spaceAfter=4)
SUB = ParagraphStyle("SubX", parent=styles["Normal"], fontName="ArialUni",
                     fontSize=10, leading=13, alignment=TA_CENTER,
                     textColor=colors.HexColor("#444444"), spaceAfter=14)
H1 = ParagraphStyle("H1X", parent=styles["Heading1"], fontName="ArialUni",
                    fontSize=13, leading=17, spaceBefore=11, spaceAfter=5,
                    textColor=colors.HexColor("#1a1a1a"))
H2 = ParagraphStyle("H2X", parent=styles["Heading2"], fontName="ArialUni",
                    fontSize=11, leading=15, spaceBefore=7, spaceAfter=3,
                    textColor=colors.HexColor("#2a2a2a"))
BODY = ParagraphStyle("BodyX", parent=styles["Normal"], fontName="ArialUni",
                      fontSize=9.5, leading=13.8, alignment=TA_JUSTIFY, spaceAfter=5)
BULLET = ParagraphStyle("BulletX", parent=BODY, leftIndent=13, bulletIndent=3,
                        spaceAfter=2.5)
REF = ParagraphStyle("RefX", parent=BODY, leftIndent=14, firstLineIndent=-14,
                     spaceAfter=2.5, fontSize=8.5, leading=12)


def P(t): return Paragraph(t, BODY)
def H(t): return Paragraph(t, H1)
def H2T(t): return Paragraph(t, H2)
def B(t): return Paragraph(t, BULLET, bulletText="\u2022")


def table(rows, widths):
    t = Table(rows, colWidths=widths)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "ArialUni"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#b0b0b0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
    ]))
    return t


story = []

story.append(Paragraph(
    "Does Response-Format Handling Change Qwen Reranking of a Fixed "
    "FAR-Trans Candidate Pool?", TITLE))
story.append(Paragraph(
    "<b>Valentina Aleksandrovna Plastinina</b> &nbsp;·&nbsp; Team <b>IHTFS</b> "
    "&nbsp;·&nbsp; 2026-11-27 &nbsp;·&nbsp; Project Session 3 / HW3 (Ranker track)<br/>"
    "Repository: github.com/PlastininaVA/hse-llm4rec-26-ihtfs · commit <b>84090fc</b> "
    "(branch main, session3/)", SUB))

story.append(H("Abstract"))
story.append(P(
    "I continue the team\u2019s Ranker study: does an open-weight LLM reranker "
    "improve mean nDCG@10 over reciprocal rank fusion (RRF) when both rank the "
    "same 50-candidate pool for 100 FAR-Trans users? In Session 2 every Qwen "
    "response was Markdown-fenced and rejected by a strict JSON validator, so "
    "the LLM silently used the RRF fallback and the comparison was "
    "inconclusive. This homework runs a fresh Qwen2.5-1.5B inference and "
    "compares two response-handling mechanisms on the <i>same</i> saved "
    "answers: a strict whole-text <font face='ArialUni'>json.loads</font> (the "
    "Session-2 behavior) and a robust extractor that strips the outer fence. "
    "Fixing the format lets 86/100 model rankings enter evaluation, yet Qwen "
    "(nDCG@10 0.026642) still does not beat RRF (0.035536) on this teaching "
    "sample. The negative result is reproducible \u2014 it matches the "
    "Session-2 post-hoc value exactly \u2014 and is reported as such."))

story.append(H("1. Introduction"))
story.append(P(
    "The project predicts which assets a customer will buy next, using only "
    "information available before a prediction date; the common output is a "
    "Top-10 list scored by nDCG@10 against future purchases [1]. nDCG@10 "
    "measures ranking accuracy, not profitability. A customer\u2019s most "
    "recent purchase and most frequent sector can disagree; a language model "
    "might weight these differently, but it can only reorder assets already "
    "in its candidate list."))
story.append(H2T("Research question (Ranker track; intervention = response-format handling)"))
story.append(P(
    "For the deterministic 100-user FAR-Trans teaching cohort, does "
    "Qwen2.5-1.5B-Instruct reranking \u2014 evaluated with a robust JSON "
    "extractor \u2014 improve mean nDCG@10 over the RRF control on the same "
    "frozen candidate pool, and does the choice of response parser change "
    "that conclusion?"))
story.append(H2T("Ablation (one component, same saved responses)"))
story.append(P(
    "I remove one component of the response-handling pipeline: the robust "
    "extraction. Re-parsing the <i>same</i> Qwen answers with the Session-2 "
    "strict validator isolates the contribution of the format-handling layer, "
    "holding model, prompt, candidates and initial order fixed."))
story.append(P(
    "Importance. The question asks whether a simpler, cheaper rule-based "
    "pipeline (RRF) is enough once the candidate set is fixed, and whether a "
    "formatting fix \u2014 not a model change \u2014 is what actually moves "
    "the result. A recommendation product owner deciding whether to add LLM "
    "inference needs to know both whether the LLM adds value and whether "
    "observed losses are real or an artefact of output parsing."))

story.append(H("2. Related Work"))
story.append(table([
    ["Study (authors, year, venue)", "Method", "Data & evaluation", "Limitation / connection"],
    ["Sanz-Cruzado, Droukas, McCreadie, 2024, Fin-RecSys [1]",
     "FAR-Trans; transaction, price, hybrid recommenders", "Purchase nDCG / return",
     "Six-month protocol excludes prior buys; our task allows repeats"],
    ["Hou et al., 2024, ECIR [2]", "LLM candidate reranking; prompt-bias studies",
     "MovieLens, Amazon Games", "Closest method; no financial assets, no RRF control"],
    ["Cormack, Clarke, Buettcher, 2009, SIGIR [3]", "RRF fusion of ranked lists",
     "TREC / LETOR", "Our non-LLM control; not tuned for finance"],
    ["Bao et al., 2023, RecSys [4]", "TALLRec LLM alignment",
     "Movies/books", "Requires tuning; my study is zero-shot"],
], [38 * mm, 34 * mm, 32 * mm, 42 * mm]))
story.append(Spacer(1, 4))
story.append(P(
    "Nearest prior work and gap. Hou et al. [2] showed LLM reranking is "
    "sensitive to input and candidate presentation. I did not find the same "
    "LLM-versus-RRF comparison on a recency-aware FAR-Trans pool under the "
    "course\u2019s repeat-purchase rule, in particular isolating the "
    "response-format parsing step. This is a narrow gap in the reviewed work, "
    "not a claim that no related study exists."))

story.append(H("3. Method"))
story.append(H2T("Data and split"))
story.append(P(
    "Public FAR-Trans release [5]; source-file SHA-256 hashes match Session 2 "
    "exactly (e.g. transactions.csv 358871fa\u2026). Teaching protocol: 100 "
    "warm users, cutoff 2021-06-01, 30-day future-Buy label window, repeats "
    "allowed, empty truth scored zero. 11 of 100 users have future purchases."))
story.append(H2T("Fixed candidate pool and control"))
story.append(P(
    "For each user I freeze a pool of 50 assets: top-20 by latest Buy, top-20 "
    "by CBF, top-10 by popularity, deduplicated, filled to 50 by descending "
    "RRF score with k=60 [3]. The RRF Top-10 within that pool is the non-LLM "
    "control and also the fallback for any invalid model answer. Candidates "
    "and their initial order are identical across all compared methods."))
story.append(H2T("Intervention"))
story.append(P(
    "Qwen2.5-1.5B-Instruct [6], revision 989aa79\u2026 (pinned, same as "
    "Session 2), greedy decoding, max_new_tokens=96, FP16. Each user\u2019s "
    "prompt reuses the frozen Session-2 template (prompt SHA-256 "
    "2b8db1e5\u2026): the same history, feature tokens and source ranks, with "
    "opaque per-user aliases; future labels are never in the input. Inference "
    "ran on a Colab T4 GPU (torch/transformers 5.22.1) because the corporate "
    "network blocks HuggingFace locally; the notebook reads the frozen prompts "
    "and writes one raw response per user."))
story.append(H2T("Two response-handling mechanisms (main vs ablation)"))
story.append(B("<b>qwen_fixed</b> (main): robust extractor \u2014 strips an "
               "outer Markdown fence, then the first JSON object \u2014 then "
               "validates a 10-unique-in-pool alias list."))
story.append(B("<b>qwen_strict</b> (ablation): Session-2 behavior \u2014 "
               "whole-text json.loads \u2014 then the same validation. This "
               "removes exactly the fence-handling component."))
story.append(P(
    "Both are applied to the <i>same</i> saved raw answers, so the comparison "
    "never changes the model output. Invalid answers fall back to that "
    "user\u2019s RRF Top-10 and are counted, not dropped. The candidate set "
    "and its initial order are never modified."))

story.append(H("4. Experiments"))
story.append(P(
    "Results on the same 100 users, cutoff and labels. nDCG@10 is the "
    "all-user macro mean (empty truth = 0) with the nonempty-mean and count "
    "reported separately. Full-precision values are in outputs/eval_main/"
    "metrics.json."))
story.append(table([
    ["Method", "Users", "Nonempty", "nDCG@10 all", "nDCG@10 nonempty", "Fallbacks"],
    ["Popularity", "100", "11", "0.0286", "0.2599", "0"],
    ["CBF", "100", "11", "0.0201", "0.1827", "0"],
    ["Latest buy", "100", "11", "0.0277", "0.2520", "0"],
    ["Latest buy or sell", "100", "11", "0.0271", "0.2464", "0"],
    ["RRF (control)", "100", "11", "0.0355", "0.3231", "0"],
    ["Qwen strict (ablation)", "100", "11", "0.0355", "0.3231", "100"],
    ["Qwen fixed (main)", "100", "11", "0.0266", "0.2422", "14"],
], [55 * mm, 15 * mm, 20 * mm, 20 * mm, 22 * mm, 18 * mm]))
story.append(Spacer(1, 4))
story.append(P(
    "qwen_strict accepted 0/100 responses (all were Markdown-fenced) and "
    "therefore equals RRF \u2014 this reproduces Session 2. qwen_fixed "
    "accepted 86/100; its 14 fallbacks are 9 wrong-count and 5 "
    "out-of-pool-alias answers. Coverage, the mean fraction of a user\u2019s "
    "future purchases present in the 50-candidate pool over the 11 nonempty "
    "users, is 0.682 \u2014 about two thirds, matching Session 2\u2019s "
    "diagnostic."))
story.append(P(
    "<b>LLM comparison scope.</b> The provided LLM comparison here is the "
    "project\u2019s own Qwen2.5-1.5B reranker with RRF as its matched control "
    "(the initial candidate order), the LLM central to the team\u2019s Ranker "
    "question. The separate instructor far-trans-llm ranker baseline uses a "
    "different model (Qwen3-1.7B) and a different candidate set, so it was "
    "intentionally not added in this homework (constraint: no additional "
    "models); it can be included later if needed."))
story.append(P(
    "<b>Result.</b> Fixing the response format lets Qwen\u2019s own rankings "
    "enter evaluation, yet Qwen (0.0266) still scores below RRF (0.0355) and "
    "below the recency baselines on both means. The fallback values "
    "0.026642/0.242200 equal the Session-2 post-hoc fence-removal values "
    "exactly, so this negative result reproduces."))
story.append(P(
    "<b>Ablation interpretation.</b> The parser choice is decisive for "
    "coverage (0 vs 86 accepted) but not for the headline conclusion: neither "
    "strict nor robust handling lets Qwen beat RRF. The format bottleneck "
    "masked the LLM\u2019s real (weaker) rankings in Session 2; removing it "
    "exposes, rather than creates, the loss."))
story.append(P(
    "<b>Failure analysis.</b> 14/100 robust-parsed users fell back to RRF "
    "(9 wrong count, 5 out-of-pool alias). These are model-format errors, not "
    "retrieval errors: the pool already contained ~2/3 of relevant assets. "
    "Qwen re-ranked 86 users, moved relevant items to worse positions on "
    "average, and did not change the conclusion on the 11 nonempty users where "
    "RRF was already strong."))
story.append(P(
    "<b>Runtime.</b> Generation for 100 users took 332.9 s total (mean 3.33 s "
    "per user) on a Colab T4 GPU with FP16; mean input 3292 tokens, mean "
    "output 82 tokens. Preprocessing (pool/prompt build) is offline and takes "
    "seconds."))
story.append(P(
    "<b>Verification (personal).</b> I hand-computed nDCG@10 for user "
    "870E814DB274CFA95600. Truth = {GRS014003032, GRS191213008}; IDCG = "
    "1/log2(2)+1/log2(3) = 1.630930. qwen_fixed hits only rank 1 (DCG 1.0) \u2192 "
    "0.613147; RRF hits ranks 1 and 8 (DCG 1.315465) \u2192 0.806574. Both "
    "match the pipeline to 6 decimals (outputs/verification_ndcg.json). I also "
    "confirmed the frozen-pool invariants (50 candidates, RRF \u2286 pool, "
    "fallback on malformed input) and that source hashes match Session 2."))

story.append(H("5. Discussion"))
story.append(B("<b>Team discussion.</b> The team (Roman Zenin, Evgeny Evseev) "
               "fixed the Ranker direction in Session 1; Session 2 concluded "
               "that all Qwen outputs were rejected as fenced JSON and named "
               "\u201cenforcing the response format\u201d as the next check. "
               "In this homework I implemented that check: a fresh inference "
               "run plus a parser ablation on identical saved responses. The "
               "decision to keep the frozen Session-2 prompt and pool, and "
               "vary only the parsing layer, was joint; I ran the inference, "
               "evaluation and hand-check myself."))
story.append(B("<b>Meaning of the result.</b> A negative result is valid and "
               "expected here: on this small teaching sample a small frozen "
               "LLM does not improve a fixed-pool ranking over RRF. The "
               "formatting fix changed coverage but not the ranking "
               "conclusion, which isolates the response-format layer from the "
               "model contribution."))
story.append(B("<b>Threats.</b> Only 11 users have future purchases, so the "
               "nonempty mean rests on little data. The pool already limits "
               "recall (~0.68 coverage). The cloud runtime used transformers "
               "5.22.1 while Session 2 used 4.57.6; model revision, prompt and "
               "decoding are identical, but byte-level tokenizer drift is "
               "possible. Real asset names may activate pretrained knowledge; "
               "no external retrieval was used."))
story.append(B("<b>Next.</b> Repeat on the larger warm cohort before the final "
               "benchmark and confirm the parser-robustness result; optionally "
               "test whether a stricter JSON prompt reduces the 14 fallbacks. "
               "No improvement claim is made."))
story.append(B("<b>Repository coordination.</b> The team\u2019s \u201cshared\u201d "
               "repository is currently a member\u2019s personal repository "
               "(evevseev/hse-llm4rec-26-ihtfs); I requested collaborator access "
               "there. For now each member works locally and in their own "
               "repository; this session\u2019s code and results live in my "
               "personal repository (PlastininaVA/hse-llm4rec-26-ihtfs, commit "
               "84090fc) and will be merged into the shared repository once "
               "access is granted. The README team list has been updated to "
               "include all members."))

story.append(H("6. AI Usage Disclosure"))
story.append(P(
    "I used the Nessy CLI coding agent for data setup, pool/preprocessing "
    "reuse, the evaluation script, the cloud inference notebook, and report "
    "drafting. Inference ran in a Google Colab notebook prepared by the "
    "agent; the saved responses.jsonl was generated by Qwen2.5-1.5B-Instruct "
    "and is preserved. The nDCG@10 hand-check and the pool-invariant checks "
    "are independent of the pipeline. What I trusted without re-checking: the "
    "exact byte-level equivalence of tokenizer behaviour across the two "
    "transformers versions, and the dataset\u2019s original provenance "
    "(documented in the release). The accompanying session export is the "
    "tool-native log."))

story.append(PageBreak())
story.append(H("References"))
for r in [
    "J. Sanz-Cruzado, N. Droukas, R. McCreadie, \u201cFAR-Trans: An Investment Dataset for Financial Asset Recommendation,\u201d Fin-RecSys, 2024. arXiv:2407.08692.",
    "Y. Hou et al., \u201cLarge Language Models are Zero-Shot Rankers for Recommender Systems,\u201d ECIR, 2024. arXiv:2305.08845.",
    "G. V. Cormack, C. L. Clarke, S. Buettcher, \u201cReciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods,\u201d SIGIR, pp. 758\u2013759, 2009.",
    "K. Bao et al., \u201cTALLRec: An Effective and Efficient Tuning Framework to Align Large Language Model with Recommendation,\u201d RecSys, pp. 1007\u20131014, 2023.",
    "University of Glasgow, \u201cFAR-Trans: An Investment Dataset for Financial Asset Recommendation,\u201d public dataset, researchdata.gla.ac.uk/1658/.",
    "Qwen Team, \u201cQwen2.5-1.5B-Instruct,\u201d model card, huggingface.co/Qwen/Qwen2.5-1.5B-Instruct.",
]:
    story.append(Paragraph(r, REF))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("ArialUni", 8.5)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawCentredString(A4[0] / 2.0, 11 * mm,
                             "Valentina A. Plastinina \u2014 HW3 FAR-Trans Reranking  \u00b7  page %d" % doc.page)
    canvas.restoreState()


doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                        topMargin=18 * mm, bottomMargin=18 * mm,
                        title="HW3 FAR-Trans Reranking",
                        author="Valentina Aleksandrovna Plastinina")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("PDF written:", OUT)