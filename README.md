# OCR Benchmark

OCR engines compared on six tasks: text, Markdown, tables, key/value
extraction, supplied-schema extraction and geometry. **93 single-page
documents · 39 engine configurations · one published run.** Every call, reply
and reference behind the scores is in this repository.

- [Results](#results), then [cost and latency](#cost-and-latency)
- [How it was tested](#how-it-was-tested): engines and versions, documents, scoring
- [View the results yourself](#view-the-results-yourself): terminal report and browser viewer, or the [hosted viewer](https://ilsilfverskiold.github.io/ocr-engine-evaluation/) with no setup
- [Run the benchmark](#run-the-benchmark): with the engines here, or with an engine you add

The [hosted viewer](https://ilsilfverskiold.github.io/ocr-engine-evaluation/)
shows this run in the browser, with no setup: the comparison tables and charts
with filters for tier, document type, engine type, photo/scan vs digital pages
and engine release year, and for every engine, page and leg the prompt sent,
the full provider reply, exactly what the scorer parsed, the output beside its
reference and the scorer's verdict per item.

## Results

Published run `20261201T102824Z`. Each leg is a separate task with its own
reference; there is no combined score. Tables are sorted by Overall, highest
first.

- **Overall** weights every document family equally. Easy, Medium and Hard
  are difficulty tiers.
- **Pages** counts scored pages. Failed calls get no score rather than zero;
  — also means no score.
- 22 rows are errors, kept visible and in no average: marker on 5 pages
  (a pipeline TypeError) plus 3 pages where its OCR pass returned nothing;
  gpt_6_luna_low on 4 synthetic tax forms (the provider's content filter,
  not recovered by a retry); indra_ocr on 4 rotated pages (it read them
  turned and declined to return boxes in the turned frame); opendoc on 3
  pages and surya_ocr_2 on 2 where the geometry pass returned no boxes;
  deepseek_ocr failed one schema call. Every key/value row is settled: no
  page is pending a judge ruling.
- paddleocr_ppocrv5 and mineru_pipeline run only the 17 geometry-reference
  pages by design (`doc_scope` in `engines.py`); their rows are not ranked
  against full-corpus scores.

### Text accuracy

Share of the reference's distinct words the engine returned, on the 82 pages
with reliable text references. CER/WER also count order and extra text.
[How text is scored](public_docs/scoring-design.md#text).

| Engine | Overall ↑ | Easy | Medium | Hard | Pages | CER ↓ | WER ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `claude_sonnet_4_6` | 0.9634 | 0.9664 | 0.9610 | 0.9649 | 82 | 0.1267 | 0.1799 |
| `gpt_6_luna_low` | 0.9511 | 0.9644 | 0.9463 | 0.9520 | 79 | 0.1427 | 0.2107 |
| `gemini_flash` | 0.9508 | 0.9690 | 0.9489 | 0.9474 | 82 | 0.1588 | 0.2375 |
| `extend_parse_2_5` | 0.9504 | 0.9520 | 0.9626 | 0.9378 | 82 | 0.2488 | 0.3491 |
| `textract_text` | 0.9471 | 0.9625 | 0.9513 | 0.9385 | 82 | 0.1476 | 0.2094 |
| `textract_structured` | 0.9465 | 0.9625 | 0.9513 | 0.9370 | 82 | 0.1478 | 0.2102 |
| `lighton_ocr_2` | 0.9453 | 0.9612 | 0.9485 | 0.9374 | 82 | 0.2083 | 0.2687 |
| `chandra_ocr_2` | 0.9442 | 0.9556 | 0.9255 | 0.9597 | 82 | 0.1934 | 0.2540 |
| `lighton_ocr_3_4b` | 0.9392 | 0.9617 | 0.9577 | 0.9142 | 82 | 0.1511 | 0.2058 |
| `nanonets_ocr_3` | 0.9321 | 0.9682 | 0.9497 | 0.9041 | 82 | 0.2212 | 0.2817 |
| `lighton_ocr_3_0_8b` | 0.9314 | 0.9568 | 0.9450 | 0.9106 | 82 | 0.1861 | 0.2821 |
| `google_form_parser` | 0.9256 | 0.9543 | 0.9276 | 0.9154 | 82 | 0.1995 | 0.2831 |
| `mistral_ocr_4_1` | 0.9231 | 0.9560 | 0.9554 | 0.8813 | 82 | 0.1355 | 0.2034 |
| `ovisocr2` | 0.9107 | 0.9538 | 0.9268 | 0.8823 | 82 | 0.2238 | 0.2993 |
| `paddleocr_vl_1_6` | 0.9093 | 0.9493 | 0.9084 | 0.8987 | 82 | 0.1351 | 0.2124 |
| `surya_ocr_2` | 0.9058 | 0.9510 | 0.9223 | 0.8764 | 82 | 0.1393 | 0.1937 |
| `qwen3_vl` | 0.9050 | 0.9509 | 0.8800 | 0.9170 | 82 | 0.5239 | 0.7463 |
| `ovisocr3` | 0.9025 | 0.9528 | 0.9104 | 0.8803 | 82 | 0.1637 | 0.2165 |
| `glm_ocr` | 0.9017 | 0.9450 | 0.9136 | 0.8774 | 82 | 0.1721 | 0.2465 |
| `dots_mocr` | 0.8944 | 0.9584 | 0.8753 | 0.8952 | 82 | 0.3075 | 0.5970 |
| `indra_ocr` | 0.8924 | 0.9435 | 0.8964 | 0.8739 | 82 | 0.2049 | 0.3156 |
| `teleocr` | 0.8893 | 0.9318 | 0.9069 | 0.8596 | 82 | 0.1542 | 0.2297 |
| `rapidocr` | 0.8837 | 0.9305 | 0.9016 | 0.8524 | 82 | 0.1869 | 0.2840 |
| `llamaparse` | 0.8814 | 0.9474 | 0.8724 | 0.8716 | 82 | 0.1754 | 0.2757 |
| `mineru_4_standard` | 0.8702 | 0.9427 | 0.8487 | 0.8710 | 82 | 0.2577 | 0.3212 |
| `apple_vision` | 0.8697 | 0.9354 | 0.9152 | 0.8054 | 82 | 0.3976 | 0.5249 |
| `docling` | 0.8643 | 0.9112 | 0.8919 | 0.8234 | 82 | 0.2989 | 0.4184 |
| `mineru` | 0.8591 | 0.9130 | 0.8857 | 0.8171 | 82 | 0.2094 | 0.2813 |
| `marker` | 0.8563 | 0.8868 | 0.8673 | 0.8365 | 82 | 0.2490 | 0.3260 |
| `paddleocr_vl` | 0.8560 | 0.9386 | 0.8175 | 0.8710 | 82 | 0.2456 | 0.2569 |
| `deepseek_ocr_2` | 0.8408 | 0.9269 | 0.8037 | 0.8533 | 82 | 0.9679 | 1.3183 |
| `mineru_pipeline` | 0.8295 | 0.8348 | — | 0.8269 | 17 | 0.2563 | 0.3627 |
| `nuextract3` | 0.8276 | 0.9545 | 0.8336 | 0.7854 | 82 | 0.8287 | 0.2823 |
| `deepseek_ocr` | 0.8269 | 0.8938 | 0.7956 | 0.8392 | 82 | 0.2485 | 0.3485 |
| `ocria_nano_1` | 0.8255 | 0.8960 | 0.8469 | 0.7838 | 82 | 0.2021 | 0.3328 |
| `tesseract` | 0.7391 | 0.8682 | 0.7539 | 0.6874 | 82 | 0.3532 | 0.5126 |
| `opendoc` | 0.6802 | 0.7618 | 0.5802 | 0.7569 | 82 | 0.3218 | 0.4219 |

### Judged text (estimate)

The 11 hard pages without reliable text references: a model checks each output
against a cached checklist built from the page image. This is an estimate, not
a leg, and is not combined with text accuracy.

| Engine | Overall ↑ | Pages |
| --- | --- | --- |
| `gemini_flash` | 0.8691 | 11 |
| `mistral_ocr_4_1` | 0.8421 | 11 |
| `claude_sonnet_4_6` | 0.8272 | 11 |
| `textract_text` | 0.7878 | 11 |
| `textract_structured` | 0.7799 | 11 |
| `chandra_ocr_2` | 0.7744 | 11 |
| `extend_parse_2_5` | 0.7644 | 11 |
| `dots_mocr` | 0.7068 | 11 |
| `lighton_ocr_3_4b` | 0.6729 | 11 |
| `lighton_ocr_2` | 0.6454 | 11 |
| `google_form_parser` | 0.6391 | 11 |
| `mineru` | 0.6281 | 11 |
| `nanonets_ocr_3` | 0.6275 | 11 |
| `llamaparse` | 0.6253 | 11 |
| `teleocr` | 0.6090 | 11 |
| `mineru_4_standard` | 0.6087 | 11 |
| `lighton_ocr_3_0_8b` | 0.6084 | 11 |
| `indra_ocr` | 0.5885 | 11 |
| `nuextract3` | 0.5790 | 11 |
| `ovisocr3` | 0.5686 | 11 |
| `paddleocr_vl_1_6` | 0.5534 | 11 |
| `gpt_6_luna_low` | 0.5534 | 11 |
| `surya_ocr_2` | 0.5426 | 11 |
| `rapidocr` | 0.5413 | 11 |
| `ovisocr2` | 0.5359 | 11 |
| `paddleocr_vl` | 0.5245 | 11 |
| `docling` | 0.5151 | 11 |
| `ocria_nano_1` | 0.4697 | 11 |
| `apple_vision` | 0.4465 | 11 |
| `deepseek_ocr_2` | 0.4016 | 11 |
| `tesseract` | 0.2853 | 11 |
| `opendoc` | 0.2485 | 11 |

### Markdown structure

Correct structural elements, with half credit for partial matches; bold text
is not a heading. One cached, model-written checklist per page is shared by
all engines, and the answers are scored by code.
[How Markdown is scored](public_docs/scoring-design.md#markdown).

| Engine | Overall ↑ | Easy | Medium | Hard | Pages | CER ↓ | WER ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `claude_sonnet_4_6` | 0.8221 | 0.8854 | 0.7909 | 0.8336 | 92 | 0.1301 | 0.1911 |
| `lighton_ocr_3_4b` | 0.8019 | 0.9485 | 0.7692 | 0.7939 | 92 | 0.1511 | 0.2058 |
| `lighton_ocr_2` | 0.8001 | 0.8659 | 0.7712 | 0.8090 | 92 | 0.2083 | 0.2687 |
| `lighton_ocr_3_0_8b` | 0.7898 | 0.9223 | 0.7487 | 0.7927 | 92 | 0.1861 | 0.2821 |
| `chandra_ocr_2` | 0.7777 | 0.8308 | 0.7065 | 0.8267 | 92 | 0.1934 | 0.2540 |
| `gemini_flash` | 0.7724 | 0.8601 | 0.7309 | 0.7868 | 92 | 0.1915 | 0.2651 |
| `extend_parse_2_5` | 0.7695 | 0.8685 | 0.7367 | 0.7735 | 92 | 0.2488 | 0.3491 |
| `mistral_ocr_4_1` | 0.7634 | 0.8313 | 0.6746 | 0.8242 | 92 | 0.1355 | 0.2034 |
| `gpt_6_luna_low` | 0.7613 | 0.9307 | 0.7189 | 0.7561 | 91 | 0.1932 | 0.2952 |
| `qwen3_vl` | 0.7470 | 0.8913 | 0.7524 | 0.7063 | 92 | 0.2244 | 0.2927 |
| `surya_ocr_2` | 0.7307 | 0.8279 | 0.7351 | 0.7026 | 92 | 0.1393 | 0.1937 |
| `nanonets_ocr_3` | 0.7251 | 0.8295 | 0.6734 | 0.7442 | 92 | 0.2212 | 0.2817 |
| `nuextract3` | 0.7144 | 0.8231 | 0.6517 | 0.7421 | 92 | 0.8287 | 0.2823 |
| `teleocr` | 0.7114 | 0.8590 | 0.6356 | 0.7409 | 92 | 0.1587 | 0.2349 |
| `paddleocr_vl_1_6` | 0.7101 | 0.8769 | 0.6407 | 0.7292 | 92 | 0.1312 | 0.1967 |
| `ovisocr2` | 0.7034 | 0.8594 | 0.6324 | 0.7265 | 92 | 0.2238 | 0.2993 |
| `ovisocr3` | 0.6979 | 0.7937 | 0.6430 | 0.7220 | 92 | 0.1637 | 0.2165 |
| `llamaparse` | 0.6911 | 0.8441 | 0.6663 | 0.6747 | 92 | 0.1855 | 0.2826 |
| `mineru` | 0.6897 | 0.8225 | 0.6543 | 0.6875 | 92 | 0.2098 | 0.2819 |
| `docling` | 0.6869 | 0.8434 | 0.6472 | 0.6826 | 92 | 0.2988 | 0.4179 |
| `mineru_4_standard` | 0.6760 | 0.8424 | 0.5705 | 0.7266 | 92 | 0.2577 | 0.3212 |
| `indra_ocr` | 0.6736 | 0.8593 | 0.6382 | 0.6580 | 92 | 0.1782 | 0.2867 |
| `dots_mocr` | 0.6653 | 0.8090 | 0.5567 | 0.7243 | 92 | 0.3075 | 0.5970 |
| `deepseek_ocr` | 0.6447 | 0.8368 | 0.5719 | 0.6604 | 92 | 0.3085 | 0.4169 |
| `marker` | 0.6398 | 0.7972 | 0.5581 | 0.6718 | 92 | 0.2490 | 0.3260 |
| `deepseek_ocr_2` | 0.6391 | 0.8726 | 0.5636 | 0.6467 | 92 | 0.2028 | 0.2935 |
| `paddleocr_vl` | 0.6380 | 0.8032 | 0.5562 | 0.6683 | 92 | 0.2456 | 0.2569 |
| `mineru_pipeline` | 0.6044 | 0.6512 | — | 0.5810 | 17 | 0.2607 | 0.3689 |
| `ocria_nano_1` | 0.5446 | 0.7157 | 0.5304 | 0.5142 | 92 | 0.2442 | 0.3724 |
| `opendoc` | 0.5291 | 0.6662 | 0.4448 | 0.5685 | 92 | 0.3228 | 0.4233 |
| `glm_ocr` | 0.5138 | 0.3788 | 0.4608 | 0.5939 | 92 | 0.3147 | 0.3682 |

### Tables

Credit per reference cell; row and column associations matter, and partial
text earns partial credit. **Numbers**: share of numeric reference cells
returned correct in place. **Invented**: share of returned numbers printed
nowhere on the page. **Strict F1**: exact cell match.
[How tables are scored](public_docs/scoring-design.md#tables).

| Engine | Overall ↑ | Easy | Medium | Hard | Pages | Numbers ↑ | Invented ↓ | Strict F1 ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `nanonets_ocr_3` | 0.9542 | 0.9857 | 0.9416 | 0.9606 | 42 | 0.9548 | 0.0006 | 0.6775 |
| `gpt_6_luna_low` | 0.9353 | 0.9059 | 0.9290 | 0.9837 | 42 | 0.9073 | 0.0170 | 0.7662 |
| `gemini_flash` | 0.9280 | 0.9503 | 0.9174 | 0.9375 | 42 | 0.9047 | 0.0002 | 0.7537 |
| `claude_sonnet_4_6` | 0.9172 | 0.9539 | 0.8944 | 0.9487 | 42 | 0.9117 | 0.0054 | 0.7296 |
| `textract_structured` | 0.9116 | 0.8960 | 0.9473 | 0.8200 | 42 | 0.8915 | 0.0010 | 0.5727 |
| `extend_parse_2_5` | 0.8694 | 0.9404 | 0.8472 | 0.8649 | 42 | 0.8443 | 0.0014 | 0.6576 |
| `chandra_ocr_2` | 0.8576 | 0.9594 | 0.8212 | 0.8649 | 42 | 0.8336 | 0.0079 | 0.6860 |
| `paddleocr_vl_1_6` | 0.8410 | 0.7077 | 0.8536 | 0.9365 | 42 | 0.7910 | 0.0090 | 0.6254 |
| `lighton_ocr_2` | 0.8322 | 0.8566 | 0.8277 | 0.8216 | 42 | 0.7700 | 0.0057 | 0.6597 |
| `mineru_4_standard` | 0.8210 | 0.8437 | 0.7728 | 0.9428 | 42 | 0.8050 | 0.0052 | 0.5920 |
| `ovisocr3` | 0.8182 | 0.8673 | 0.8259 | 0.7461 | 42 | 0.7700 | 0.0037 | 0.6721 |
| `lighton_ocr_3_4b` | 0.8178 | 0.8200 | 0.8035 | 0.8584 | 42 | 0.7565 | 0.0112 | 0.5974 |
| `dots_mocr` | 0.8139 | 0.8956 | 0.7861 | 0.8156 | 42 | 0.7744 | 0.0082 | 0.7170 |
| `qwen3_vl` | 0.8079 | 0.7998 | 0.8357 | 0.7324 | 42 | 0.7612 | 0.0082 | 0.6250 |
| `lighton_ocr_3_0_8b` | 0.8014 | 0.8569 | 0.7693 | 0.8420 | 42 | 0.7395 | 0.0037 | 0.6036 |
| `mistral_ocr_4_1` | 0.7696 | 0.7644 | 0.7054 | 0.9674 | 42 | 0.7229 | 0.0063 | 0.5779 |
| `paddleocr_vl` | 0.7495 | 0.7110 | 0.7225 | 0.8692 | 42 | 0.7146 | 0.0245 | 0.6047 |
| `nuextract3` | 0.7462 | 0.9342 | 0.6340 | 0.8951 | 42 | 0.6883 | 0.0414 | 0.5849 |
| `ovisocr2` | 0.7454 | 0.8412 | 0.6971 | 0.7946 | 42 | 0.6968 | 0.0036 | 0.5389 |
| `surya_ocr_2` | 0.7425 | 0.8937 | 0.7092 | 0.6910 | 42 | 0.6774 | 0.0062 | 0.5826 |
| `teleocr` | 0.7233 | 0.6839 | 0.6744 | 0.9096 | 42 | 0.6642 | 0.0101 | 0.5440 |
| `llamaparse` | 0.7003 | 0.8225 | 0.7071 | 0.5579 | 42 | 0.6362 | 0.0262 | 0.5510 |
| `glm_ocr` | 0.6927 | 0.6643 | 0.6563 | 0.8306 | 42 | 0.6768 | 0.0000 | 0.5493 |
| `indra_ocr` | 0.6720 | 0.6465 | 0.6880 | 0.6493 | 42 | 0.5149 | 0.0210 | 0.4716 |
| `mineru` | 0.6715 | 0.6107 | 0.6541 | 0.7845 | 42 | 0.6006 | 0.0048 | 0.5316 |
| `deepseek_ocr_2` | 0.6559 | 0.7307 | 0.6168 | 0.6984 | 42 | 0.5641 | 0.0543 | 0.5226 |
| `deepseek_ocr` | 0.6488 | 0.7749 | 0.5962 | 0.6807 | 42 | 0.6092 | 0.1209 | 0.4883 |
| `docling` | 0.5944 | 0.5679 | 0.5922 | 0.6278 | 42 | 0.5790 | 0.0152 | 0.4975 |
| `marker` | 0.5919 | 0.5672 | 0.5451 | 0.7572 | 42 | 0.4598 | 0.0406 | 0.3660 |
| `opendoc` | 0.5512 | 0.6305 | 0.4975 | 0.6332 | 42 | 0.5046 | 0.0128 | 0.4759 |
| `google_form_parser` | 0.5305 | 0.5270 | 0.4898 | 0.6560 | 42 | 0.3875 | 0.0016 | 0.4038 |
| `ocria_nano_1` | 0.3884 | 0.0751 | 0.4391 | 0.5494 | 42 | 0.3305 | 0.0393 | 0.2364 |
| `mineru_pipeline` | 0.3811 | 0.1258 | — | 0.5088 | 13 | 0.3045 | 0.0303 | 0.3310 |

### Key/value extraction

Correct values under the page's printed labels. Exact matches are settled by
code; ambiguous wording or split values go to a judge whose cached rulings are
reused. Engines that return form fields or tables (Textract, Google, Extend,
Azure-class APIs) compete through them: every table cell is offered as a
row-label × column-header pair, under one shared rule.
[How key/value is scored](public_docs/scoring-design.md#keyvalue).

| Engine | Overall ↑ | Easy | Medium | Hard | Pages |
| --- | --- | --- | --- | --- | --- |
| `nanonets_ocr_3` | 0.8983 | 0.9583 | 0.8727 | 0.9131 | 65 |
| `claude_sonnet_4_6` | 0.7941 | 0.7848 | 0.8138 | 0.7642 | 65 |
| `textract_structured` | 0.7887 | 0.8474 | 0.7960 | 0.7464 | 65 |
| `gpt_6_luna_low` | 0.7407 | 0.6750 | 0.7577 | 0.7437 | 65 |
| `extend_parse_2_5` | 0.6627 | 0.7735 | 0.6449 | 0.6384 | 65 |
| `qwen3_vl` | 0.6289 | 0.6253 | 0.5621 | 0.7477 | 65 |
| `mistral_ocr_4_1` | 0.6235 | 0.7956 | 0.5775 | 0.6181 | 65 |
| `google_form_parser` | 0.6220 | 0.7510 | 0.6399 | 0.5260 | 65 |
| `gemini_flash` | 0.5309 | 0.4639 | 0.4636 | 0.6822 | 65 |
| `glm_ocr` | 0.2432 | 0.2237 | 0.1570 | 0.4037 | 65 |
| `lighton_ocr_3_4b` | 0.2004 | 0.1386 | 0.1013 | 0.4047 | 65 |
| `chandra_ocr_2` | 0.1163 | 0.0022 | 0.0922 | 0.2156 | 65 |
| `lighton_ocr_3_0_8b` | 0.1050 | 0.0046 | 0.1142 | 0.1390 | 65 |
| `deepseek_ocr_2` | 0.0960 | 0.0660 | 0.0360 | 0.2159 | 65 |
| `deepseek_ocr` | 0.0763 | 0.2097 | 0.0503 | 0.0551 | 65 |
| `dots_mocr` | 0.0653 | 0.0000 | 0.0743 | 0.0822 | 65 |
| `ovisocr3` | 0.0434 | 0.0625 | 0.0516 | 0.0197 | 65 |
| `ovisocr2` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 65 |
| `surya_ocr_2` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 65 |

### Supplied-schema extraction

Correct values under the exact requested keys, with a penalty for extra or
duplicate keys. Every engine gets the same 3,316 fields across 65 pages.
[How schema is scored](public_docs/scoring-design.md#schema).

| Engine | Overall ↑ | Easy | Medium | Hard | Pages | Errors |
| --- | --- | --- | --- | --- | --- | --- |
| `nanonets_ocr_3` | 0.9669 | 0.9909 | 0.9566 | 0.9731 | 65 | 0 |
| `gemini_flash` | 0.9668 | 0.9843 | 0.9490 | 0.9892 | 65 | 0 |
| `claude_sonnet_4_6` | 0.9585 | 0.9858 | 0.9409 | 0.9758 | 65 | 0 |
| `gpt_6_luna_low` | 0.9507 | 0.9786 | 0.9238 | 0.9837 | 65 | 0 |
| `llamaparse` | 0.8966 | 0.9242 | 0.9162 | 0.8485 | 65 | 0 |
| `lighton_ocr_3_4b` | 0.8804 | 0.9456 | 0.8674 | 0.8707 | 65 | 0 |
| `extend_parse_2_5` | 0.8658 | 0.9714 | 0.8239 | 0.8864 | 65 | 0 |
| `qwen3_vl` | 0.8621 | 0.9140 | 0.8331 | 0.8868 | 65 | 0 |
| `mistral_ocr_4_1` | 0.8454 | 0.9576 | 0.8125 | 0.8468 | 65 | 0 |
| `ovisocr3` | 0.8437 | 0.8998 | 0.8090 | 0.8765 | 65 | 0 |
| `nuextract3` | 0.8064 | 0.9411 | 0.7439 | 0.8482 | 65 | 0 |
| `dots_mocr` | 0.7740 | 0.8973 | 0.7333 | 0.7836 | 65 | 0 |
| `lighton_ocr_3_0_8b` | 0.7696 | 0.8929 | 0.7245 | 0.7868 | 65 | 0 |
| `chandra_ocr_2` | 0.7638 | 0.8467 | 0.7949 | 0.6677 | 65 | 0 |
| `glm_ocr` | 0.6667 | 0.7883 | 0.6347 | 0.6619 | 65 | 0 |
| `surya_ocr_2` | 0.3238 | 0.5624 | 0.3026 | 0.2414 | 65 | 0 |
| `ovisocr2` | 0.2133 | 0.3386 | 0.1569 | 0.2495 | 65 | 0 |
| `deepseek_ocr` | 0.1662 | 0.3087 | 0.1394 | 0.1417 | 64 | 1 |
| `deepseek_ocr_2` | 0.1546 | 0.2792 | 0.1154 | 0.1610 | 65 | 0 |

### Geometry

**Word**: share of reference words, or lines on receipts, located with
matching text where each box contains the other's centre. **Line**: the same
after merging both sides into visual lines, the fair number for engines that
return one box per line. **Block cov**: for engines that return layout blocks,
share of reference words inside a block that contains their text; the bracket
is the median words per box. F1 penalizes extra boxes.
[How geometry is scored](public_docs/scoring-design.md#geometry).

| Engine | Word ↑ | Line ↑ | Block cov (words/box) | Easy | Medium | Hard | Pages | F1 ↑ | CER ↓ | WER ↓ | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `google_form_parser` | 0.9674 | 0.9943 | — | 0.9968 | — | 0.9527 | 17 | 0.8908 | 0.0718 | 0.4717 | 0 |
| `textract_text` | 0.9476 | 0.9895 | — | 0.9936 | — | 0.9246 | 17 | 0.9369 | 0.0388 | 0.1358 | 0 |
| `textract_structured` | 0.9474 | 0.9895 | — | 0.9936 | — | 0.9243 | 17 | 0.9370 | 0.0387 | 0.1355 | 0 |
| `rapidocr` | 0.9176 | 0.9686 | — | 0.9531 | — | 0.8999 | 17 | 0.9083 | 0.0549 | 0.1782 | 0 |
| `ocria_nano_1` | 0.9099 | 0.9587 | — | 0.9392 | — | 0.8952 | 17 | 0.9180 | 0.0608 | 0.2056 | 0 |
| `indra_ocr` | 0.8808 | 0.9741 | — | 0.9497 | — | 0.8463 | 17 | 0.8601 | 0.0607 | 0.2075 | 4 |
| `apple_vision` | 0.8732 | 0.8734 | — | 0.9564 | — | 0.8316 | 17 | 0.8843 | 0.1498 | 0.4027 | 0 |
| `paddleocr_ppocrv5` | 0.8507 | 0.9962 | — | 0.9601 | — | 0.7959 | 17 | 0.7776 | 0.1046 | 0.7023 | 0 |
| `llamaparse_granular` | 0.8479 | 0.8404 | — | 0.8460 | — | 0.8488 | 17 | 0.8643 | 0.1989 | 0.2895 | 0 |
| `tesseract` | 0.7956 | 0.7984 | — | 0.8286 | — | 0.7791 | 17 | 0.8166 | 0.1671 | 0.3582 | 0 |
| `gpt_6_luna_low` | 0.6761 | 0.8670 | — | 0.9350 | — | 0.5467 | 17 | 0.6660 | 0.0624 | 0.1630 | 0 |
| `gemini_flash` | 0.5884 | 0.8180 | — | 0.9020 | — | 0.4315 | 17 | 0.5944 | 0.1534 | 0.2532 | 0 |
| `paddleocr_vl_1_6` | 0.4821 | 0.9593 | — | 0.9263 | — | 0.2601 | 17 | 0.5308 | 0.0722 | 0.1656 | 0 |
| `marker` | 0.2770 | 0.4162 | — | 0.5341 | — | 0.0198 | 9 | 0.3194 | 0.5563 | 0.6088 | 8 |
| `docling` | 0.2327 | 0.4257 | 0.9526 (2) | 0.6326 | — | 0.0327 | 17 | 0.2676 | 0.0756 | 0.2158 | 0 |
| `teleocr` | 0.1928 | 0.4411 | 0.9810 (4) | 0.5358 | — | 0.0214 | 17 | 0.2306 | 0.0611 | 0.1612 | 0 |
| `claude_sonnet_4_6` | 0.1525 | 0.1932 | — | 0.0081 | — | 0.2248 | 17 | 0.1503 | 0.1186 | 0.2064 | 0 |
| `mineru_pipeline` | 0.1132 | 0.4456 | — | 0.3059 | — | 0.0169 | 17 | 0.1449 | 0.2083 | 0.3166 | 0 |
| `mineru` | 0.1128 | 0.3971 | 0.9700 (4) | 0.3078 | — | 0.0153 | 17 | 0.1468 | 0.1540 | 0.2896 | 0 |
| `deepseek_ocr` | 0.0806 | 0.3210 | 0.9348 (8) | 0.2262 | — | 0.0077 | 17 | 0.1152 | 0.0944 | 0.1784 | 0 |
| `chandra_ocr_2` | 0.0716 | 0.2561 | 0.9924 (5) | 0.1880 | — | 0.0135 | 17 | 0.1054 | 0.0669 | 0.1656 | 0 |
| `surya_ocr_2` | 0.0635 | 0.2102 | 0.9769 (7) | 0.1790 | — | 0.0057 | 17 | 0.0970 | 0.0831 | 0.1893 | 2 |
| `dots_mocr` | 0.0606 | 0.1934 | 0.9910 (5) | 0.1573 | — | 0.0122 | 17 | 0.0948 | 0.0715 | 0.1680 | 0 |
| `paddleocr_vl` | 0.0564 | 0.2677 | 0.9447 (6) | 0.1388 | — | 0.0152 | 17 | 0.0820 | 0.0908 | 0.1934 | 0 |
| `llamaparse` | 0.0511 | 0.1680 | 0.9190 (4) | 0.1301 | — | 0.0116 | 17 | 0.0788 | 0.4918 | 0.6101 | 0 |
| `mineru_4_standard` | 0.0493 | 0.2486 | 0.9759 (6) | 0.1196 | — | 0.0141 | 17 | 0.0761 | 0.0725 | 0.1749 | 0 |
| `opendoc` | 0.0469 | 0.2348 | 0.8723 (5) | 0.1175 | — | 0.0116 | 17 | 0.0728 | 0.2209 | 0.3485 | 3 |
| `deepseek_ocr_2` | 0.0442 | 0.2185 | 0.9317 (8) | 0.1140 | — | 0.0092 | 17 | 0.0703 | 0.1101 | 0.1980 | 0 |
| `lighton_ocr_3_0_8b` | 0.0384 | 0.2165 | 0.9641 (9) | 0.0852 | — | 0.0149 | 17 | 0.0619 | 0.9417 | 0.9103 | 0 |
| `lighton_ocr_3_4b` | 0.0275 | 0.2018 | 0.9676 (6) | 0.0470 | — | 0.0177 | 17 | 0.0459 | 0.9869 | 0.9417 | 0 |
| `qwen3_vl` | 0.0053 | 0.0395 | — | 0.0106 | — | 0.0027 | 17 | 0.0061 | 0.3253 | 0.4320 | 0 |

Engines showing Block cov return layout blocks rather than word boxes; read
that column for them. `llamaparse_granular` is LlamaParse's word and line box
option, measured as its own configuration.

## Cost and latency

Per-page figures from the recorded calls of the published run: list rates for
hosted APIs, measured GPU seconds at Modal's rates for self-hosted models
(container startup and idle time not included; one warm container, batched —
a throughput basis, not request latency). Local CPU engines are unpriced.
[Pricing sources and assumptions](public_docs/engines-and-pricing.md#pricing-audit).

### Cost — lowest first

| Engine | USD/page | 1,000 pages | 100,000 pages | 1 million pages |
| --- | --- | --- | --- | --- |
| `indra_ocr` | $0.000037 | $0.04 | $3.69 | $36.86 |
| `ocria_nano_1` | $0.000048 | $0.05 | $4.76 | $47.60 |
| `rapidocr` | $0.000140 | $0.14 | $14.03 | $140.26 |
| `deepseek_ocr` | $0.000208 | $0.21 | $20.78 | $207.78 |
| `lighton_ocr_3_0_8b` | $0.000351 | $0.35 | $35.10 | $351.01 |
| `mineru_4_standard` | $0.000368 | $0.37 | $36.84 | $368.44 |
| `paddleocr_vl_1_6` | $0.000440 | $0.44 | $44.05 | $440.49 |
| `deepseek_ocr_2` | $0.000451 | $0.45 | $45.07 | $450.67 |
| `glm_ocr` | $0.000493 | $0.49 | $49.28 | $492.85 |
| `mineru` | $0.000502 | $0.50 | $50.17 | $501.65 |
| `ovisocr2` | $0.000513 | $0.51 | $51.27 | $512.69 |
| `lighton_ocr_2` | $0.000522 | $0.52 | $52.20 | $522.01 |
| `paddleocr_vl` | $0.000541 | $0.54 | $54.09 | $540.89 |
| `mineru_pipeline` | $0.000542 | $0.54 | $54.23 | $542.30 |
| `ovisocr3` | $0.000559 | $0.56 | $55.86 | $558.58 |
| `paddleocr_ppocrv5` | $0.000827 | $0.83 | $82.71 | $827.08 |
| `lighton_ocr_3_4b` | $0.000881 | $0.88 | $88.09 | $880.95 |
| `gpt_6_luna_low` | $0.000924 | $0.92 | $92.36 | $923.61 |
| `marker` | $0.001174 | $1.17 | $117.37 | $1,173.69 |
| `gemini_flash` | $0.001288 | $1.29 | $128.84 | $1,288.39 |
| `opendoc` | $0.001302 | $1.30 | $130.24 | $1,302.44 |
| `qwen3_vl` | $0.001353 | $1.35 | $135.25 | $1,352.52 |
| `teleocr` | $0.001387 | $1.39 | $138.70 | $1,387.03 |
| `textract_text` | $0.001500 | $1.50 | $150.00 | $1,500.00 |
| `nuextract3` | $0.001621 | $1.62 | $162.13 | $1,621.25 |
| `surya_ocr_2` | $0.001717 | $1.72 | $171.67 | $1,716.70 |
| `dots_mocr` | $0.002903 | $2.90 | $290.34 | $2,903.42 |
| `llamaparse` | $0.003750 | $3.75 | $375.00 | $3,750.00 |
| `llamaparse_granular` | $0.003750 | $3.75 | $375.00 | $3,750.00 |
| `mistral_ocr_4_1` | $0.004000 | $4.00 | $400.00 | $4,000.00 |
| `chandra_ocr_2` | $0.004397 | $4.40 | $439.75 | $4,397.50 |
| `nanonets_ocr_3` | $0.010000 | $10.00 | $1,000.00 | $10,000.00 |
| `extend_parse_2_5` | $0.010000 | $10.00 | $1,000.00 | $10,000.00 |
| `claude_sonnet_4_6` | $0.015156 | $15.16 | $1,515.56 | $15,155.61 |
| `google_form_parser` | $0.030000 | $30.00 | $3,000.00 | $30,000.00 |
| `textract_structured` | $0.065000 | $65.00 | $6,500.00 | $65,000.00 |
| `tesseract` | Unpriced (local) | — | — | — |
| `apple_vision` | Unpriced (local) | — | — | — |
| `docling` | Unpriced (local) | — | — | — |

### Latency — fastest first

The volume columns run one page at a time: sequential calls, or one warm GPU
container at its measured throughput. The parallel column runs as many pages
at once as each provider's default limits allow a standard paid account, with
no increase requested; estimates are marked. Modal engines are capped by the
Starter plan's 10 concurrent GPUs. † on a time: the engine's primary pass ran
inside a batch that also ran other passes, so its per-page share includes
their generation time.
[Limits, sources and caveats](public_docs/engines-and-pricing.md#scaling-latency-in-parallel).

| Engine | Per page | 1,000 pages | 100,000 pages | 1 million pages | Parallel limit | 1 million pages in parallel |
| --- | --- | --- | --- | --- | --- | --- |
| `deepseek_ocr` | 0.30 sec | 4 min | 8 hr 19 min | 3 days 11 hr | 10 GPUs at once | 8 hr 19 min |
| `indra_ocr` | 0.53 sec | 8 min | 14 hr 35 min | 6 days 1 hr | 10 GPUs at once | 14 hr 35 min |
| `ocria_nano_1` | 0.68 sec | 11 min | 18 hr 50 min | 7 days 20 hr | 10 GPUs at once | 18 hr 50 min |
| `mineru` | 0.72 sec | 12 min | 20 hr 4 min | 8 days 8 hr | 10 GPUs at once | 20 hr 4 min |
| `paddleocr_vl` | 0.78 sec | 12 min | 21 hr 38 min | 9 days 0 hr | 10 GPUs at once | 21 hr 38 min |
| `apple_vision` | 1.01 sec | 16 min | 1 day 4 hr | 11 days 17 hr | Local: your CPU cores | — |
| `lighton_ocr_3_0_8b` | 1.15 sec | 19 min | 1 day 7 hr | 13 days 6 hr | 10 GPUs at once | 1 day 7 hr |
| `mineru_4_standard` | 1.20 sec | 20 min | 1 day 9 hr | 13 days 22 hr | 10 GPUs at once | 1 day 9 hr |
| `lighton_ocr_3_4b` | 1.27 sec | 21 min | 1 day 11 hr | 14 days 16 hr | 10 GPUs at once | 1 day 11 hr |
| `paddleocr_vl_1_6` | 1.44 sec | 24 min | 1 day 15 hr | 16 days 15 hr | 10 GPUs at once | 1 day 15 hr |
| `deepseek_ocr_2` | 1.47 sec | 24 min | 1 day 16 hr | 17 days 1 hr | 10 GPUs at once | 1 day 16 hr |
| `glm_ocr` | 1.61 sec | 26 min | 1 day 20 hr | 18 days 15 hr | 10 GPUs at once | 1 day 20 hr |
| `ovisocr2` | 1.68 sec | 27 min | 1 day 22 hr | 19 days 9 hr | 10 GPUs at once | 1 day 22 hr |
| `marker` | 1.69 sec | 28 min | 1 day 22 hr | 19 days 13 hr | 10 GPUs at once | 1 day 22 hr |
| `lighton_ocr_2` | 1.71 sec | 28 min | 1 day 23 hr | 19 days 17 hr | 10 GPUs at once | 1 day 23 hr |
| `ovisocr3` | 1.83 sec | 30 min | 2 days 2 hr | 21 days 3 hr | 10 GPUs at once | 2 days 2 hr |
| `qwen3_vl` | 1.95 sec | 32 min | 2 days 6 hr | 22 days 13 hr | 10 GPUs at once | 2 days 6 hr |
| `rapidocr` | 2.00 sec | 33 min | 2 days 7 hr | 23 days 3 hr | 10 GPUs at once | 2 days 7 hr |
| `tesseract` | 2.26 sec | 37 min | 2 days 14 hr | 26 days 3 hr | Local: your CPU cores | — |
| `paddleocr_ppocrv5` | 2.70 sec | 45 min | 3 days 3 hr | 31 days 6 hr | 10 GPUs at once | 3 days 3 hr |
| `nuextract3` | 2.99 sec | 49 min | 3 days 11 hr | 34 days 14 hr | 10 GPUs at once | 3 days 11 hr |
| `mineru_pipeline` | 3.31 sec | 55 min | 3 days 19 hr | 38 days 6 hr | 10 GPUs at once | 3 days 19 hr |
| `mistral_ocr_4_1` | 3.89 sec | 1 hr 4 min | 4 days 11 hr | 44 days 23 hr | 1 requests/s, about 3 at once (estimate) | 11 days 13 hr |
| `gemini_flash` | 4.07 sec | 1 hr 7 min | 4 days 17 hr | 47 days 2 hr | 4000 requests/min, about 271 at once (estimate) | 6 days 16 hr |
| `textract_text` | 4.50 sec | 1 hr 15 min | 5 days 5 hr | 52 days 3 hr | 25 requests/s, about 112 at once | 11 hr 6 min |
| `teleocr` | 4.53 sec | 1 hr 15 min | 5 days 5 hr | 52 days 11 hr | 10 GPUs at once | 5 days 5 hr |
| `surya_ocr_2` | 5.61 sec | 1 hr 33 min | 6 days 11 hr | 64 days 22 hr | 10 GPUs at once | 6 days 11 hr |
| `extend_parse_2_5` | 5.65 sec | 1 hr 34 min | 6 days 12 hr | 65 days 8 hr | 80 requests/min, about 7 at once | 8 days 16 hr |
| `chandra_ocr_2` | 6.34 sec | 1 hr 45 min | 7 days 8 hr | 73 days 8 hr | 10 GPUs at once | 7 days 8 hr |
| `textract_structured` | 6.86 sec | 1 hr 54 min | 7 days 22 hr | 79 days 9 hr | 10 requests/s, about 68 at once | 1 day 3 hr |
| `google_form_parser` | 8.07 sec | 2 hr 14 min | 9 days 8 hr | 93 days 10 hr | 120 requests/min, about 16 at once (estimate) | 5 days 18 hr |
| `llamaparse_granular` | 8.59 sec | 2 hr 23 min | 9 days 22 hr | 99 days 9 hr | 5 jobs at once | 19 days 21 hr |
| `gpt_6_luna_low` | 8.72 sec | 2 hr 25 min | 10 days 2 hr | 100 days 21 hr | 5000 requests/min, about 726 at once | 3 hr 20 min |
| `dots_mocr` | 9.49 sec | 2 hr 38 min | 10 days 23 hr | 109 days 19 hr | 10 GPUs at once | 10 days 23 hr |
| `claude_sonnet_4_6` | 18.50 sec | 5 hr 8 min | 21 days 9 hr | 214 days 3 hr | 1000 requests/min, about 308 at once | 16 hr 40 min |
| `opendoc` | 18.56 sec | 5 hr 9 min | 21 days 11 hr | 214 days 20 hr | 10 GPUs at once | 21 days 11 hr |
| `llamaparse` | 21.75 sec | 6 hr 2 min | 25 days 4 hr | 251 days 17 hr | 5 jobs at once | 50 days 8 hr |
| `nanonets_ocr_3` | 22.06 sec | 6 hr 7 min | 25 days 12 hr | 255 days 6 hr | 4 jobs at once (estimate) | 63 days 19 hr |
| `docling` | 23.68 sec | 6 hr 34 min | 27 days 9 hr | 274 days 2 hr | Local: your CPU cores | — |

## How it was tested

### Engines and versions

The engine ID is the value `--engines` takes. Versions are as recorded in the
run's own call records; **Released** is the public release of the exact pinned
model/version/service, sourced per entry in `engines.py`.
[Full version evidence, dependencies and limitations](public_docs/engines-and-pricing.md#engine-versions-and-provenance).

| Engine ID | Version / model (as recorded) | Runs on | Released |
| --- | --- | --- | --- |
| `apple_vision` | apple-vision VNRecognizeTextRequest rev3 accurate en-US lc=on macOS 15.6.0 (24G84) | local CPU | — |
| `chandra_ocr_2` | datalab-to/chandra-ocr-2@af93b47dba1b chandra-ocr==0.2.0 InferenceManager(vllm) ocr_lay... | Modal A100-80GB | 2026-03 |
| `claude_sonnet_4_6` | claude-sonnet-4-6 | hosted API | 2026-02 |
| `deepseek_ocr` | deepseek-ai/DeepSeek-OCR@9f30c71f441d via vllm-server | Modal A100-80GB | 2025-10 |
| `deepseek_ocr_2` | deepseek-ai/DeepSeek-OCR-2@aaa02f381194 vllm==0.21.0 base1024+<=6x768crops bf16 ngram40... | Modal A10 | 2026-01 |
| `docling` | docling==2.118.1 | local CPU | 2026-08 |
| `dots_mocr` | dots-studio/dots.mocr@e539fbb52280 vllm==0.21.0 bf16 smart_resize[3136,11289600] T=0.1 ... | Modal A10 | 2026-03 |
| `extend_parse_2_5` | extend parse_performance@2.5.0 api=2026-02-09 | hosted API | 2026-11 |
| `gemini_flash` | gemini-3.1-flash-lite | hosted API | 2026-03 |
| `glm_ocr` | zai-org/GLM-OCR via vllm-server | Modal A10 | 2026-01 |
| `google_form_parser` | form-parser projects/1027349167172/locations/us/processors/756b88c05e42f105/processorVe... | hosted API | 2022-11 |
| `gpt_6_luna_low` | gpt-6-luna effort=low (no dated snapshot exists; returned id recorded per call) | hosted API | 2026-09 |
| `indra_ocr` | datalab-to/indra-ocr@b49cce01a91d indra-ocr==1.2.0 onnxruntime==1.31.1 CPU threads=4 ma... | Modal CPU | 2026-11 |
| `lighton_ocr_2` | lightonai/LightOnOCR-2-1B@c97bd377f044 vllm==0.22.1 openai-server bf16 image-only T=0.2... | Modal A10 | 2026-01 |
| `lighton_ocr_3_0_8b` | lightonai/LightOnOCR-3-0.8B@36d863692532 vllm==0.30.0 openai-server bf16 thinking=off T... | Modal A10 | 2026-10 |
| `lighton_ocr_3_4b` | lightonai/LightOnOCR-3-4B@b71010f095dc vllm==0.30.0 openai-server bf16 thinking=off T=0... | Modal A100-80GB | 2026-10 |
| `llamaparse` | llamaparse-latest | hosted API | 2024-02 |
| `llamaparse_granular` | llamaparse-latest granular_bboxes | hosted API | 2024-02 |
| `marker` | marker-pdf==1.8.2 (11 persistent batch workers) | Modal A100-80GB | 2025-07 |
| `mineru` | opendatalab/MinerU2.5-2509-1.2B via vllm-engine native batch | Modal A100-80GB | 2025-09 |
| `mineru_4_standard` | opendatalab/MinerU2.5-Pro-2605-1.2B@bff20d4ae2bf mineru==4.0.10 tier=standard small_bac... | Modal A10 | 2026-05 |
| `mineru_pipeline` | opendatalab/MinerU pipeline backend (DocLayout-YOLO + PP-OCR line OCR + UniMERNet + tab... | Modal T4 | 2025-09 |
| `mistral_ocr_4_1` | mistral-ocr-latest | hosted API | 2026-07 |
| `nanonets_ocr_3` | nanonets-ocr-3 (unpinned; request_config echo: none returned) | hosted API | 2026-03 |
| `nuextract3` | numind/NuExtract3@c99dc8f5641b vllm==0.21.0 openai-server bf16 thinking=off T=0.0 max_t... | Modal L40S | 2026-04 |
| `ocria_nano_1` | llamaindex/OCRia-nano-1@v1.0.0[11f092be2428] liteparse==2.21.4 ocria-nano CPU workers=4... | Modal CPU | 2026-11 |
| `opendoc` | topdu/unirec_0_1b_onnx@e8f55f72013d + topdu/PP_DoclayoutV2_onnx@4de0e57bf2a3 openocr-py... | Modal CPU | 2026-01 |
| `ovisocr2` | ATH-MaaS/OvisOCR2@1fc9221b7823 vllm==0.22.1 offline LLM.generate bf16 gdn_prefill=trito... | Modal A10 | 2026-07 |
| `ovisocr3` | ATH-MaaS/OvisOCR3@5b252386ba61 vllm==0.22.1 offline LLM.generate bf16 gdn_prefill=trito... | Modal A10 | 2026-10 |
| `paddleocr_ppocrv5` | PaddlePaddle/PP-OCRv5_server_det + PaddlePaddle/PP-OCRv5_server_rec (det@ca867c89 rec@b... | Modal A10 | 2025-05 |
| `paddleocr_vl` | PaddlePaddle/PaddleOCR-VL@7fa00a8c55b7 pipeline v1 (layout=unknown, vLLM, GPU, queued b... | Modal A100-80GB | 2025-10 |
| `paddleocr_vl_1_6` | PaddlePaddle/PaddleOCR-VL-1.6@c5630abae1d9 pipeline v1.6 (layout=cfg=PP-DocLayoutV3,loa... | Modal A10 | 2026-05 |
| `qwen3_vl` | Qwen/Qwen3-VL-8B-Instruct@0c351dd01ed8 via vllm-server | Modal A100-80GB | 2025-10 |
| `rapidocr` | RapidAI/RapidOCR@rapidocr==3.9.2 det=PP-OCRv6_det_small.onnx[090f04abcd9d] cls=ch_ppocr... | Modal CPU | 2026-07 |
| `surya_ocr_2` | datalab-to/surya-ocr-2@3b3d4cdf88d6 surya-ocr==0.22.1 RecognitionPredictor full_page (b... | Modal A10 | 2026-05 |
| `teleocr` | XingChen-AGI/TeleOCR@e92585356c0d TeleOCR@1e71f4fe792d pipeline (layout=Detection, back... | Modal A10 | 2026-08 |
| `tesseract` | 5.5.2 | local CPU | 2021-11 |
| `textract_structured` | aws-textract-analyze-document | hosted API | 2019-05 |
| `textract_text` | aws-textract-detect-document-text | hosted API | 2019-05 |

A newer version of a measured model is a new engine entry; changing an
existing entry's model would invalidate its published results. The registry
also carries built but unmeasured engines (for example `google_ocr_text`,
Google's $1.50/1K Document OCR processor): they have no scores and none are
assumed.

### Documents

93 single-page images from public datasets, hosted as the HuggingFace dataset
[`ilsilfverskiold/ocr-benchmark`](https://huggingface.co/datasets/ilsilfverskiold/ocr-benchmark).
References are committed under `documents/`. Text references are 63
human-written and 19 model-verified pages; the other 11 use the judged-text
estimate. Each page is also classified by how it was produced —
**51 photo/scan captures and 42 born-digital renders**
(`documents/capture_quality.json`, with the basis per document) — and the
viewer can split every leg by that. The table shows reference coverage per leg.

| Tier | Document family | Pages | Text | Judged | Markdown | Tables | KV | Schema | Geometry |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| easy | invoice | 6 | 6 | — | 6 | 6 | 6 | 6 | — |
| easy | receipt | 6 | 6 | — | 6 | 5 | 6 | 6 | 6 |
| medium | bank_statement | 5 | 5 | — | 5 | 5 | 5 | 5 | — |
| medium | lease | 5 | 5 | — | 5 | — | 5 | 5 | — |
| medium | medical | 5 | 5 | — | 5 | 1 | 5 | 5 | — |
| medium | payslip | 5 | 5 | — | 5 | 5 | 5 | 5 | — |
| medium | photo_receipt | 5 | 5 | — | 5 | 2 | 5 | 5 | — |
| medium | shipping | 5 | 5 | — | 5 | 5 | 5 | 5 | — |
| medium | tax_form | 5 | 5 | — | 5 | 5 | 5 | 5 | — |
| hard | chart | 5 | 5 | — | 5 | — | 5 | 5 | — |
| hard | financial_table | 5 | 5 | — | 5 | 5 | 5 | 5 | 5 |
| hard | form | 6 | 6 | — | 6 | 3 | 6 | 6 | 6 |
| hard | handwritten | 6 | 6 | — | 6 | — | — | — | — |
| hard | legal | 6 | 6 | — | 6 | — | — | — | — |
| hard | newspaper | 6 | — | 6 | 5 | — | — | — | — |
| hard | report | 6 | 1 | 5 | 6 | — | — | — | — |
| hard | scanned_legacy | 6 | 6 | — | 6 | — | 2 | 2 | — |

Source IDs, image hashes and selection are in `documents/manifest.json`.
[Dataset attribution and licences](public_docs/documents-and-licensing.md):
the corpus pages come from SROIE, FUNSD, IAM, RVL-CDIP, IDL, SynFinTabs and
getomni-ai/ocr-benchmark and carry their source datasets' terms, and several
measured models carry their own attribution or use terms (see
[engine versions and provenance](public_docs/engines-and-pricing.md#engine-versions-and-provenance));
this repository reproduces model outputs only as benchmark evidence.

### Scoring

| Leg | Question | Headline score |
| --- | --- | --- |
| [Text](public_docs/scoring-design.md#text) | Did the engine read the words? | Unique reference-token coverage |
| [Markdown](public_docs/scoring-design.md#markdown) | Is the page structure right? | (correct + 0.5 × partial) / elements |
| [Tables](public_docs/scoring-design.md#tables) | Are the table cells right? | Value credit / counted reference cells |
| [Key/value](public_docs/scoring-design.md#keyvalue) | Did it pull the printed fields? | (correct + blank_ok) / counted fields |
| [Schema](public_docs/scoring-design.md#schema) | Can it fill a given schema? | (correct + blank_ok) / (fields + extra fields) |
| [Geometry](public_docs/scoring-design.md#geometry) | Are the boxes in the right place? | Located reference units / reference units |

- [Scoring design](public_docs/scoring-design.md): for each leg, what is
  asked, the reference, the scorer, normalisation and known issues; which engines take part; the retry
  policy; averaging; the judged-text estimate; limitations.
- [Engine configuration and pricing](public_docs/engines-and-pricing.md): the
  exact model or version behind each engine ID, how certain each version is,
  pricing sources and how cost and latency scale.
- [Documents, references and licensing](public_docs/documents-and-licensing.md):
  corpus layout, attribution and licences, reference provenance, and how to
  add documents.

## View the results yourself

Set up once from the repository directory. Tested with Python 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Terminal report

```bash
python run_benchmark.py --report current
```

`current` is the newest scored run under `results/runs/`; in a fresh clone
that is the published run. The report is rendered from the saved result rows:
no credentials, no model calls. Add `--report-details` for document-family
breakdowns, or `--legs text --report-sort cer` to rank one leg by another
column. The score ledger is stored gzipped to stay under GitHub's file-size
limit; the harness and the viewer read it as is.

### Browser viewer

A hosted copy of the viewer needs no setup:
<https://ilsilfverskiold.github.io/ocr-engine-evaluation/>. It is published to
GitHub Pages from this repository on every push to `main`
(`.github/workflows/pages.yml`). To run it from this repository instead,
follow the steps below.

The Results view shows the comparison tables and charts behind this README,
with a collapsible Filters panel (tier, document type, engine type,
photo/scan vs digital pages, engine release year) that names the loaded run.
The score-against-cost chart's y axis can show any of a leg's own metrics
(text: CER, WER, word F1; tables: numbers, invented, strict F1; and so on).
For every engine, page and leg there is an evidence page: the prompt sent,
the full provider reply, exactly what the scorer parsed (for form engines the
returned form fields and tables, never raw text), the output beside its
reference, the scorer's verdict per item — key/value verdicts name the table
cell each credit came from — and the geometry boxes drawn on the page.
Every number the Results view shows is independently recomputed and compared
by `viewer/checks/verify_results.py`.

1. Download the page images once. The HuggingFace dataset is public, so no
   token is needed:

   ```bash
   python scripts/download_data.py
   ```

2. Serve the repository directory, the folder that holds `results/` and
   `documents/`:

   ```bash
   python -m http.server 8000
   ```

3. Open <http://localhost:8000/viewer/viewer.html>.

The viewer is a static page that reads the repository's files, which is why it
needs the web server. Without step 1 it loads but shows no page images.
Markdown and HTML tables render with `marked` and `DOMPurify` from a CDN;
offline they show as source text.

### Saved calls

Every call behind the published scores is saved under
`results/ocr_outputs/<run>/<tier>__<type>__<stem>/<engine>/<pass>.call.json`:
the prompt or schema sent, the recorded settings, the full provider reply, the
output that was scored, cost and latency. A score row's `source_timestamp`
names the run folder holding its call, so every number traces to one stored
reply.

## Run the benchmark

### With the engines here

**1. Set up** from the repository directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp -n .env.example .env
python scripts/download_data.py
```

The download fetches the page images from the HuggingFace dataset; references
are in the repository. Add API keys for the engines you plan to run to `.env`;
`.env.example` names the variable for each engine.

**2. Preview** the calls without running them:

```bash
python run_benchmark.py --engines mistral_ocr_4_1,docling --legs text,markdown,tables --skip-judge --dry-run
```

| Option | What to choose |
| --- | --- |
| `--engines` | Comma-separated IDs from the engine table above. |
| `--legs` | `text,markdown,tables,key_value,schema,geometry`; omit for all supported legs. |
| `--tiers` | `easy,medium,hard`; omit for all tiers. |
| `--docs` | Page IDs such as `invoice_000,sroie_000`; omit for all selected pages. |

`--estimate` prints the expected cost; `--check` verifies API keys and Modal
deployments.

**3. Run** by removing `--dry-run`. Hosted engines incur charges:

```bash
python run_benchmark.py --engines mistral_ocr_4_1,docling --legs text,markdown,tables --skip-judge
```

The run saves every call, scores it and prints the comparison.
`--skip-judge` skips new judge calls, not OCR: key/value items that need a
ruling stay pending and the judged-text estimate is skipped. To judge, omit it
and set `GOOGLE_API_KEY`; key/value judge spend is capped by
`OCR_KV_JUDGE_BUDGET_USD`, default `$2`. If a run is interrupted,
`--resume` continues it; `--rerun-errors RUN_TIMESTAMP` retries only the
failed calls of a stored run (repeat the original mode flags); if a run ends
with pending key/value rulings it prints the exact `--settle-pending` command
that finishes them.

**4. Report your run** with the timestamp it printed:

```bash
python run_benchmark.py --report RUN_TIMESTAMP
```

The browser viewer opens the newest scored run, so it shows your run once it
is scored.

**Local and Modal engines.** Tesseract needs its system binary installed. A
Modal engine needs its app deployed before step 2; deploying may incur build
charges, and `--skip-smoke` skips the test inference:

```bash
modal setup
python scripts/setup_modal.py
python scripts/deploy_modal.py --apps glm_ocr --skip-smoke
```

### Add an engine

Every command reads the engine registry in `engines.py`, so an engine is one
runner and one registry entry.

1. **Runner.** Add `runners/<name>_runner.py` with a class that subclasses
   `OCRRunner` from `runners/base.py` and returns an `OCRResult` from `run()`.
   `runners/tesseract_runner.py` is the smallest example. An engine that
   takes prompts sets `accepts_task = True` and receives an `OCRTask` with the
   leg's prompt and, for schema, the JSON schema.
2. **Registry entry.** Add an `EngineSpec` to `engines.py`: `kind` (`local`,
   `cloud` or `modal`), the runner path, `required_env` for API keys,
   `cost_per_page`, `native_legs` answered from the default output, and
   `prompted_legs` that need the leg's prompt. `default=False` keeps it out of
   the default engine list.
3. **Self-hosted models** run on Modal: add `modal_apps/<name>_app.py`
   exposing `run_ocr_batch`, modelled on an existing app, and point the entry
   at it with `runner="runners.modal_runner:ModalRunner"`, `modal_app`,
   `modal_class`, `modal_app_file`, `gpu_type` and `batch_size`. Deploy it
   with `python scripts/deploy_modal.py --apps <name>`.
4. **Run it** as above with `--engines <name>`, then report it beside the
   published engines. The combined report refuses an engine and leg that
   appear in both runs.

   ```bash
   python run_benchmark.py --report RUN_TIMESTAMP,20261201T102824Z
   ```

A newer version of a measured model is a new engine entry; changing an
existing entry's model would invalidate its published results.

## License

The code is MIT licensed ([LICENSE](LICENSE)). The documents carry their
source datasets' terms; see
[documents-and-licensing.md](public_docs/documents-and-licensing.md).
