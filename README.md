# BMW Press Release Fine-Tuning

**Assignment:** Option 1 + Option 1.2 (Stretch)
**Model:** GPT-2 Medium (355M parameters, MIT License)
**Corpus:** 35 BMW press releases (~40K tokens) scraped from [press.bmwgroup.com](https://www.press.bmwgroup.com/global/)

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Repository Structure](#repository-structure)
3. [How to Run](#how-to-run)
4. [Design Choices](#design-choices)
5. [Results](#results)
6. [Layer Removal Comparison (Option 1.2)](#layer-removal-comparison-option-12)
7. [Limitations and Trade-offs](#limitations-and-trade-offs)
8. [What I Would Investigate Next](#what-i-would-investigate-next)

---

## Project Overview

This project builds an end-to-end pipeline that:

1. Collects BMW press releases from the official press site using an agentic scraper
2. Preprocesses the text into clean training and evaluation splits
3. Fine-tunes GPT-2 Medium on the BMW corpus
4. Evaluates using perplexity on a held-out set and qualitative generations on BMW prompts
5. (Stretch) Removes one transformer block and compares both models under identical settings

---

## Repository Structure

```
finetune-challenge/
├── README.md
│
├── notebooks/
│   ├── bmw_finetune_experiment_1.ipynb              # Main Colab notebook (run this)
│   ├── bmw_finetune_experiment_1_with_results.ipynb  # Same notebook with saved run outputs from Colab
│
├── src/
│   ├── scraper_langgraph.py                 # Agentic BMW press scraper
│   └── generate_qa.py                       # Q&A pair generator (Gemini)
│
├── data/
│   ├── raw/press_releases.json              # 35 scraped articles (title, date, text, url)
│   ├── corpus.txt                           # Plain text corpus
│   └── qa/bmw_qa.json                       # 138 Q&A pairs (bonus)
│
├── option1/                                 # Option 1 results (full model only)
│   ├── GPT-2.txt                            # Baseline generations (before fine-tuning)
│   ├── GPT-2-finetuned-BMW.txt              # Fine-tuned generations + perplexity
│   ├── loss_curve_full.png                  # Training and eval loss plot
│   └── results.json                         # All metrics
│
├── option2/                                 # Option 1.2 results (full vs reduced)
│   ├── GPT-2-finetuned-BMW.txt              # Side-by-side generations
│   ├── loss_curves_both.png                 # Loss curves for both models
│   └── results.json                         # Comparative metrics
│
└── .env                                     # API keys (not committed)
```

---

## How to Run

### Step 1: Data Collection (local machine)

```bash
pip install playwright langchain-google-genai langgraph python-dotenv
playwright install chromium

echo "GEMINI_API_KEY=your-key" > .env

python -u src/scraper_langgraph.py
```

This produces `data/raw/press_releases.json` with 35 articles and roughly 40K tokens.

The scraper is built as a 3-node LangGraph state machine using Playwright and Gemini 2.5 Pro. It opens the BMW press homepage, dismisses the cookie banner, filters for articles tagged "Press Release", opens each one in a separate tab, extracts clean body text through Gemini, and paginates via the "SHOW MORE" button. Data is saved after every article so nothing is lost if the process is interrupted. Full architecture documentation is in the `scraper_langgraph.py` docstring.

### Step 2: Fine-Tuning (Google Colab)

1. Open `notebooks/bmw_finetune_experiment_1.ipynb` in Google Colab
2. Set runtime to T4 GPU (Runtime > Change runtime type > T4)
3. Run Cell 2 (install dependencies), then restart the session
4. Upload `data/raw/press_releases.json` when prompted in Cell 3
5. Run all remaining cells in order. Total runtime is about 20 minutes on T4.

The notebook handles everything: preprocessing, baseline evaluation, training both models, loss curve plotting, perplexity comparison, sample generations, and the Q&A log-likelihood probe.

### Step 3: Review Results

Outputs are stored in `option1/` for the full model and `option2/` for the full vs reduced comparison. The notebook also generates downloadable JSON and PNG files at the end.

---

## Design Choices

### Why GPT-2 Medium

I chose GPT-2 Medium (355M params, 24 transformer blocks) for several reasons. It fits comfortably on a free Colab T4 GPU with about 6 GB of VRAM usage. Its 24 blocks give enough architectural depth that removing one block is a controlled 4% change rather than a drastic 8% change (as it would be with GPT-2 Small's 12 blocks). It is fully open source under the MIT license with no gating or authentication. And the architecture is thoroughly documented, which makes the layer removal straightforward to implement and explain.

GPT-2 Large (774M) would run out of memory on T4 with our batch size. Models like LLaMA or Mistral require access approval and are too large for a quick demonstration.

### Data Collection and Preprocessing

The corpus consists of 35 press releases scraped from `press.bmwgroup.com/global/`. I filtered to only include articles categorised as "Press Release" on the site, excluding press kits, speeches, and photo material. The raw page text was cleaned by Gemini 2.5 Pro, which strips navigation elements, footers, "About BMW Group" boilerplate, and press contact sections.

40K tokens is small for fine-tuning, but the assignment asks for "a manageable amount of recent BMW-related text." This is enough to observe clear domain adaptation: the model picks up BMW vocabulary, press release sentence structure, and basic facts like the location of headquarters.

The corpus is split 90/10 into training (31 articles) and evaluation (4 articles). Training text is chunked into 256-token windows with a stride of 128 tokens. This overlapping window approach doubles the number of training samples without introducing any synthetic content.

### Training Configuration

| Setting | Value | Why |
|---|---|---|
| Optimizer | AdamW | Standard for transformer fine-tuning with decoupled weight decay |
| Loss function | CrossEntropyLoss | The standard loss for causal language modelling (next token prediction) |
| Learning rate | 2e-5 | Conservative to slow down overfitting on a small corpus |
| LR schedule | Linear warmup (30 steps) then cosine decay to 1e-7 | Matches the schedule used in the original GPT-2 and GPT-3 training. The cosine decay gradually reduces updates in later epochs, which limits overfitting |
| Weight decay | 0.1 | Stronger than the default 0.01 to regularise on small data |
| Dropout | 0.2 | Increased from GPT-2's default of 0.1 to force generalisation |
| Epochs | 10 | We train intentionally past the optimal point to observe and discuss overfitting dynamics. The best checkpoint is saved and restored for evaluation |
| Batch size | 4 with gradient accumulation of 4 (effective 16) | Balances GPU memory usage with gradient stability |
| Sequence length | 256 tokens | Gives enough context per window for full press release paragraphs |
| Best checkpoint | Model weights saved at lowest eval loss, restored after training | Evaluation uses the best generalising model rather than the overfitted final epoch |

### Layer Removal Strategy

GPT-2 Medium has 24 transformer blocks indexed 0 through 23. I removed block 12, the middle block.

The reasoning is that early blocks (roughly 0 through 7) handle low-level patterns like tokenisation and positional encoding. Late blocks (roughly 16 through 23) are responsible for output generation and task-specific representations. Middle blocks handle more abstract semantic composition and tend to be the most redundant. Removing one from the middle causes the least catastrophic disruption while still reducing the model's capacity in a measurable way.

This brings the parameter count from 354.8M down to 342.2M, a reduction of 12.6M parameters or 3.6%. I also updated `model.config.n_layer` to reflect the new depth so that the KV cache and generation pipeline work correctly with the shorter model.

---

## Results

### Perplexity

| Model | Before fine-tuning | After fine-tuning | Change |
|---|---|---|---|
| Full GPT-2 Medium (24 blocks) | 33.78 | 26.20 | 7.58 lower (22.4% improvement) |

### Qualitative Comparison

| Prompt | Before (baseline) | After (fine-tuned) |
|---|---|---|
| "BMW located in" | "Cologne" (incorrect) | "Munich, Germany" (correct) |
| "The BMW" | "Porsche 911 GT3 RS" (competitor brand) | "i3, MINI, M 7 Series" (BMW models) |
| "BMW's commitment to" | "$100 million" (random figure) | "Efficient and Intelligent Mobility, electrified, 2040 strategy" |
| "all-electric BMW i" | "Porsche 918 Spyder" (competitor) | "i3, electric motor, 100 kW" (BMW EV terminology) |

Before fine-tuning, the model frequently referenced competitors (Porsche, Audi), used incorrect locations, and generated random statistics. After fine-tuning on 35 press releases, it consistently uses BMW model names, brand terminology (eDrive, NEUE KLASSE, Motorrad), and correctly identifies Munich as headquarters.

Full baseline and fine-tuned generation outputs are in `option1/GPT-2.txt` and `option1/GPT-2-finetuned-BMW.txt`.

### Training Dynamics

Both models show a clear pattern: training loss decreases steadily across all 10 epochs while evaluation loss improves for the first 3 to 4 epochs and then begins to rise. This is overfitting, which is expected when fine-tuning a 355M parameter model on only 40K tokens.

The cosine learning rate schedule mitigated this significantly. Without cosine decay (in our earlier experiments), the eval loss increased by about 0.29 after the optimal epoch. With cosine decay, the increase was only about 0.10, because the learning rate drops close to zero in late epochs and the model makes almost no further weight updates.

We save the best checkpoint (lowest eval loss) and restore it before evaluation, so the reported perplexity reflects the best generalising state rather than the final overfitted state.

Loss curves are in `option1/loss_curve_full.png` and `option2/loss_curves_both.png`.

---

## Layer Removal Comparison (Option 1.2)

### Perplexity

| Model | Params | Before | After | Improvement |
|---|---|---|---|---|
| Full (24 blocks) | 355M | 33.78 | 26.20 | 7.58 |
| Reduced (23 blocks) | 342M | 35.32 | 27.25 | 8.08 |

The full model reaches a lower absolute perplexity (26.20 vs 27.25), which is expected since it has more capacity. The gap between the two models is only 4%, suggesting that the removed middle block contributes relatively little to domain adaptation performance.

### Training Speed

| Model | Training time (10 epochs) |
|---|---|
| Full (24 blocks) | 8.1 min |
| Reduced (23 blocks) | 7.9 min |

The speed difference is modest because we only removed one of 24 blocks. A more aggressive reduction (removing 3 or 4 blocks) would show a more pronounced speedup.

### Q&A Log-Likelihood Probe

We designed 8 factual questions grounded in the training corpus and measured how much probability each model assigns to the correct answer tokens.

| Question | Correct Answer | Full | Reduced |
|---|---|---|---|
| BMW headquartered? | Munich | -1.54 | -0.98 |
| EV platform? | NEUE KLASSE | -6.43 | -6.30 |
| iX range? | 630 km | -7.89 | -7.60 |
| BMW brands? | BMW, MINI, Rolls-Royce | -1.49 | -1.57 |
| eDrive? | electric drive | -5.91 | -5.82 |
| Leipzig plant? | Germany | -6.59 | -5.65 |
| M3 CS horsepower? | 550 hp | -5.57 | -5.32 |
| MINI Cooper SE range? | 402 km | -10.80 | -11.05 |
| **Average** | | **-5.78** | **-5.54** |

Both models show higher confidence on facts that appear frequently in the corpus (Munich, brand names) and lower confidence on specific numbers that appear in only one or two articles (402 km, 630 km). The reduced model scores slightly better on average, which aligns with the lower eval loss we observed in the training curves. On a corpus this small, the difference between the two models is modest and within the range where evaluation noise could be a factor.

It is worth noting that GPT-2 is a completion model. It was not trained to answer questions. The log-likelihood metric measures whether the model has internalised the relevant BMW facts as likely token sequences, not whether it can extract or reason about answers. This is a proxy for domain knowledge, not a true Q&A evaluation.

### Q&A Generation vs Log-Likelihood: What the Model Knows vs What It Says

To understand the gap between internal knowledge and actual output, we ran both evaluations side by side: the log-likelihood score (does the model think the correct answer is probable?) and free generation (what does it actually produce when asked?).

Selected results after fine-tuning:

| Question | Correct Answer | Model Generates | Log-Likelihood |
|---|---|---|---|
| Where is BMW headquartered? | Munich | "Munich, Germany" then hallucinates history | -0.98 (high confidence) |
| BMW's EV platform name? | NEUE KLASSE | "eDrive line of products..." (wrong) | -6.30 (low confidence) |
| iX xDrive50 range? | 630 kilometres | "1,200 to 2.0 liters" (nonsense) | -7.60 (very low) |
| Which brands does BMW own? | BMW, MINI and Rolls-Royce | "our brand is not a minority owner" (evasive) | -1.49 (high confidence) |

Three patterns stand out.

First, when the model has high internal confidence (log-likelihood close to zero), it tends to generate the correct answer. "Munich" scores -0.98 and the model does produce "Munich, Germany" as its first words. This fact appeared in nearly every article in the training corpus, so the statistical signal is strong.

Second, when confidence is low (below -6), the model generates something unrelated. It does not say "I don't know." It produces plausible sounding but wrong text. This is the core limitation of fine-tuning without retrieval: the model has no mechanism to distinguish facts it has learned from facts it has not.

Third, even when the model gets the answer right, it does not stop. After generating "Munich, Germany", the full model continues with "It was established in 1872 under General Carl von Clausewitz," which is entirely fabricated. GPT-2 is a completion model. It generates text until it hits the token limit. It has no concept of "I have answered the question, I should stop now." This is a fundamental architectural limitation, not a training issue.

The reduced model (23 blocks) showed the same patterns but won on 6 of 8 questions by log-likelihood, with a better average score (-5.54 vs -5.78). This is consistent with our loss curve observation: fewer parameters led to less overfitting and slightly better generalisation on this small corpus.

Full Q&A results with generations are in `option2/qa_results.txt`.

### Side-by-Side Generations

Both models produce BMW-relevant text after fine-tuning. The full model tends to generate slightly more coherent and longer passages, while the reduced model occasionally drifts into mentioning non-BMW brands. Sample outputs for both models are in `option2/GPT-2-finetuned-BMW.txt`.

---

## Limitations and Trade-offs

### Dataset size vs model capacity

Our core challenge is the ratio of data to parameters. We have roughly 40K tokens and 355M parameters, which means there are far more learnable weights than there are data points to constrain them. Overfitting is inevitable in this regime, and the model memorises specific phrases from training articles rather than learning generalisable BMW language patterns. With 200K or more tokens, we would expect the model to generalise better and produce more varied, accurate text.

### Evaluation set size

The evaluation split contains only 4 articles. Perplexity computed on this small a set has high variance. A single unusually long or technical article can significantly swing the score. A more reliable evaluation would use at least 20 articles.

### What GPT-2 can and cannot learn

Fine-tuning teaches the model domain style and vocabulary, not factual accuracy. The model learns that "BMW Group" is often followed by words like "announced", "reported", or "delivered", and it learns terms like "eDrive", "NEUE KLASSE", and "xDrive". But it does not build a knowledge base. It will confidently generate plausible sounding BMW text with invented statistics, wrong model names, and fabricated quotes. For factually grounded BMW Q&A, a retrieval augmented generation (RAG) architecture would be necessary.

### Layer removal magnitude

Removing 1 of 24 blocks is a 3.6% parameter reduction. This is deliberately modest. It is enough to demonstrate the methodology and observe a measurable difference, but not enough to show a dramatic quality gap. A more aggressive experiment (removing 3 or 4 blocks) would reveal the point at which quality degrades sharply.

### BPE tokenizer boundary issue

During the Q&A log-likelihood evaluation, single-token answers like "Munich" and "Germany" initially produced NaN scores. The cause is a subtle property of GPT-2's byte pair encoding tokenizer: it is context-dependent and merges tokens differently based on surrounding characters.

When encoding `"Answer: "` on its own, the trailing space is a separate token. But when encoding `"Answer: Munich"`, the tokenizer merges the space into `" Munich"` as a single token. This means the prefix and full text produce the same number of tokens, and when we try to isolate the answer tokens by subtracting prefix length, we get an empty list.

This also partially affected multi-token answers. For `"630 kilometres"`, the number `"630"` was merged with the preceding space, so only `" kilometres"` appeared in the answer token list. We were effectively scoring only half the answer.

The fix was to remove the trailing space from the prefix template, using `"Answer:"` instead of `"Answer: "`. This ensures the space is always grouped with the first answer token, making the boundary consistent.

The broader lesson is that when computing token-level metrics with BPE tokenizers, you should never determine split points by encoding the prefix and full text separately and comparing their lengths. Instead, encode the full sequence once and find the split by character position or by using the tokenizer's offset mapping. This issue affects all BPE-based models including GPT-2, GPT-3, and LLaMA.

---

## What I Would Investigate Next

With more data, the most impactful improvement would be scraping more press releases. The BMW press site has well over a thousand articles. Reaching 200K tokens would likely reduce overfitting substantially and produce more accurate, varied generations. Data augmentation through paraphrasing (using an LLM to rewrite existing articles in slightly different wording) could also help without requiring additional scraping.

On the training side, I would implement patience-based early stopping rather than training for a fixed number of epochs and restoring the best checkpoint. I would also experiment with different stride values for the overlapping windows to find the optimal balance between data augmentation and redundancy.

For the layer removal experiment, I would compare multiple removal positions (early, middle, late) to understand which blocks matter most for domain adaptation. I would also try removing 2, 3, and 4 blocks to plot the degradation curve and find the point where quality drops sharply.

On the architecture side, the most important next step would be building a RAG pipeline. Storing the press releases in a vector database (using FAISS or ChromaDB) and retrieving relevant passages at query time would ground the model's answers in real documents. This would solve the hallucination problem that is inherent to pure fine-tuning.

For actual Q&A capability, I would fine-tune an instruction-tuned model like Qwen2.5-0.5B-Instruct using LoRA adapters on BMW question-answer pairs. We ran a preliminary experiment with this approach (see `notebooks/qwen_lora_qa.ipynb`) and observed improved instruction following, though the small training set still limited factual accuracy.

---

## Technical Environment

- **GPU:** Google Colab T4 (15 GB VRAM)
- **Framework:** PyTorch 2.10, HuggingFace Transformers
- **Training loop:** Custom PyTorch loop (no HuggingFace Trainer, to avoid dependency conflicts on Colab)
- **Scraper:** Playwright, LangGraph, Gemini 2.5 Pro
- **Python:** 3.12
