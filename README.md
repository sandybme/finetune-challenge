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
│   ├── bmw_finetune_experiment_1_with_results.ipynb  # Same notebook with saved run outputs
│   └── qwen_lora_qa.ipynb                           # Bonus: Qwen2.5 + LoRA Q&A experiment
│
├── src/
│   ├── scraper_langgraph.py                 # Agentic BMW press scraper
│   └── generate_qa.py                       # Q&A pair generator (Gemini)
│
├── data/
│   ├── raw/press_releases.json              # 35 scraped articles (title, date, text, url)
│   ├── corpus.txt                           # Plain text corpus
│   └── qa/bmw_qa.json                       # 138 Q&A pairs for log-likelihood probe
│
├── option1/                                 # Option 1 results (full model only)
│   ├── GPT-2.txt                            # Baseline generations (before fine-tuning)
│   ├── GPT-2-finetuned-BMW.txt              # Fine-tuned generations + perplexity
│   ├── loss_curve_full.png                  # Training and eval loss plot
│   ├── results_1.json                       # Metrics from first experiment run
│   └── results_2.json                       # Metrics from second experiment run (with cosine LR)
│
├── option2/                                 # Option 1.2 results (full vs reduced)
│   ├── GPT-2-finetuned-BMW.txt              # Side-by-side generations
│   ├── loss_curves_both.png                 # Loss curves for both models
│   ├── results_1.json                       # Comparative metrics (first run)
│   └── results_2.json                       # Comparative metrics (second run, cosine LR)
│
└── .env                                     # API keys (not committed)
```

---

## How to Run

### Step 1: Data Collection 

```bash
pip install playwright langchain-google-genai langgraph python-dotenv
playwright install chromium

echo "GEMINI_API_KEY=your-key" > .env

python -u src/scraper_langgraph.py
```

This produces `data/raw/press_releases.json` with 35 articles and roughly 40K tokens.

The scraper is built as a 3-node LangGraph state machine using Playwright and Gemini 2.5 Pro. It opens the BMW press homepage, dismisses the cookie banner, filters for articles tagged "Press Release", opens each article in a separate browser tab to preserve the main page's pagination state, extracts clean body text through Gemini, and paginates via the "SHOW MORE" button. Data is saved after every article so nothing is lost if the process is interrupted. Full architecture documentation is in the `scraper_langgraph.py` docstring.

One challenge I ran into was that the BMW press site is a JavaScript-heavy SPA. Early scraping attempts using direct HTTP requests timed out or were blocked. I switched to Playwright for full browser rendering, but then had a pagination issue: navigating away from the homepage to scrape individual articles reset the "SHOW MORE" state. I solved this by opening articles in new tabs while keeping the main tab on the homepage, preserving the pagination context.

### Step 2: Fine-Tuning using. Google Colab

1. Open `notebooks/bmw_finetune_experiment_1.ipynb` in Google Colab
2. Set runtime to T4 GPU (Runtime > Change runtime type > T4)
3. Run Cell 2 (install dependencies), then restart the session
4. Upload `data/raw/press_releases.json` when prompted in Cell 3
5. Run all remaining cells in order. Total runtime is about 20 minutes on T4.

The notebook handles everything: preprocessing, baseline evaluation, training both models, loss curve plotting, perplexity comparison, sample generations, and the Q&A log-likelihood probe.

A pre-run version with saved outputs is available at `notebooks/bmw_finetune_experiment_1_with_results.ipynb` for reference without needing GPU access.

### Step 3: Results

Outputs are stored in `option1/` for the full model and `option2/` for the full vs reduced comparison. Each folder contains two result files: `results_1.json` from the initial experiment and `results_2.json` from the improved run with cosine learning rate scheduling and increased regularisation.

---

## Design Choices

### Why GPT-2 Medium

I chose GPT-2 Medium (355M params, 24 transformer blocks) for several practical reasons. It fits comfortably on a free Colab T4 GPU with about 6 GB of VRAM usage. Its 24 blocks give enough architectural depth that removing one block is a controlled 4% change rather than a drastic 8% reduction (as it would be with GPT-2 Small's 12 blocks). The architecture is also thoroughly documented, which makes the layer removal straightforward to implement and reason about.

### Data Collection and Preprocessing

The corpus consists of 35 press releases scraped from `press.bmwgroup.com/global/`. I filtered to only include articles categorised as "Press Release" on the site, excluding press kits, speeches, and photo material. The raw page text was cleaned by Gemini 2.5 Pro, which strips navigation elements, footers, "About BMW Group" boilerplate, and press contact sections.

40K tokens is small for fine-tuning, but the assignment asks for "a manageable amount of recent BMW-related text." This turned out to be enough to observe clear domain adaptation: the model picks up BMW vocabulary, press release sentence structure, and basic facts like the location of headquarters.

The corpus is split 90/10 into training (31 articles) and evaluation (4 articles). Training text is chunked into 256-token windows with a stride of 128 tokens. This overlapping window approach doubles the number of training samples without introducing any synthetic content. I kept the evaluation set with non-overlapping windows (stride equal to sequence length) to avoid data leakage between evaluation chunks.

### Training Configuration

I ran two experiment rounds. The first used standard hyperparameters (lr=5e-5, weight_decay=0.01, default dropout=0.1, no LR scheduling beyond warmup). This showed aggressive overfitting: eval loss bottomed at epoch 5 and rose by 0.29 by epoch 10. I then adjusted the configuration to address this:


| Setting         | Value                                                            | Reasoning                                                                                                                                                                                                                                 |
| --------------- | ---------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Optimizer       | AdamW                                                            | Standard for transformer fine-tuning with decoupled weight decay                                                                                                                                                                          |
| Loss function   | CrossEntropyLoss                                                 | The only loss function for causal language modelling (next token prediction)                                                                                                                                                              |
| Learning rate   | 2e-5                                                             | More conservative than the initial 5e-5, slows down overfitting on a small corpus                                                                                                                                                         |
| LR schedule     | Linear warmup (30 steps) then cosine decay to 1e-7               | Cosine decay gradually reduces weight updates in later epochs. Without it, the model kept learning at full speed and memorised the training data. With it, the eval loss rise after the optimal epoch was reduced from 0.29 to about 0.10 |
| Weight decay    | 0.1                                                              | Stronger than the default 0.01 to provide more regularisation pressure                                                                                                                                                                    |
| Dropout         | 0.2                                                              | Increased from GPT-2's default of 0.1 to further limit memorisation                                                                                                                                                                       |
| Epochs          | 10                                                               | I trained intentionally past the optimal point to observe and discuss overfitting dynamics. The best checkpoint is saved and restored for evaluation                                                                                      |
| Batch size      | 4 with gradient accumulation of 4 (effective 16)                 | Balances GPU memory usage with gradient stability                                                                                                                                                                                         |
| Sequence length | 256 tokens                                                       | Long enough for full press release paragraphs                                                                                                                                                                                             |
| Best checkpoint | Model weights saved at lowest eval loss, restored after training | Ensures evaluation uses the best generalising state rather than the overfitted final epoch                                                                                                                                                |


The comparison between the two experiment runs (visible in `results_1.json` vs `results_2.json` in both option folders) demonstrates the impact of these regularisation choices.

### Layer Removal Strategy

GPT-2 Medium has 24 transformer blocks indexed 0 through 23. I removed block 12, the middle block.

The reasoning is that early blocks (roughly 0 through 7) handle low-level patterns like tokenisation and positional encoding. Late blocks (roughly 16 through 23) are responsible for output generation and task-specific representations. Middle blocks handle more abstract semantic composition and tend to be the most redundant in the network. Removing one from the middle causes the least catastrophic disruption while still reducing the model's capacity in a measurable way.

This brings the parameter count from 354.8M down to 342.2M, a reduction of 12.6M parameters (3.6%). I also updated `model.config.n_layer` to reflect the new depth so that the KV cache and generation pipeline work correctly with the shorter model.

---

## Results

### Perplexity


| Model                         | Before fine-tuning | After fine-tuning | Change                         |
| ----------------------------- | ------------------ | ----------------- | ------------------------------ |
| Full GPT-2 Medium (24 blocks) | 33.78              | 26.20             | 7.58 lower (22.4% improvement) |


Perplexity is the standard evaluation metric for causal language models. It measures how well the model predicts held-out text: lower values mean the model assigns higher probability to the correct next token. This is the same metric used to evaluate the original GPT-2 in the OpenAI paper.

### Qualitative Comparison


| Prompt                | Before (baseline)                       | After (fine-tuned)                                |
| --------------------- | --------------------------------------- | ------------------------------------------------- |
| "BMW located in"      | "Cologne" (incorrect)                   | "Munich, Germany" (correct)                       |
| "The BMW"             | "Porsche 911 GT3 RS" (competitor brand) | "i3, MINI, M 7 Series" (BMW models)               |
| "BMW's commitment to" | "$100 million" (random figure)          | "electrification, sustainability"                 |
| "all-electric BMW i"  | "Porsche 918 Spyder" (competitor)       | "i3, electric motor, 100 kW" (BMW EV terminology) |


Before fine-tuning, the model frequently referenced competitors (Porsche, Audi), used incorrect locations, and generated random statistics. After fine-tuning on 35 press releases, it consistently uses BMW model names, brand terminology (eDrive, NEUE KLASSE, Motorrad), and correctly identifies Munich as headquarters.

I deliberately chose short, open-ended prompts ("The BMW", "BMW located in") rather than leading prompts, to see whether the model would naturally gravitate toward BMW-specific content after fine-tuning. The shift from competitor brands to BMW vocabulary is clear even with these minimal prompts.

Full baseline and fine-tuned generation outputs are in `option1/GPT-2.txt` and `option1/GPT-2-finetuned-BMW.txt`.

### Training Dynamics

Both models show a clear pattern: training loss decreases steadily across all 10 epochs while evaluation loss improves for the first 3 to 4 epochs and then begins to rise. This is textbook overfitting, and it is expected when fine-tuning a 355M parameter model on only 40K tokens. The model has far more learnable weights than data points to constrain them, so it begins memorising specific phrases from training articles rather than learning generalisable patterns.

The cosine learning rate schedule mitigated this significantly. In the first experiment (without cosine decay), the eval loss increased by about 0.29 after the optimal epoch. In the second experiment (with cosine decay), the increase was only about 0.10. The reason is straightforward: cosine decay drops the learning rate close to zero in later epochs, so the model makes almost no further weight updates even though training continues. This effectively gives the benefits of early stopping without needing to choose the stopping point in advance.

I save the best checkpoint (lowest eval loss) and restore it before evaluation, so the reported perplexity reflects the best generalising state rather than the final overfitted state.

Loss curves are in `option1/loss_curve_full.png` and `option2/loss_curves_both.png`.

---

## Layer Removal Comparison (Option 1.2)

### Perplexity


| Model               | Params | Before | After | Improvement |
| ------------------- | ------ | ------ | ----- | ----------- |
| Full (24 blocks)    | 355M   | 33.78  | 26.20 | 7.58        |
| Reduced (23 blocks) | 342M   | 35.32  | 27.25 | 8.08        |


The full model reaches a lower absolute perplexity (26.20 vs 27.25), which is expected since it has more capacity. The gap between the two models is only 4%, suggesting that the removed middle block contributes relatively little to the model's ability to adapt to a new domain.

### Training Speed


| Model               | Training time (10 epochs) |
| ------------------- | ------------------------- |
| Full (24 blocks)    | 8.1 min                   |
| Reduced (23 blocks) | 7.9 min                   |


The speed difference is modest because I only removed one of 24 blocks. A more aggressive reduction (removing 3 or 4 blocks) would show a more pronounced speedup.

### Q&A Log-Likelihood 

I designed 8 factual questions grounded in the training corpus and measured how much probability each model assigns to the correct answer tokens. GPT-2 is a completion model, not a Q&A model. It was never trained to answer questions. The log-likelihood metric measures whether the model has internalised specific BMW facts as statistically likely token sequences. This is a proxy for domain knowledge, not a true Q&A evaluation.


| Question                         | Correct Answer         | Full model | Reduced model |
| -------------------------------- | ---------------------- | ---------- | ------------- |
| Where is BMW headquartered?      | Munich                 | -1.54      | -0.98         |
| What is BMW's EV platform?       | NEUE KLASSE            | -6.43      | -6.30         |
| BMW iX xDrive50 range?           | 630 km                 | -7.89      | -7.60         |
| Which brands does BMW Group own? | BMW, MINI, Rolls-Royce | -1.49      | -1.57         |
| What does eDrive refer to?       | electric drive         | -5.91      | -5.82         |
| BMW Leipzig plant location?      | Germany                | -6.59      | -5.65         |
| BMW M3 CS horsepower?            | 550 hp                 | -5.57      | -5.32         |
| MINI Cooper SE range?            | 402 km                 | -10.80     | -11.05        |
| **Average**                      |                        | **-5.78**  | **-5.54**     |


Both models show higher confidence on facts that appear frequently across the corpus (Munich, brand names) and lower confidence on specific numbers that appear in only one or two articles (402 km, 630 km). This makes sense: the model treats these as statistical patterns, and a number that appeared once is essentially noise from the model's perspective.

On a corpus this small, the difference between the two models is modest and within the range where evaluation noise could be a factor, particularly since the evaluation set contains only 4 articles.

### What the Model Knows vs What It Actually says

To understand the gap between internal knowledge and actual output, I ran both evaluations side by side: the log-likelihood score (does the model consider the correct answer probable?) and free generation (what does it actually produce when given the question as a prompt?).

Selected results after fine-tuning:


| Question                    | Correct Answer         | What the model generates                                                           | Log-likelihood   |
| --------------------------- | ---------------------- | ---------------------------------------------------------------------------------- | ---------------- |
| Where is BMW headquartered? | Munich                 | "Munich, Germany. It was established in 1872 under General Carl von Clausewitz..." | -0.98 (high)     |
| BMW's EV platform name?     | NEUE KLASSE            | "The eDrive line of products enables the integration into..."                      | -6.30 (low)      |
| BMW iX xDrive50 range?      | 630 kilometres         | "It starts from 1,200 to 2.0 liters..."                                            | -7.60 (very low) |
| Which brands does BMW own?  | BMW, MINI, Rolls-Royce | "I am very happy to share that our brand is not a minority owner..."               | -1.49 (high)     |


Three patterns emerged from this analysis.

First, when the model has high internal confidence (log-likelihood close to zero), it tends to generate the correct answer. "Munich" scores -0.98 and the model does produce "Munich, Germany" as its opening words. This fact appeared in nearly every article in the training corpus, so the statistical signal is strong enough for the model to have learned it.

Second, when confidence is low (below -6), the model generates something unrelated. It does not indicate uncertainty. It produces plausible-sounding but incorrect text. This is the core limitation of fine-tuning without retrieval: the model has no mechanism to distinguish facts it has seen from facts it has not.

Third, even when the model gets the answer right, it does not stop. After generating "Munich, Germany", the full model continues with "It was established in 1872 under General Carl von Clausewitz," which is entirely fabricated. GPT-2 is a completion model. It generates text until it hits the token limit. It has no concept of "the question has been answered." This is a fundamental architectural constraint, not something that can be fixed through more training data or better hyperparameters. Instruction-tuned models (like FLAN-T5 or Qwen-Instruct) address this through reinforcement learning from human feedback.

Full Q&A results with generations are available in the notebook output cells.

### Side-by-Side Generations

Both models produce BMW-relevant text after fine-tuning. The full model tends to generate slightly more coherent and longer passages, while the reduced model occasionally drifts into mentioning non-BMW brands. Sample outputs for both models are in `option2/GPT-2-finetuned-BMW.txt`.

---

## Limitations und Trade-offs

### Dataset size vs model capacity

The central challenge in this project is the ratio of data to parameters. With roughly 40K tokens and 355M parameters, there are far more learnable weights than data points to constrain them. Overfitting is inevitable in this regime. The model memorises specific phrases from training articles rather than learning generalisable BMW language patterns. With 200K or more tokens, I would expect the model to generalise better and produce more varied, accurate text.

To put this in perspective: GPT-2 was originally trained on about 40 billion tokens for its 117M parameter variant. That is roughly 342 tokens per parameter. In this experiment, the ratio is about 0.1 tokens per parameter, which is roughly 3,000 times more data-starved than the original training setup.

### Evaluation set size

The evaluation split contains only 4 articles. Perplexity computed on this small a set has high variance. A single unusually long or technical article can significantly swing the score. A more reliable evaluation would use at least 20 articles. I noted this during the experiments: perplexity differences between the two models were small enough that evaluation noise could be a contributing factor.

### What GPT-2 can and cannot learn

Fine-tuning teaches the model domain style and vocabulary, not factual accuracy. The model learns that "BMW Group" is commonly followed by words like "announced", "reported", or "delivered", and it learns terms like "eDrive", "NEUE KLASSE", and "xDrive". But it does not build a knowledge base. It will confidently generate plausible-sounding BMW text with invented statistics, wrong model names, and fabricated quotes. For factually grounded output, a retrieval augmented generation (RAG) architecture would be necessary, where the model is given relevant source documents at inference time rather than relying on memorised patterns.

### Layer removal magnitude

Removing 1 of 24 blocks is a 3.6% parameter reduction. This is deliberately modest. It is enough to demonstrate the methodology and observe a measurable difference in training dynamics, but not enough to show a dramatic quality gap. A more aggressive experiment (removing 3 or 4 blocks) would reveal the point at which quality degrades sharply and would make the speed-vs-quality trade-off more visible.

### BPE tokenizer boundary issue

During the Q&A log-likelihood evaluation, I initially got NaN scores for single-token answers like "Munich" and "Germany". Debugging this revealed a subtle property of GPT-2's byte pair encoding tokenizer: it is context-dependent and merges tokens differently based on surrounding characters.

When encoding `"Answer: "` on its own, the trailing space is a separate token. But when encoding `"Answer: Munich"`, the tokenizer merges the space into `" Munich"` as a single token. This means the prefix and full text produce the same number of tokens, and subtracting the prefix length to isolate the answer tokens yields an empty list.

The same issue partially affected multi-token answers. For `"630 kilometres"`, the number `"630"` was absorbed into the preceding space token, so only `" kilometres"` appeared in the answer token list. I was effectively scoring only half the answer.

I fixed this by removing the trailing space from the prefix template, using `"Answer:"` instead of `"Answer: "`. This ensures the space is always grouped with the first answer token, making the token boundary consistent regardless of what comes after.

The more robust approach would be to encode the full sequence once and find the split point using the tokenizer's offset mapping (character-to-token alignment) rather than comparing token counts between separately encoded strings. This issue affects all BPE-based models, not just GPT-2.

---

## What I Would Investigate Next

**More data.** The most impactful improvement would be scraping more press releases. The BMW press site has well over a thousand articles going back several years. Reaching 200K tokens would likely reduce overfitting substantially and produce more varied, accurate generations. Data augmentation through paraphrasing (using an LLM to rewrite existing articles in slightly different wording) could also help without requiring additional scraping.

**Training improvements.** I would implement patience-based early stopping rather than training for a fixed number of epochs and restoring the best checkpoint afterward. I would also experiment with different stride values for the overlapping windows to find the balance between useful data augmentation and excessive redundancy.

**Systematic layer removal.** Rather than removing just one block, I would compare multiple removal positions (early, middle, late) to understand which blocks matter most for domain adaptation. I would also try removing 2, 3, and 4 blocks to plot the degradation curve and identify the point where quality drops sharply. This would give a more complete picture of the trade-off between model size and adaptation quality.

**Retrieval augmented generation.** For factually grounded BMW Q&A, the most important architectural change would be adding a retrieval step. Storing the press releases in a vector database (using FAISS or ChromaDB with sentence-transformer embeddings) and retrieving relevant passages at query time would ground the model's answers in real documents. This would address the hallucination problem that is inherent to pure fine-tuning.

**Instruction-tuned models with LoRA.** Out of curiosity, I ran a quick experiment fine-tuning Qwen2.5-0.5B-Instruct with LoRA adapters (rank 16, 2.16M trainable params) on 138 BMW Q&A pairs combined with the press release text. The model retained its instruction-following ability and shifted answers toward BMW content, but still hallucinated specific facts due to the small training set. When I provided the actual press release text as context at inference time (simulating RAG), the answers became accurate. The notebook is at `notebooks/qwen_lora_qa.ipynb`.

---

## Technical Environment

- **GPU:** Google Colab T4 (15 GB VRAM)
- **Framework:** PyTorch 2.10, HuggingFace Transformers
- **Training loop:** Custom PyTorch loop (I avoided the HuggingFace Trainer class due to dependency version conflicts between Colab's pre-installed PyTorch 2.10 and the transformers library. Writing the loop manually resolved these issues and gave more control over logging and checkpoint management.)
- **Scraper:** Playwright, LangGraph, Gemini 2.5 Pro
- **Python:** 3.12

