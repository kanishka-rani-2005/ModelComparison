# 🚀 TOPSIS Model Selector CLI

A command-line tool to compare multiple Hugging Face text classification models using:

* ✅ Accuracy
* ✅ F1 Score
* ✅ Inference Time
* ✅ Model Size

And rank them using the  **TOPSIS multi-criteria decision-making method** .

# Check Package Here

https://pypi.org/project/kanishka-hf-topsis/

# 📦 Installation

Install from PyPI:

<pre class="overflow-visible! px-0!" data-start="617" data-end="662"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(var(--sticky-padding-top)+9*var(--spacing))]"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-bash"><span><span>pip install kanishka-hf-topsis
</span></span></code></div></div></pre>

# 📂 Dataset Format

Your dataset must be a CSV file with the following columns:

<pre class="overflow-visible! px-0!" data-start="751" data-end="860"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(var(--sticky-padding-top)+9*var(--spacing))]"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre!"><span><span>text</span><span>,</span><span>label</span><span>
</span><span>I</span><span> love this movie,</span><span>1</span><span>
This film was terrible,</span><span>0</span><span>
Amazing acting and story,</span><span>1</span><span>
Worst movie ever,</span><span>0</span></span></code></div></div></pre>

# 🖥 Usage

Run from command line:

<pre class="overflow-visible! px-0!" data-start="962" data-end="1057"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(var(--sticky-padding-top)+9*var(--spacing))]"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-bash"><span><span>model-compare --models bert-base-uncased,distilbert-base-uncased --dataset data.csv
</span></span></code></div></div></pre>

# 🔎 Arguments

| Argument      | Description                              |
| ------------- | ---------------------------------------- |
| `--models`  | Comma-separated Hugging Face model names |
| `--dataset` | Path to CSV dataset file                 |

# 📊 What It Does

For each model, the tool:

1. Downloads model from Hugging Face
2. Runs inference on dataset
3. Calculates:
   * Accuracy
   * F1 Score
   * Inference Time (ms)
   * Model Size (MB)
4. Applies TOPSIS ranking
5. Displays ranked models

# 💡 Example Output

Final Ranking:

Model                     Accuracy   F1_Score   Time_ms   Size_MB   TOPSIS_Score   Rank
---------------------------------------------------------------------------------------

bert-base-uncased         0.89       0.88       1250      420       0.61           1
distilbert-base-uncased   0.87       0.86       780       250       0.55           2

# ⚡ Requirements

* Python ≥ 3.8
* Internet connection (for downloading models)
* Torch installed

# 🧠 Method Used

This tool uses the **TOPSIS (Technique for Order Preference by Similarity to Ideal Solution)** method to select the best model based on multiple weighted criteria.

# 🏆 Author

Kanishka Rani

Computer Science Engineering
