```markdown
# ML for Healthcare — Project 2: Explainability & Interpretability


## Setup

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Install dependencies

```bash
uv sync --all-extras
```

### 3. Register the Jupyter kernel

```bash
uv run python -m ipykernel install --user --name ml4hc --display-name "ML4HC"
```

Then open each notebook and select the **"ML4HC"** kernel before running.

## Project Structure

```
src/ml_healthcare/
├── data_processing.py              # Part 1: heart data loading & preprocessing
├── data_processing_p2.py           # Part 2: chest X-ray data loading & preprocessing
├── part_1/
│   ├── data_exploration_and_analysis.ipynb   # Part 1 Q1: EDA
│   ├── logistic_lasso_regression.ipynb       # Part 1 Q2: Lasso
│   ├── multi_layer_perceptrons.ipynb         # Part 1 Q3: MLP + SHAP
│   ├── nams_implementation.py                # Part 1 Q4: NAM model (ported from TF)
│   └── nams.ipynb                            # Part 1 Q4: NAM training & visualization
└── part_2/
    ├── lightpneumonet.py                     # Part 2: CNN architecture
    ├── cnn.ipynb                             # Part 2 Q2: CNN training & evaluation
    ├── random_cnn.ipynb                      # Part 2 Q5: CNN retrained on random labels
    ├── data_exploration_and_analysis.ipynb   # Part 2 Q1: EDA
    └── integrated_gradients.ipynb            # Part 2 Q3/Q4/Q5: IG, Grad-CAM & sanity checks
```

## Running Order

**Part 1** notebooks can be run independently in any order.

**Part 2** has dependencies — follow this order:

1. **`cnn.ipynb`** — trains the CNN on true labels and saves weights to `part_2/artifacts/lightpneumonet.pt`
2. **`random_cnn.ipynb`** — trains the CNN on randomized labels and saves weights to `part_2/artifacts/lightpneumonet_random_labels.pt`
3. **`integrated_gradients.ipynb`** — loads both sets of weights and runs Integrated Gradients (Q3), Grad-CAM (Q4), and the data randomization test (Q5)

## Data

Both data processing modules contain a `DATA_DIR` variable at the top of the file that must be edited to point to your local data directory.

**Part 1** — edit `DATA_DIR` in `src/ml_healthcare/data_processing.py`

Expects:
```
<your_data_dir>/
├── heart.csv
└── splits_heart.csv
```

**Part 2** — edit `DATA_DIR` in `src/ml_healthcare/data_processing_p2.py`

Expects the standard Kaggle Chest X-Ray Images (Pneumonia) directory structure:
```
<your_data_dir>/chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```
Available on Kaggle or on the student cluster at `/home/[username]/ml4h_data/p2`.