# EEG-RSA: Brain-Model Representational Similarity Analysis Code

This repository contains the reproducible code and validated data for the representational similarity analysis (RSA) in the manuscript *Embedding brain-inspired visual attention for human-like and high-performance remote sensing object detection*.

## Directory Structure

```
├── RSM/                       # Final validated representational similarity matrices (CSV)
│   ├── rsm_EEG_*.csv          # EEG RSMs for four cortical regions (F/P/T/O)
│   ├── rsm_*_[layer].csv      # Baseline model RSMs
│   ├── rsm_*hva_[layer].csv   # GVA-embedded model RSMs
│   └── kept_pics_clean.txt    # Filtered valid stimulus list
├── scripts/
│   ├── RSA_final.py           # Corrected RSA calculation with label alignment check and stimulus-label permutation
│   ├── redraw_figure8.py      # Script to recalculate all RSA values and regenerate Figure 8
│   ├── EEG_RDM.py             # EEG RDM construction
│   ├── Model_RDM.py           # Model RDM construction
│   ├── Model_RSM_cosine.py    # Cosine-based RSM calculation
│   ├── group_EEG_RSM.py       # Group-level EEG RSM aggregation
│   └── grand_avg_erp.py       # Grand average ERP preprocessing
├── results/
│   ├── all_rsa_results_full.csv  # Full RSA results with raw and FDR-adjusted p-values
│   ├── all_rsa_full_summary.csv  # Integrated summary of all baseline/GVA/delta values
│   ├── figure8_tables/           # Individual RSA Excel tables for each model
│   └── figures/
│       └── Figure8_corrected_integrated.png  # Final corrected 5-row Figure 8
├── kept_pics.txt / kept_pics_clean.txt / all_pics.txt  # Stimulus filtering lists
└── requirements.txt           # Python dependencies
```

## Key Corrections (per reviewer comments)

1. **Label alignment verification**
   - All RSMs are explicitly parsed and checked for stimulus label matching before calculation.
   - Only file extension differences (.jpg/.png) exist; the final stimulus order is strictly aligned, with no label misalignment.
   - The script will terminate automatically if label mismatch is detected.

2. **Permutation logic correction**
   - Old implementation that directly shuffled RSM upper-triangular vectors has been removed.
   - Permutation now operates at the stimulus label level, preserving the full internal structure of each RSM, exactly matching the manuscript description.
   - 5000 permutation iterations are used for both raw RSA tests and paired gain tests.

3. **Figure 8 recalculation**
   - All delta values are strictly computed as `Δr = r_GVA - r_baseline` from validated final matrices.
   - All baseline/GVA heatmaps share a unified value range, and all change heatmaps share a separate unified range for direct visual comparison.
   - Every cell has been manually cross-checked to eliminate numerical inconsistencies.

## Reproduction Steps

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run corrected RSA calculation with permutation tests:
   ```bash
   python scripts/RSA_final.py
   ```

3. Regenerate all Figure 8 values and plots:
   ```bash
   python scripts/redraw_figure8.py
   ```

## Statistical Rules

- All inference is performed at the individual stimulus (trial) level.
- Benjamini–Hochberg FDR correction (α = 0.05) is applied separately to two pre-defined test families:
  1. Raw baseline/GVA RSA values
  2. Paired GVA-over-baseline gains
- Significance stars: `* p<0.05`, `** p<0.01`, `*** p<0.001`
- All empirical observed RSA values are statistically significant relative to the random-pairing null; null distribution values themselves cluster near zero as expected.
