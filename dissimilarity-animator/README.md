# Dissimilarity for Nominal & Ordinal Variables — step-by-step animator

A small Python tool that shows, frame by frame, how a dissimilarity matrix is built for categorical data:

1. **Input data** – attributes colour-coded as nominal (blue) or ordinal (orange)
2. **Nominal attributes** – simple matching, `d(i,j) = (p - m) / p`, one pair at a time
3. **Ordinal attributes** – value → rank `r` → `z = (r - 1)/(M - 1)`, then `d(i,j) = |z_i - z_j|`
4. **Mixed attributes** – Gower's coefficient (average of the per-attribute dissimilarities, missing values skipped)

## Run it

```bash
pip install -r requirements.txt
python dissimilarity_animator.py            # opens a window: Prev / Play / Next buttons (or ← → and space)
```

## Other options

```bash
python dissimilarity_animator.py --save-frames frames   # every frame + 4 key frames as PNG
python dissimilarity_animator.py --gif demo.gif         # whole walk-through as a GIF
python dissimilarity_animator.py --print                # just print the three matrices

# your own data (missing values: blank or ?)
python dissimilarity_animator.py --csv sample_data.csv --id Student \
    --nominal Branch,Hostel \
    --ordinal "Grade=Low<Medium<High" \
    --ordinal "Attendance=Poor<Average<Good<Excellent"
```

Works best with up to ~12 objects (it's meant for learning, not big datasets).
