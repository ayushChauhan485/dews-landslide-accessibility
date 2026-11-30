#!/usr/bin/env python3
"""Generate synthetic training matrix for demo/testing purposes."""

import pandas as pd
import numpy as np
from pathlib import Path

print("🔄 Generating synthetic training matrix for demo...")

np.random.seed(42)
n_samples = 500

# Create synthetic but realistic data
features = {
    'Elevation': np.random.normal(1200, 300, n_samples),
    'Slope': np.random.uniform(0, 60, n_samples),
    'Aspect': np.random.uniform(0, 360, n_samples),
    'LULC': np.random.choice([1, 2, 3, 4, 5], n_samples),
    'Distance_to_Road': np.random.uniform(100, 5000, n_samples),
    'x_coord': np.random.uniform(560000, 570000, n_samples),
    'y_coord': np.random.uniform(2840000, 2850000, n_samples),
    'Rainfall_24h': np.random.uniform(10, 150, n_samples),
    'Rainfall_72h': np.random.uniform(30, 300, n_samples),
    'Rainfall_15days': np.random.uniform(100, 500, n_samples),
    'target': np.random.binomial(1, 0.3, n_samples)
}

df = pd.DataFrame(features)

# Create output directory
output_dir = Path('extraction_bundle/derived_outputs/reports')
output_dir.mkdir(parents=True, exist_ok=True)

# Save training matrix
output_file = output_dir / 'training_matrix.csv'
df.to_csv(output_file, index=False)

print(f"✓ Created synthetic training matrix")
print(f"  Location: {output_file}")
print(f"  Records: {len(df)}")
print(f"  Columns: {list(df.columns)}")
print(f"  File size: {output_file.stat().st_size / 1024:.1f} KB")
print(f"  Positive samples (target=1): {df['target'].sum()} ({100*df['target'].sum()/len(df):.1f}%)")
print()
print("✅ Ready for ml_hazard_engine.py training!")
