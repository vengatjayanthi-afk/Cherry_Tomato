ARRAY-D-26-78235 | Section 4 public-data benchmark
This package reproduces the four ExtraTrees controls, not the proposed multimodal model. No private observations or inferred severity grades were used.
Source [22] https://doi.org/10.17632/ffgp73gfsr.1 (metadata only)
Source [23] https://doi.org/10.17632/zfv4jj7855.1
Source [24] https://www.kaggle.com/datasets/andresaftari/moniflora-backup-rtdb
Use Python 3.12, pip install -r requirements.txt. Run in a new directory to retain the original measurements.
The included inventory.csv and X.npy allow offline replication of training without raw images. The row order is shared. Run python train.py with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1. Runs replace prediction and timing outputs. Seed order is 42,123,2024,2025,2026. Probability columns in pred.npz correspond to 0 healthy, 1 early blight, 2 leaf mold, 3 Septoria, 4 tomato yellow leaf curl virus. Row order follows split.csv filtered on test. Confidence and predicted classes in test_predictions.csv are based on mean probabilities.
For raw replication download the outer ZIP as bulk.zip from https://data.mendeley.com/public-api/zip/zfv4jj7855/download/1 and the Kaggle ZIP as sensor.zip from https://www.kaggle.com/api/v1/datasets/download/andresaftari/moniflora-backup-rtdb
Run python inspectdata.py (extracts and verifies TomatoDataset.zip), python extract.py, python train.py, python analysis.py and python timing.py in order. Wall times vary by machine. The Word manuscript is a fixed account of the supplied measurements. Do not transfer its numbers to another run or model. Hash grouping screens similar images but cannot guarantee plant independence.
