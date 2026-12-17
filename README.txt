ARRAY-D-26-78235 | Reduced experiments, not a full-system checkpoint
Inputs
1. Download version 1 from https://data.mendeley.com/datasets/zfv4jj7855/1 and put TomatoDataset.zip one directory above the scripts. SHA256 5a2182a17a995dbc4c08a78611901ad3b28920eb29225858d83d394177f06c1f. The exact split is split.csv. Class order healthy, early blight, leaf mold, Septoria, yellow curl.
2. Download the full ZIP from https://data.mendeley.com/public-api/zip/s96sc8sh6y/download/1 as prog.zip next to the scripts. The analysis reads dataset_Final. Verify the label order in data.yaml before interpreting results. Severity codes 0, 1, 2 mean initial, intermediate, advanced. This is a cross-sectional secondary study, not longitudinal tracking. The supplied severity.csv records the exact repartition.
3. Download https://download.pytorch.org/models/swin_t-704ceda3.pth as swin.pth. SHA256 704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b.
4. Install Python 3.12 and CPU torch 2.8.0, torchvision 0.23.0, then pip install -r requirements.txt.
Run from a clean copy, preserving originals. Set OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1. No commercial or cloud resources required.
python prep.py
python embed.py split
python embed.py severity
python fit.py split
python fit.py severity
python controls.py
python extra.py
python localize.py
python scale.py
python cost.py
python verify.py
python results.py
Prediction arrays use the test rows in manifest order. Each .npz contains p, selected epoch, validation F1, log and seconds. The *.pth files are seed-42 module state dictionaries for Model(grid=2), with inactive untrained branches. Use only out for split42 and grade for severity42. The auxiliary wide and nominal runs save probabilities, not checkpoints. No raw images or downloaded pretrained weights are redistributed.
The earlier benchmark directory retains the scripts for archive-level screening, baseline controls and sensor summaries. Use its README separately. Source references [22]–[24] correspond to the supplied paper. Add the reference [25] from Section 4.6 to the bibliography. The Word report is fixed to this run. Do not substitute new results without updating the report.
Scope
model.py implements visual, gated sensor, ordinal and causal paths. options.py implements synchronization-input encoding, optional predicted region feature pooling and change loss. It expects aligned observations and externally fitted leaf-mask and lesion networks. These were not available or trained. verify.py performs only tensor-level smoke checks. The sensor, temporal, detector and deployment modules have no validated accuracy here. The code is not a complete implementation of every stage of Algorithm 1.
