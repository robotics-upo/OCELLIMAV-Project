---
venue: ICRA
year: 2019
repo: robotics-upo__OCELLIMAV-Project
url: https://github.com/robotics-upo/OCELLIMAV-Project
commit: 21a917c
paper: Bioinspired Direct Visual Estimation of Attitude Rates with Very Low Resolution Images using Deep Networks
languages: Python 2, C++
ros: ROS 1 Kinetic (geometric baseline only)
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/{criterion.txt,demo_criterion.txt,evaluate.py,ocelli_data.py,export_text.py,probe_data.py,fetch_data.sh,run_demo.sh,run_full.sh,run_geometry.sh}
base_image: ubuntu:16.04
gpu_required: "no"
data: "downloaded: the 11 test sets of the paper, 0.9 GB, robotics.upo.es; the offline demo uses the two bundled text files"
demo: released real_model.hdf5 on the two bundled text files (not the paper's test sets), plus 500 rows of the geometric node; the full run on the paper's test sets is docker/run_full.sh
run_command: docker build -t ocellimav:demo . && docker run --rm --init --network none ocellimav:demo
result: success
result_detail: "Table I reproduced by inference with the released networks, MSE ours/paper: synthetic outdoor 0.0340/0.034, indoor 0.0435/0.044, porch 0.0428/0.044; real outdoor 0.1707/0.171, indoor 0.2283/0.228. Fig. 7 not fully reproduced: network z-axis RMSE 0.580 vs 0.453; geometric baseline 3.2-3.5 rad/s as released vs 0.82-0.95"
fixes: "fine_tune_testing.py calls an undefined variable (model), corrected in docker/evaluate.py without plots; synthetic test script recovered from the git history; only levmar of nonlinear_optimization is installed, so package.xml of the baseline must name it; ROS_MASTER_URI set without roscore; second baseline binary with the uninitialised vector x set to zero"
image_size: 1.24 GB
build_minutes: 2
work_minutes: 20
date: "2026-12-29"
---

## Summary

The repository releases two trained CNN-BiGRU networks that estimate three angular rates from three 10x8 pixel cameras.
We ran them, without any training, on the 11 test sets the authors name. All five values of Table I are reproduced (largest
difference 2.7 %), and the network error is 4 to 18 times below that of a trivial predictor. The comparison
with the geometric method (Fig. 7) is not reproduced.

## Repository

- **No licence file.** No data were added to the replication files; the test sets are fetched from the authors' server.
- Paper: DOI 10.1109/ICRA.2019.8794057, read from the authors' group server, https://robotics.upo.es/papers/icra19ocelli.pdf.
- `models/`: the two networks; the files record Keras 2.1.2, so that version was used (the README says 2.0), with Theano 0.9.0, Python 2.7.
- `scripts/`: `simulation_testing.py` and `simulation_training.py`, named in the README, were deleted in the last commits (21a917c, 560c7f4). `ocellimav.py` replaces them; it targets Python 3 and has the same metric and label axis change.
- `geometry_approach/`: ROS 1 node with a levmar optimiser. `BIAS_estimation/`: Kalman filter node, not evaluated.

**Training and test sets.** The nine synthetic test sets (12, 23, 44, 55, 72, 89, 101, 117, 126) and the two real ones (10, 14)
carry a "v" on the server and are absent from the lists in the training scripts. The nine synthetic sets add up to
27793 samples, exactly the number in the paper. This rests on the scripts; it cannot be proved from the weights.

## Steps

1. Read the paper and wrote `criterion.txt` before building. Primary: (A) the five MSE of Table I within 15 %; (B) network below
   two trivial predictors (always zero; mean rate of the set) in each scenario. Secondary, read from the bars of Fig. 7: (C) network
   RMSE within 10 %, (D) geometric RMSE within 15 %. Success needs A and B. The file notes, before any run, that Fig. 7 and
   Table I disagree for the real indoor set (0.184 against 0.228).
2. Downloaded only the 11 test sets. The 14 GB of original data were not touched. The `.npz` files were opened only in the container, with `allow_pickle=False`.
3. Build errors: pip could not replace the system PyYAML (left as it is); `Could not find the required component 'levmar'`,
   because we install only `levmar` and `package.xml` names `splm`, another package of the same repository (changed in the container's copy).
   This comes from our choice: with the complete `nonlinear_optimization` repository, as the README asks, catkin finds the right order (see "Test of this branch").
4. `fine_tune_testing.py` loads `real_model` but calls `model.evaluate` and `model.predict` (lines 31, 32, 36), so it cannot run. `docker/evaluate.py` repeats its metric without plots.
5. First full run: the network part finished; the geometric node aborted (`ROS_MASTER_URI is not defined`). Variable set, full run repeated; network results identical.
6. The baseline never initialises its measurement vector (`ocelliopt.hpp:72`, `double *x = new double[n];`), which levmar reads. We ran the released code and a second binary with `x` set to zero.

## Result

Table I, mean of the three axes, (rad/s)^2. The samples of the three synthetic sets of a scenario are pooled.

| Scenario | Samples | x | y | z | Mean MSE | Paper | Best trivial |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Synthetic outdoor | 10017 | 0.0369 | 0.0266 | 0.0385 | **0.0340** | 0.034 | 0.6218 |
| Synthetic indoor | 8931 | 0.0451 | 0.0236 | 0.0617 | **0.0435** | 0.044 | 0.5316 |
| Synthetic porch | 8845 | 0.0448 | 0.0265 | 0.0571 | **0.0428** | 0.044 | 0.6310 |
| Real outdoor | 5501 | 0.1440 | 0.1639 | 0.2042 | **0.1707** | 0.171 | 1.1206 |
| Real indoor | 6318 | 0.1909 | 0.1573 | 0.3365 | **0.2283** | 0.228 | 0.9345 |

Averaging the three sets instead of pooling gives 0.034, 0.044, 0.044 and the paper's SEM (0.003, 0.004, 0.004); pooled SEM are 0.0015 to 0.0022.

Fig. 7, real indoor set, RMSE in rad/s (paper values read from the bars, about ±0.01):

| Method | x | y | z | Check |
| --- | --- | --- | --- | --- |
| Network, paper | 0.437 | 0.396 | 0.453 | |
| Network, ours | 0.437 | 0.397 | 0.580 | C: FAIL (z) |
| Geometry, paper | 0.946 | 0.822 | 0.908 | |
| Geometry, released code | 3.317 | 3.501 | 3.169 | D: FAIL |
| Geometry, `x` set to zero | 1.255 | 1.206 | 2.031 | D: FAIL |
| Same, sign reversed (tried after seeing the result) | 0.755 | 0.639 | 0.678 | not a criterion |

- The z value of 0.580 agrees with Table I; the 0.453 in Fig. 7 does not. Why the figure differs is not known (a possible explanation is in the reviewer note).
- With `x` set to zero the estimate is anticorrelated with the gyro (-0.48, -0.69, -0.82), so a sign or frame-order convention probably differs between
  the node and the processed data. Even with the sign reversed, the network has the lower error on all axes, as the paper says.

Offline demo:

```
== data10.txt (bundled, not a test set of the paper), real_model.hdf5, n=3004
  [PASS] below both trivial predictors: 0.1662 < 0.1776
== data15.txt (bundled, not a test set of the paper), real_model.hdf5, n=4224
  [PASS] below both trivial predictors: 0.1833 < 0.2636
[demo] RESULT: PASS
```

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/robotics-upo__OCELLIMAV-Project.git
cd robotics-upo__OCELLIMAV-Project
docker build --progress=plain -t ocellimav:demo .
docker run --rm --init --network none ocellimav:demo     # offline demo, about 2 min
bash docker/fetch_data.sh <data>                                                     # 0.9 GB
mkdir -p <out>
docker run --rm --init --network none --user "$(id -u):$(id -g)" -v <data>:/data:ro -v <out>:/out \
  ocellimav:demo bash /opt/ocelli/docker/run_full.sh      # tables above
```

`<data>` and `<out>` are absolute paths. `<out>` receives predictions and labels of every set (`*_pred.npz`) and the output of the node (`geometry_*.csv`).

## Limitations / notes

- The default demo is a weak check. Its files match no frame we tested in the two real test sets, their origin is not documented, and they may be training data. They also follow another image and axis convention (see "Test of this branch"). On `data10.txt` the network is only 6 % better than
  predicting zero, and on the y axis it is worse in both files. The evidence for the paper is the full run.
- Inference only: training and fine-tuning were not run, so the training procedure is not verified.
- Fuller's method (Fig. 7; no code in the repository) and the bias experiment (Fig. 6) were not evaluated.
- The released geometric result depends on uninitialised memory and can change between builds.
- The error on real data is about 5 times that on synthetic data, as in the paper.
- There is no licence file, so no Docker image is published.

## Reviewer note (2026-12-29)

The MSE of all 11 test sets was recomputed from the saved predictions and labels and matches Table I (0.0340, 0.0435, 0.0428, 0.1707, 0.2283). A possible explanation of Fig. 7: its z value for the indoor set (0.453) is our z-axis RMSE on the **outdoor** set (0.452), while x and y (0.437, 0.396) are those of the indoor set, so the bar may come from the other set. This is our guess, not confirmed by the authors. The uninitialised vector of the baseline was confirmed in the source; the baseline errors were not recomputed. `success` refers to the network and Table I only.

## Test of this branch

2026-12-30, on a second computer (2 CPU cores, no GPU), with the image built from this branch. The two criterion files are unchanged.

- **Table I: the same values as above, in all digits printed.** They were also computed again from the saved predictions and the labels
  of the downloaded files with separate code: 0.0340, 0.0435, 0.0428, 0.1707, 0.2283.
- The unchanged `scripts/ocellimav.py --mode test` gives 0.1707 (set 10) and 0.2283 (set 14). For this we ran it in Python 2.7 with
  `print_function`, a stand-in for matplotlib, and links `data10.npz` and `data14.npz` to the `v` files.
- `scripts/fine_tune_testing.py` stops with `NameError: name 'model' is not defined`. With `real_model` in lines 32 and 36 it prints 0.1707.
- **Fig. 7, network.** No exchange of axes or signs explains the z bar: x and y agree, and every other pair has an error above 1 rad/s.
  Measured in the image of the PDF, the bar is at 0.453; our z error is 0.580 indoors and 0.452 outdoors.
- **Vector `x` of the geometric node.** `levmar` computes `e[i] = x[i] - hx[i]`, so it is used. Printed before each call, it was zero in
  the first call only. From the second call on it held numbers up to 170, left in memory by the first call. The estimates change completely:
  RMSE 3.317, 3.501, 3.169 as released and 1.255, 1.206, 2.031 with zeros. With `MALLOC_PERTURB_=1` the released program returns zero for all rows,
  and the version with zeros does not change.
- **Sign of the geometric estimate.** The node looks for the homography from the previous to the current image, so its rotation is
  the inverse of the camera rotation. This fits the negative correlations. With the sign reversed: 0.755, 0.639, 0.678.
- **Image convention of the bundled text files.** `data10.txt` and `data15.txt` differ from the `.npz` files. If the left and right images are turned by 180 degrees
  and the labels are taken as (y, -x, z), the network error falls from 0.166 to 0.111 and from 0.183 to 0.141. We found this by trying image
  turns and axis orders; the same choice was the best for both files. This explains part of the weak result of the offline demo.
- **Fig. 7, geometry, with the images turned in this way** (set 14, `x` = 0): 0.959, 0.849 (sign reversed) and 0.942 (sign as printed), against 0.946, 0.822, 0.908
  in the paper. We tried about a dozen variants, each with all signs and axis orders, and the correlation with the gyroscope is low for x and y (0.25, 0.28).
  So this can be chance, and criterion D stays FAIL.
- **Build order.** With the complete `nonlinear_optimization` repository, catkin orders levmar, splm, ocelli_optimizer, which is right. We checked
  the order only; that workspace was not built, because OpenCV is not in the image.
- `data/processing_data.py` line 110 uses `x`, which is not defined in the file. The README in `data/` describes `inputs_seq` with the newest frame first;
  the files and the script have the oldest first.
- Changes against the first version: the demo also runs the node with `x` = 0, `evaluate.py` prints the lines marked `info`, and `run_full.sh` has the run with turned images.
- Final test from a fresh clone of the branch, image built without cache in 70 s (1.23 GB): demo `PASS` in 78 s; full run in 2 min 8 s with A and B `PASS`,
  C and D `FAIL`, output identical to the run before.

Not checked: training and fine-tuning, Fuller's method, the bias experiment (Fig. 6), Fig. 5, the pre-processing of the original images, and if the test sets were really kept out of the training.
