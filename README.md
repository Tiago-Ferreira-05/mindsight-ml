# MindSight stress classifier

We trained two models to recognise stress from heart rate and skin conductance, the two signals
our wristband prototype measures. On the public WESAD dataset, tested on people the models had
never seen, both reached a ROC-AUC of 0.89.

<img src="results/plots/roc_curve.png" width="480" alt="ROC curves of both models on WESAD, with an area of 0.893 each">

These results come from WESAD, not from users of our wristband. On a recording from our own
prototype, the model marked 99.6% of the windows as stress. Our sensor's scale differs from the
one used in WESAD, and the model has no personal baseline to compare against yet. It is a student
prototype, not a medical device.

MindSight was a course project (PIC, team 11) at Instituto Superior Técnico by António Primitivo,
Fabian Rodrigues, Manuel Pereira, Ricardo Rocha, Tomás Esteves and Tiago Ferreira.

## The whole project

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture_dark.png">
  <img src="docs/architecture_light.png" alt="The wristband sends heart rate and skin conductance to the phone app over Bluetooth. The app sends one minute of readings over Wi-Fi to the server in this repository, which computes 14 features, runs a Random Forest and an SVM, and returns a stress probability and a signal quality.">
</picture>

An ESP32 in the wristband reads heart rate from a MAX30102 optical sensor and skin conductance
from a Grove GSR sensor. The phone app collects the readings and sends them to a computer on the
same network, one minute at a time. The server there scores each minute with both models and
returns the weighted average.

The band also has a motion sensor. It is used in preprocessing, to separate changes in the signals
from ordinary movement, so motion is not an input to the models. That step, the firmware and the
app are not in this repository.

## Results

WESAD has wrist recordings of 15 people at rest, watching funny clips, and doing a stressful task.
We cut them into 1104 windows of 60 seconds and described each window with 14 features, such as
the mean heart rate and the slope of the skin conductance. For each person, we trained on the
other 14 and tested on that person.

| | Random Forest | SVM |
|---|---|---|
| ROC-AUC | 0.893 | 0.893 |
| F1 for stress | 0.73 | 0.73 |
| Precision | 0.68 | 0.65 |
| Recall | 0.79 | 0.83 |
| Accuracy | 0.82 | 0.81 |

About 30% of the windows are stress, so a model that always answers "no stress" would already get
an accuracy of 0.70. Its recall would be zero.

![ROC-AUC and F1 for each of the 15 participants](results/plots/per_subject.png)

Within one person, the models usually rank stressed windows above calm ones: the median ROC-AUC
per person is 0.97 for the Random Forest and 0.95 for the SVM. People have different resting
levels, though, and one shared threshold fails some of them. For participant S14, the Random
Forest reaches a ROC-AUC of 0.98 but an F1 of only 0.09. A baseline measured for each user is
therefore the next step, and it is not built yet.

### Limitations

- WESAD has only 15 participants, recorded in a lab.
- We chose the threshold on the same held-out predictions we score, so F1, precision and recall
  are slightly optimistic. ROC-AUC does not depend on the threshold.
- The classifier does not work on our own sensor yet, as described above.

## Try it

You need Python 3.10. Run every command from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m mindsight.serving.ingest_cli data/sample/synthetic_session.csv
```

The sample is 15 minutes of made-up signals (calm, aroused, calm), created by
`tools/make_synthetic_session.py`. It shows that the code runs and says nothing about accuracy.
You should see 29 windows, 11 of them marked as stress. We do not publish real recordings, because
they are biometric data.

To classify your own recording, use a CSV with the columns `batch_id`, `timestamp_leitura` (Unix
time in milliseconds), `bpm` and `eda` (raw 12-bit reading from the Grove GSR sensor).

## How it works

```
wristband -> phone app -> local server on a PC -> stress report -> phone app
```

The app sends one minute of readings at a time to a server on the same Wi-Fi network, and the
server answers with a stress probability and a signal quality label. Training and live use share
the same feature code, and we average the WESAD signals to one value per second, as the wristband
does.

| Path | Contents |
|---|---|
| `mindsight/features.py`, `config.py`, `convert.py`, `quality.py` | Features, settings, unit conversion and signal checks, shared by training and live use |
| `mindsight/training/` | From WESAD to trained models, metrics and plots |
| `mindsight/serving/` | From a wristband recording to a stress label |
| `mindsight/service/` | Local server, and an earlier version that used Firebase |
| `tools/` | Scripts to plot and check signals |
| `models/`, `results/` | Trained models, metrics and plots |

### Run the local server

```bash
python -m mindsight.service.local_server
```

In a second terminal, send it the sample recording:

```bash
source .venv/bin/activate
python -m tools.replay_to_local data/sample/synthetic_session.csv
```

The server accepts requests from any device on your network and has no password by default. The
[service README](mindsight/service/README.md) covers settings, the Firebase version and
maintenance, and [APP_INTEGRATION.md](APP_INTEGRATION.md) describes what the app sends and
receives.

### Check signal quality

```bash
python tools/inspect_hr.py data/sample/synthetic_session.csv --save hr_quality.png
python tools/inspect_eda_real.py data/sample/synthetic_session.csv --save eda.png
```

### Train the models again

Download WESAD (link below, or a copy on Kaggle) and put the participant folders in `data/raw/WESAD/`.

```bash
python -m mindsight.training.preprocess_wesad data/raw/WESAD   # build the feature table
python -m mindsight.training.validate --save                   # test on unseen people, save models and metrics
python -m mindsight.training.evaluate                          # choose thresholds and draw the plots
```

`evaluate` tries more thresholds than `validate`, so its confusion matrices differ from
`results/metrics.json` by a few windows. Two optional scripts, `mindsight.training.train` and
`mindsight.training.ablate`, run a slower parameter search and measure how much the skin
conductance features matter.

## Data and terms of use

The models are trained on [WESAD](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html),
which may be used for scientific, non-commercial purposes with credit to its authors. We used a
copy hosted on Kaggle. The dataset is not included here.

> P. Schmidt, A. Reiss, R. Duerichen, C. Marberger and K. Van Laerhoven. "Introducing WESAD, a
> Multimodal Dataset for Wearable Stress and Affect Detection." ICMI 2018.
> [doi:10.1145/3242969.3242985](https://doi.org/10.1145/3242969.3242985)
