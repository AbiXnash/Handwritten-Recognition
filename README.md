# Handwritten Digit Recognition

An ensemble of convolutional networks for the [MNIST](http://yann.lecun.com/exdb/mnist/) handwritten digits (0–9),
written with Keras. Four models are trained separately, then combined by averaging, majority voting, or a learned
"super learner".

## Models

| File | Model |
|------|-------|
| `vgg16.py` | VGG16-style CNN |
| `resnet164.py` | ResNet-164 |
| `mobilenet.py` | MobileNet |
| `wide_resnet_28_10.py` | Wide ResNet 28-10 |
| `super_learner.py` | A small 1-D conv network that learns how to combine the four models' predictions |
| `base_model.py` | Shared base class: compile, fit (with or without augmentation), save, load |
| `train.py` | Shared training loop and command-line options |
| `evaluate.py` | Evaluates each model and the ensembles |
| `utils.py` | Loads and normalises MNIST (via `keras.datasets`), augmentation generators, training plots |

## Run it

Needs Python 3 with Keras 2 (TensorFlow backend), NumPy and Matplotlib. MNIST is downloaded by Keras on first use.

```bash
pip install tensorflow keras numpy matplotlib
mkdir -p models images predictions
```

Train each model (weights go to `models/<Model>.h5`, the architecture and training plots to `images/`):

```bash
python vgg16.py --epochs 10 --batch_size 64
python resnet164.py
python mobilenet.py
python wide_resnet_28_10.py
python super_learner.py
```

Options for every model: `--epochs`, `--batch_size`, `--data_augmentation 0|1`, `--load_weights 0|1`,
`--save_model_and_weights 0|1`, `--plot_training_progress 0|1`, `--save_model_to_image 0|1`, and paths for the
weights, model image and plot.

Evaluate each model and the ensembles (`--dataset 0` train, `1` validation, `2` test):

```bash
python evaluate.py --dataset 2
```

Predictions are cached in `predictions/` so later runs are faster.

The code uses older Keras APIs (`keras.utils.np_utils`, `fit_generator`), so a recent TensorFlow may need small
changes.

## Licence

MIT, see [LICENSE](LICENSE).
