# CNN for Eye State Classification (Awake vs Sleepy)

##  Overview

This project implements a **Convolutional Neural Network (CNN)** for binary classification of eye images into two classes:

* **Awake**
* **Sleepy**

The goal is to detect driver drowsiness based on eye state, which can be applied in **driver safety systems** and fatigue monitoring.

---

##  Dataset

This project uses the MRL Eye Dataset available on Kaggle:

https://www.kaggle.com/datasets/akashshingha850/mrl-eye-dataset

### Description

* Infrared eye images
* Two classes: *Awake* and *Sleepy*
* Dataset is **balanced** across classes
* Images captured under varying lighting conditions and sensors

### Usage

1. Download the dataset from the link above
2. Organize it into the following structure:

```
data/
├── train/
├── val/
├── test/
```

3. Update the `main_path` variable in the script if needed:

```python
main_path = './data/'
```

---

### Attribution

- Dataset: MRL Eye Dataset (Kaggle)
- Source: https://www.kaggle.com/datasets/akashshingha850/mrl-eye-dataset
- License: MIT License

All credit belongs to the original dataset creators.

---

##  Model Architecture

The model is a **CNN with ~434k parameters**, structured as follows:

* Input: 84×84 RGB images
* 3 convolutional blocks:

  * Conv2D → BatchNorm → MaxPooling
* Dropout (p = 0.5)
* Fully connected layer (64 neurons)
* Output layer (sigmoid activation)

### Key design choices:

* **ReLU activation** for hidden layers
* **Sigmoid** for binary classification
* **Binary cross-entropy** loss
* **Adam optimizer**

---

##  Data Preprocessing

* Images resized to **84×84**

* Data augmentation (applied during training):

  * Random rotation
  * Horizontal flip
  * Random zoom

* **Batch normalization** used to stabilize training

* Dataset verified to be **balanced**, no reweighting needed

---

##  Overfitting Prevention

* **Dropout layer (p = 0.5)**
* **Early stopping** based on validation accuracy

These techniques improve generalization and prevent overfitting.

---

##  Results

The model achieves **high performance on the test set**:

* Accuracy: **~98.95%**
* Precision: **~99.14%**
* Recall: **~98.72%**
* Specificity: **~99.16%**
* F1-score: **~98.93%**
* Balanced Accuracy: **~98.94%**

 *Training curves (accuracy & loss):*
![Training Curves](./figures/krive_treniranja.png)

 *Confusion Matrix (test set):*
![Confusion Matrix](./figures/kofuziona_matrica_test.png)

---

##  Model Behavior

* Performs well on:

  * Clearly open eyes
  * Fully closed eyes

* Struggles with:

  * Partially open eyes
  * Occlusions (glasses, reflections, eyelashes)


---

##  How to Run

1. Install required dependencies:

```bash
pip install tensorflow matplotlib numpy pandas scikit-learn
```

2. Download and prepare the dataset (see Dataset section)

3. Run the script:

```bash
python projekat1_nm.py
```

The script will:

* Load the dataset
* Train the CNN
* Evaluate performance
* Generate plots and metrics

---

## Tools & Technologies

* Python
* TensorFlow / Keras
* NumPy, Matplotlib
* Scikit-learn

---

## Key Takeaways

* CNN achieves **high accuracy on balanced image dataset**
* Data augmentation significantly improves generalization
* Dropout and early stopping effectively prevent overfitting
* Model performance is limited mainly by **ambiguous visual cases**

---

## Possible Improvements

* Use transfer learning (e.g., pretrained CNNs)
* Optimize hyperparameters
* Test on real-time video input
* Deploy on embedded/edge systems

---

## Author

* Vasilije Nikčević
* University of Belgrade, School of Electrical Engineering
