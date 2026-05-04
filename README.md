# 🩺 Diabetes Prediction — Decision Tree Classifier (C++)

A diabetes prediction system built from scratch in C++ using a Decision Tree classifier. The model is trained on real patient data and can interactively diagnose new patients through a command-line interface.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Compilation](#compilation)
  - [Running](#running)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Example Output](#example-output)
- [Input Features](#input-features)
- [Limitations](#limitations)

---

## Overview

This project implements a Decision Tree classifier entirely in C++ — no machine learning libraries required. It reads a diabetes dataset, trains a tree using information gain (entropy-based splitting), evaluates accuracy on a test set, saves and reloads the model, and then provides an interactive patient diagnosis tool.

---

## Features

- ✅ Decision Tree built from scratch (no ML libraries)
- ✅ Entropy & Information Gain for optimal splitting
- ✅ Train/test split with shuffling
- ✅ Model persistence — save and load the tree to/from a text file
- ✅ BMI auto-calculation from height and weight
- ✅ Interactive CLI diagnosis for new patients
- ✅ Configurable max depth and minimum samples per leaf

---

## Dataset

The model expects a CSV file named `diabetes.csv` in the working directory.

**Compatible dataset:** [Diabetes Prediction Dataset on Kaggle](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset)

### Expected CSV columns (in order):

| Index | Column            | Type        |
|-------|-------------------|-------------|
| 0     | gender            | Male/Female |
| 1     | age               | float       |
| 2     | hypertension      | 0 or 1      |
| 3     | heart_disease     | 0 or 1      |
| 4     | smoking_history   | categorical |
| 5     | bmi               | float       |
| 6     | HbA1c_level       | float       |
| 7     | blood_glucose_level | int       |
| 8     | diabetes          | 0 or 1 (label) |

The `smoking_history` column accepts: `never`, `former`, `current`, `ever`, `not current`.

---

## Getting Started

### Prerequisites

- A C++11 (or later) compatible compiler: `g++`, `clang++`, or MSVC

### Compilation

```bash
g++ -std=c++11 -O2 -o diabetes_predictor main.cpp
```

### Running

```bash
./diabetes_predictor
```

Make sure `diabetes.csv` is in the same directory as the executable.

---

## How It Works

1. **Load Data** — reads and parses `diabetes.csv`, encoding categorical features numerically.
2. **Split** — randomly shuffles and splits data into 80% training / 20% testing.
3. **Train** — recursively builds a decision tree using the best feature/threshold split at each node (maximizing information gain).
4. **Evaluate** — predicts on the test set and prints accuracy.
5. **Save/Load** — serializes the tree to `model.txt` and reloads it.
6. **Diagnose** — prompts the user for patient info and predicts diabetes risk.

### Tree Parameters

| Parameter    | Default | Description                          |
|--------------|---------|--------------------------------------|
| `max_depth`  | 10      | Maximum depth of the tree            |
| `min_samples`| 5       | Minimum samples required to split    |

---

## Project Structure

```
.
├── main.cpp          # All source code
├── diabetes.csv      # Dataset (download separately)
├── model.txt         # Saved tree (generated at runtime)
└── README.md
```

---

## Example Output

```
Loading data...
Training decision tree...
Training complete!
Model saved!
Model loaded!
Making predictions...
Accuracy: 96.42%

--- Patient Diagnosis ---
Enter Gender (1=Male, 0=Female): 1
Enter Age: 45
Do you have Hypertension? (1=Yes, 0=No): 0
Do you have Heart Disease? (1=Yes, 0=No): 0
Smoking History (0=Never, 1=Former, 2=Current, 3=Ever, 4=Not Current): 1
Enter your height (cm): 175
Enter your weight (kg): 85
Enter HbA1c Level (e.g. 6.5): 6.2
Enter Blood Glucose Level (mg/dL): 140

--- Result ---
✓ No Diabetes detected.
```

---

## Input Features

When using the interactive diagnosis tool, you will be asked for:

| Prompt                  | Expected Input                                    |
|-------------------------|---------------------------------------------------|
| Gender                  | `1` = Male, `0` = Female                         |
| Age                     | Numeric (e.g. `45`)                              |
| Hypertension            | `1` = Yes, `0` = No                              |
| Heart Disease           | `1` = Yes, `0` = No                              |
| Smoking History         | `0`=Never, `1`=Former, `2`=Current, `3`=Ever, `4`=Not Current |
| Height (cm)             | e.g. `175`                                       |
| Weight (kg)             | e.g. `80` — BMI is calculated automatically      |
| HbA1c Level             | e.g. `6.5`                                       |
| Blood Glucose (mg/dL)   | e.g. `140`                                       |

---

## Limitations

- ⚠️ This tool is for **educational purposes only** and should **not** be used for real medical diagnosis.
- The model's accuracy depends heavily on the quality and size of the training dataset.
- No pruning is implemented; the tree may overfit on small datasets.
- Feature importance and visualization are not included.

---

## License

This project is open source and available under the [MIT License](LICENSE).
