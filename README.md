# Pointer Generator Transformer for Next Location Prediction

This repository contains the implementation of a Pointer Generator Transformer (PGT) for next-location prediction using mobile GPS trajectory data.

## Clone the Repository

```bash
git clone https://github.com/aetandrianwidyaraharjo/pgt_next_loc_pred.git
cd pgt_next_loc_pred
```

## Environment

The recommended workflow uses:

* **Google Colab** for data preprocessing
* **Vast.ai Virtual Machine** for model training and evaluation

## 1. Google Colab Setup

Use Google Colab for preprocessing. After cloning the repository, open the terminal and navigate to the project directory.

```bash
chmod +x setup_colab_pgt.sh
./setup_colab_pgt.sh
```

## 2. Dataset Preparation

There are three options for preparing the dataset depending on which stage of the preprocessing pipeline you want to start from.

### Option A: Start from Raw Mobile GPS Data

To reproduce the complete preprocessing pipeline, you will need the **raw mobile GPS dataset for Daerah Istimewa Yogyakarta (DIY)**.

Please contact the repository maintainer to request access to the raw dataset.

The preprocessing workflow starting from the raw GPS data is available in:

```text
preprocessing/02_psl_detection_all_diy.ipynb
```

This option is **not recommended** unless you need to reproduce the complete preprocessing pipeline because it is resource-intensive and may take several hours to complete.

### Option B: Start from Intermediate Processed Data

This is the recommended option if you want to run the preprocessing required for model training without processing the original raw GPS data.

Please contact the repository maintainer to obtain the intermediate processed dataset.

Create the following directory if it does not already exist:

```text
data/raw_diy_d90w10/
```

Place the following two files inside the directory:

```text
data/raw_diy_d90w10/
├── 10_filter_after_user_quality_DIY_slide_filteres.csv
└── 3_staypoints_fun_generate_trips.csv
```

After the files are available, run the next preprocessing step.

## 3. Run Preprocessing

In Google Colab, open the terminal, navigate to the project directory, and run:

```bash
python preprocessing/diy_prepro2.py --config config/preprocessing/diy_d90w10_eps20_prev7.yaml
```

The processed dataset will be generated in:

```text
data/diy_d90w10_eps20/processed/
```

All files generated in this directory are used for model training.

The expected data structure is:

```text
data/
├── raw_diy_d90w10/
│   ├── 10_filter_after_user_quality_DIY_slide_filteres.csv
│   └── 3_staypoints_fun_generate_trips.csv
└── diy_d90w10_eps20/
    └── processed/
        └── ...
```

### Option C: Use Fully Processed Training Data

If you want to skip preprocessing entirely, you can use the fully processed dataset that is ready for model training.

Please contact the repository maintainer to request access to this dataset.

Place the provided files in:

```text
data/diy_d90w10_eps20/processed/
```

After this, you can proceed directly to model training.

## 4. Vast.ai Setup for Model Training

Model training is recommended on a GPU-enabled virtual machine

After creating and connecting to your Vast.ai instance, clone the repository:

```bash
git clone https://github.com/aetandrianwidyaraharjo/pgt_next_loc_pred.git
cd pgt_next_loc_pred
```

Make the setup script executable and run it:

```bash
chmod +x setup_vastai.sh
./setup_vastai.sh
```

## 5. Train and Evaluate the Model

After the environment and processed dataset are ready, activate the Conda environment:

```bash
conda activate py39
```

Run model training and evaluation:

```bash
python standalone/pgt_traineval_v12.py --config config/diy/PGT_DIY_Prev7_NEW_tuned.yaml
```

The configuration file defines the dataset paths, model parameters, and training settings.


## Quick Start

If you already have the intermediate processed data, use the following workflow.

### Google Colab

```bash
git clone https://github.com/aetandrianwidyaraharjo/pgt_next_loc_pred.git
cd pgt_next_loc_pred

chmod +x setup_colab_pgt.sh
./setup_colab_pgt.sh

python preprocessing/diy_prepro2.py --config config/preprocessing/diy_d90w10_eps20_prev7.yaml
```

### Vast.ai

```bash
git clone https://github.com/aetandrianwidyaraharjo/pgt_next_loc_pred.git
cd pgt_next_loc_pred

chmod +x setup_vastai.sh
./setup_vastai.sh

conda activate py39

python standalone/pgt_traineval_v12.py --config config/diy/PGT_DIY_Prev7_NEW_tuned.yaml
```
