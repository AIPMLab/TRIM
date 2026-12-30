TRIM: mask-guided pooling of a frozen foundation model for MIBC vs NMIBC classification on bladder T2W MRI
=========================================================================================================

This repository contains the main pipeline of the paper:

    Dataset -> Preprocessing -> Frozen encoder (DINOv2-B) -> Mask-guided pooling (TMGPool)
            -> Classifier (centralised or FedAvg) -> Late fusion with tumour size (TRIM) -> Test

  * TMGPool = mask-guided pooling of a frozen DINOv2-B encoder (image only).
  * TRIM    = TMGPool + tumour size (late fusion). This is the final model.

Ablations and additional experiments of the paper are not included.


1. Repository layout
--------------------
  main.py              entry point (all steps)
  config.py            all paths and hyper-parameters
  requirements.txt     Python packages
  data/cases_template.csv   example of the input table
  trim/preprocess.py   step 1  resampling, normalisation, tumour split, 100 mm crop, slice filter
  trim/encoder.py      step 2  frozen DINOv2-B (ViT-B/14) features for every tumour slice
  trim/pooling.py      step 3  mask-guided pooling: CLS + tumour + rim 0-3 mm + rim 3-6 mm + outside
  trim/splits.py       patient-level 5-fold CV and leave-one-centre-out (LOCO)
  trim/probe.py        step 4a centralised class-balanced L2 logistic regression
  trim/fedavg.py       step 4b federated training: federated standardisation + FedAvg
  trim/fusion.py       step 5  size-only baseline and TRIM late fusion
  trim/metrics.py      step 6  AUC, patient-level bootstrap CI, DeLong test, threshold metrics


2. Installation
---------------
  Python 3.10 or newer. A GPU is recommended for step 2 only (a few minutes); all other steps run on CPU.

      pip install -r requirements.txt

  The DINOv2-B weights are downloaded automatically from torch.hub (facebookresearch/dinov2) on first use.
  On Google Colab, upload or clone the repository and run the same commands with "!" in front.


3. Data
-------
  We use the public FedBCa dataset (T2-weighted bladder MRI from 4 hospitals with radiologist tumour masks).
  Download it from the dataset authors; it is not redistributed here.

  Create data/cases.csv with one row per TUMOUR (see data/cases_template.csv). In FedBCa every tumour has
  its own mask file; a patient with two tumours has two rows with the same image_path:

      center,patient_id,tumor_id,image_path,mask_path,label
      Center1,1,Center1_1,data/FedBCa/Center1/T2WI/1.nii.gz,data/FedBCa/Center1/Annotation/1.nii.gz,1

  * center      hospital name (each hospital is one federated client)
  * image_path  T2W volume (any format SimpleITK reads, e.g. .nii.gz)
  * mask_path   tumour mask on the same grid as the image (non-zero = tumour)
  * tumor_id    optional unique name of the tumour
  * label       1 = MIBC, 0 = NMIBC (per tumour)
  Splits: if splits/folds_5cv.csv exists (columns patient_id, fold) it is used; otherwise patient-level
  folds are created automatically.


4. How to run
-------------
  Run everything (preprocessing, features, and the four trainings) with one command:

      python main.py all

  or step by step:

      python main.py preprocess                          # step 1 -> processed/
      python main.py extract                             # steps 2-3 -> features/dinov2_b_regions.npz
      python main.py train --mode central --scheme cv    # 5-fold CV, centralised training
      python main.py train --mode central --scheme loco  # train on 3 hospitals, test on the 4th
      python main.py train --mode fedavg  --scheme cv    # 5-fold CV, federated training (FedAvg)
      python main.py train --mode fedavg  --scheme loco  # federated, unseen hospital

  Optional baseline: add  --descriptor global  to use CLS + the mean of all patches (global pooling)
  instead of mask-guided pooling.

  Steps 1 and 2 only need to run once; "train" reuses their outputs.


5. Outputs
----------
  results/<mode>_<scheme>_<descriptor>/predictions.csv   one row per test tumour:
          tumor_id, centre, label, fold, p_img (TMGPool), p_size (size only), p_trim (TRIM)
  results/<mode>_<scheme>_<descriptor>/metrics.json      AUC, CI, threshold metrics, DeLong p-values,
                                                         chosen C / FedAvg round per split


6. Reference results (paper, FedBCa, 221 patients, 275 tumours, 85 MIBC)
------------------------------------------------------------------------
  5-fold CV, central:   TMGPool AUC 0.867 (95% CI 0.816-0.916), TRIM AUC 0.881
  LOCO, central:        TMGPool AUC 0.855, TRIM AUC 0.876

  Note: frozen-encoder features depend slightly on the software environment (PyTorch / DINOv2 hub
  version). In our tests, re-extracting the features in a new environment changed the AUC by about 0.01,
  which is within the confidence interval. Differences of this size should not be read as real effects.


7. Citation and licence
-----------------------
  Citation: [add the paper reference here]
  Licence:  [add a licence]
  The FedBCa data and the DINOv2 weights are subject to their own licences.
