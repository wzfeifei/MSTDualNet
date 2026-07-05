# MSTDualNet

This repository contains the source code for the manuscript:

**MSTDualNet: Multi-Scale State-Space Dual-Branch Network for Electroencephalography-Based Motor Imagery Decoding**

## Overview

MSTDualNet is a multi-scale state-space dual-branch network for within-subject binary MI-EEG decoding. The repository provides the proposed model implementation and the scripts used for chronological-order and five-fold cross-validation experiments.

## Files

- `MSTDualNet.py`: implementation of the proposed MSTDualNet model.
- `MSTDualNet_CO.py`: training and evaluation script for the chronological-order protocol.
- `MSTDualNet_CV.py`: training and evaluation script for the five-fold cross-validation protocol.
- `utils/`: required utility functions for data loading, training, logging, and evaluation.

## Datasets

The experiments use public MI-EEG datasets available through the MOABB benchmark interface:

- BNCI2014001
- BNCI2014002
- BNCI2015001

The datasets can be downloaded automatically by MOABB during execution.

## Main experimental settings

- Task: within-subject binary MI-EEG decoding.
- Preprocessing: 4--40 Hz band-pass filtering using the MOABB pipeline.
- BNCI2014001: 4-s trials, 250 Hz.
- BNCI2014002 and BNCI2015001: 5-s trials, 512 Hz.
- CO protocol: chronological 80% training / 20% testing split.
- CV protocol: chronological five-fold cross-validation.
- Euclidean Alignment is estimated from training trials only within each split or fold and then applied to the corresponding training and test trials.


## Usage

Run chronological-order training:

```bash
python MSTDualNet_CO.py --datasets BNCI2014001 --backbones MSTDualNet --ablation full
```

Run five-fold cross-validation:

```bash
python MSTDualNet_CV.py --datasets BNCI2014001 --backbones MSTDualNet --ablation full
```

To run other datasets, replace `BNCI2014001` with `BNCI2014002` or `BNCI2015001`.

## Code scope

Only the source code necessary to implement MSTDualNet and reproduce the main experiments reported in the manuscript is included in this repository. 

## Citation

If you use this code, please cite the associated manuscript.
