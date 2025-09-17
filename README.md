# EE641 Homework 1: Multi-Scale Detection and Spatial Regression

**Name:** Yue Xu  
**USC Email:** yxu26506@163.com  

## How to Run

### 1. Generate dataset
```bash
python generate_datasets.py --seed 641 --num_train 1000 --num_val 200
```

### 2. Problem 1: Multi-Scale Object Detection
**Train:**
```bash
cd problem1
python train.py
```
**Evaluate:**
```bash
python evaluate.py
```
Results are saved in `problem1/results/`.

### 3. Problem 2: Heatmap vs Regression
**Train:**
```bash
cd problem2
python train.py
```
**Evaluate:**
```bash
python evaluate.py
```
Results are saved in `problem2/results/`.

## Notes
- PyTorch >= 2.0 required  
- Only allowed libraries used: torch, numpy, PIL, matplotlib, json  
- Detailed analysis is in `report.pdf`
