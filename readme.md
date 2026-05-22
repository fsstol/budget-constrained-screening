## Budget-Constrained Optimal Screening Considering Risk Groups: A Population-Level Analysis
Paper companion code and data

Instructions:
1. Install Python 3 and the `numpy`, `pandas` packages:
```
pip install numpy pandas
```
2. Optionally, change the `dt` parameter in `models/risk_base.py` and `libc/base.h` to set the time discretization.
3. Compile the C library for fast flooding computations (requires the `gcc` or `clang` compiler):
```
./compile.sh
```
4. Run from terminal, will generate all the results for the given time discretization:
```
python main.py
```
