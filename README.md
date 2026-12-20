# CS877 Project – Reproducing "The Impact of 8- and 4-Bit Quantization on the Accuracy and Silicon Area Footprint of Tiny Neural Networks"

Zukhruf Iftikhar (Reg. No. 581098) · CS877 AI & ML, NUST SEECS

All Deliverable 3 material is in the folder **[cs877-quantization-reproduction](cs877-quantization-reproduction/)**:
report PDF, raw results (`results/`), scripts, tables, figures, notebooks and logs.

To regenerate every table and figure:

    cd cs877-quantization-reproduction
    pip install pandas matplotlib
    python scripts/make_tables.py
    python scripts/make_figures.py

The full list of commands for each table and figure is in
[cs877-quantization-reproduction/README.md](cs877-quantization-reproduction/README.md).
