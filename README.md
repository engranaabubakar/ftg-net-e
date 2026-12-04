# FTG-Net / FTG-Net-E

PyTorch Geometric code for hierarchical Flow-to-Traffic Graph Neural Networks for DDoS attack detection:
**FTG-Net** (single model) and **FTG-Net-E** (ensemble of GNNs).

## Setup

Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt
```

## Validate the code

1. **Unit tests** (graph construction, labelling, batching, models, ensemble, pcap parsing):

   ```bash
   python -m pytest tests
   ```

2. **End-to-end run on synthetic traffic** (no download needed, a few minutes on CPU):

   ```bash
   python -m ftgnet synth --out data/synth.pt
   python -m ftgnet train --graphs data/synth.pt --model ftgnet  --folds 3 --epochs 60 --lr 1e-2 --pos-weight auto
   python -m ftgnet train --graphs data/synth.pt --model ftgnete --folds 3 --epochs 20 --sampling boosting
   ```

   Both print per-fold and overall accuracy, precision, recall, F1, weighted F1 and ROC-AUC.

3. **Real data** (CIC-IDS2017 Friday DDoS): see below.

## Data

### CIC-IDS2017

Only the DDoS window of the Friday capture is needed (about 1.4 GB instead of 8.8 GB):

```bash
# packets 18:46-19:26 UTC (DDoS 18:56-19:16 UTC)
python tools/fetch_pcap_window.py https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/main/pcaps/Friday-WorkingHours.pcap \
    --start 2017-07-07T18:46:00 --end 2017-07-07T19:26:00 --out data/raw/friday_ddos_window.pcapng
# labelled flows with IPs (284 MB): csvs/GeneratedLabelledFlows.zip from the same repository,
# use TrafficLabelling/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv

# CSV times are local (UTC-3) on a 12-hour clock
python -m ftgnet preprocess --pcap data/raw/friday_ddos_window.pcapng --csv data/raw/friday_ddos_flows.csv \
    --tz-offset 3 --pm-fix --slot 5 --out data/cic2017_fri.pt
```

Official source: https://www.unb.ca/cic/datasets/ids-2017.html

### CSE-CIC-IDS2018

Public AWS bucket `cse-cic-ids2018`. Its CSVs have no IP columns, so packets are labelled from the published
attack table with `--rules` (JSON with `attackers`, `victims`, `start`, `end` in UTC; local time is UTC-4).

```bash
# victim 172.31.69.28 capture of Wednesday 21-02-2018 (2.05 GB download, 18.3 GB unpacked)
python tools/fetch_zip_member.py "https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com/Original%20Network%20Traffic%20and%20Log%20data/Wednesday-21-02-2018/pcap.zip" \
    --member "pcap/UCAP172.31.69.28 part 1" --out data/raw/victim_part1.pcap
# cut 13:54-14:11 UTC (DDoS-LOIC-UDP starts 14:09 UTC)
python tools/fetch_pcap_window.py data/raw/victim_part1.pcap --start 2018-02-21T13:54:00 --end 2018-02-21T14:11:00 \
    --out data/raw/wed_window.pcap
python -m ftgnet preprocess --pcap data/raw/wed_window.pcap --rules rules.json --max-flow-pkts 1000 --out data/cic2018_wed.pt
```

Official source: https://www.unb.ca/cic/datasets/ids-2018.html

## Training and evaluation

```bash
# FTG-Net, 5-fold cross-validation over time slots
python -m ftgnet train --graphs data/cic2017_fri.pt --model ftgnet --folds 5 --pos-weight auto --out results/ftgnet.json

# FTG-Net-E: 3 base GNNs, bagging + soft voting
python -m ftgnet train --graphs data/cic2017_fri.pt --model ftgnete --sampling bagging --combine soft --folds 5 \
    --pos-weight auto --out results/ftgnete.json
```

| Option | Meaning |
|---|---|
| `--folds k` | k-fold CV over slots; `--folds 1` uses a stratified 70/15/15 split |
| `--sampling bagging\|boosting\|none` | how ensemble members see the training data |
| `--combine soft\|rank` | soft voting, or weights by validation-F1 rank |
| `--feature-frac f` | fraction of pair features randomly kept per member |
| `--no-stats` / `--use-stats` | FTG-Net-E without pair features / FTG-Net with them |
| `--pos-weight auto` | weight the attack class by benign/attack ratio |
| `--max-flow-pkts N` (preprocess) | Flow Graph keeps the first N packets per pair per slot; features and labels still use all packets |

The results JSON holds accuracy, precision, recall, F1, weighted F1, ROC-AUC, the confusion matrix and the mean
inference time per slot.

## Results

5-fold cross-validation over 5 s time slots; metrics over labelled endpoint pairs (attack = positive class).

**CIC-IDS2017**, Friday DDoS window (480 slots, 17,455 pairs, 237 attack):

| Model | Accuracy | Precision | Recall | F1 | Weighted F1 | ROC-AUC | FP | FN |
|---|---|---|---|---|---|---|---|---|
| FTG-Net | 0.9926 | 0.6731 | 0.8776 | 0.7619 | 0.9930 | 0.9962 | 101 | 29 |
| FTG-Net-E | 0.9920 | 0.6317 | 0.9916 | 0.7718 | 0.9929 | 0.9998 | 137 | 2 |

**CSE-CIC-IDS2018**, Wednesday 21-02 DDoS-LOIC-UDP window (111 slots, 344 pairs, 216 attack):

| Model | Accuracy | Precision | Recall | F1 | Weighted F1 | ROC-AUC | FP | FN |
|---|---|---|---|---|---|---|---|---|
| FTG-Net | 0.9709 | 0.9558 | 1.0000 | 0.9774 | 0.9707 | 0.9666 | 10 | 0 |
| FTG-Net-E | 0.9738 | 0.9600 | 1.0000 | 0.9796 | 0.9736 | 0.9821 | 9 | 0 |

Settings: `--pos-weight auto`; FTG-Net lr 1e-3 / patience 10 (2017) and lr 1e-2 / patience 20 (2018);
FTG-Net-E with the default members (lr 1e-3 and 1e-4), bagging, soft voting, patience 10.

CPU inference, median per 5 s slot (one slot per forward pass), Intel Core 7 150U, PyTorch 2.15 CPU:

| Data (avg nodes per slot) | Threads | FTG-Net | FTG-Net-E |
|---|---|---|---|
| CIC-IDS2017 (4,169 packets, 36 pairs) | 1 | 10.0 ms | 52.9 ms |
| | 4 | 8.7 ms | 31.5 ms |
| CSE-CIC-IDS2018 (1,094 packets, 2.3 pairs) | 1 | 1.5 ms | 4.6 ms |
| | 4 | 3.4 ms | 13.9 ms |

## Model

| Component | Code |
|---|---|
| Flow Graph: one node per packet (signed length: + upstream, - downstream), mini-group edges | `ftgnet/graphs.py` |
| Traffic Graph: one node per endpoint pair, edge when pairs share the source or destination IP | `ftgnet/graphs.py` |
| Pair features: URG/SYN/RST/PSH/FIN/ECE/ACK counts, avg size, pkts/s, dst port, protocol one-hot | `ftgnet/graphs.py` |
| Flow GNN: 3 GCN + ReLU (64 channels), global mean pool, FC to an 8-d embedding | `ftgnet/models.py` |
| Traffic GNN: 3 GCN or GraphSAGE layers (+ batch norm), dropout 0.5, FC, sigmoid | `ftgnet/models.py` |
| Ensemble: members with different lr / hidden size / dropout, subgraph and sub-feature sampling, bagging or boosting, soft or rank-weighted voting | `ftgnet/train.py` |

Notes: an endpoint is an IP address, and the client of a pair is the sender of its first packet in the slot.
Packet lengths are divided by 1500. A pair is labelled attack if any of its packets is attack; pairs without
labelled packets are left out of the loss.

## References

```bibtex
@article{abubakar2024ftgnete,
  title   = {{FTG-Net-E}: A hierarchical ensemble graph neural network for {DDoS} attack detection},
  author  = {Abu Bakar, Rana and De Marinis, Lorenzo and Cugini, Filippo and Paolucci, Francesco},
  journal = {Computer Networks},
  volume  = {250},
  pages   = {110508},
  year    = {2024},
  doi     = {10.1016/j.comnet.2024.110508}
}

@inproceedings{barsellotti2023ftgnet,
  title     = {{FTG-Net}: Hierarchical Flow-to-Traffic Graph Neural Network for {DDoS} Attack Detection},
  author    = {Barsellotti, Luca and De Marinis, Lorenzo and Cugini, Filippo and Paolucci, Francesco},
  booktitle = {2023 IEEE 24th International Conference on High Performance Switching and Routing (HPSR)},
  pages     = {173--178},
  year      = {2023}
}
```

Datasets: I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward generating a new intrusion detection dataset and
intrusion traffic characterization", ICISSP 2018.
