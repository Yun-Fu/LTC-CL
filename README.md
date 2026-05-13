# [LTC-CL: Long-term consistency based contrastive Learning for dynamic graph anomaly detection]
This is the source code for "LTC-CL: Long-term consistency based contrastive Learning for dynamic graph anomaly detection".


### Dataset and Preprocessing


#### Download the dataset

We already preprocess bitcoinalpha, bitcionotc datsets and save csv files in directory `data/`.

You can download the Wikipedia and Reddit datasets from here (http://snap.stanford.edu/jodie/) and store their csv files in directory `data/`.

We need the data format like `source_id, destination_id, timestamp, labels, features (optional))`.


#### Preprocess the dataset (from [TGN](https://github.com/twitter-research/tgn))

```{bash}
python utils/preprocess_data.py --data wikipedia --bipartite
python utils/preprocess_data.py --data reddit --bipartite
python utils/preprocess_data.py --data bitcoinalpha
python utils/preprocess_data.py --data bitcoinotc

```
After preprocessing, output file is `ml_dataset_name.csv` and contains data format like `source id, destination id, timestamp, label, edge idx`.

During this process, `.npy` files containing node or edge feature information have been generated for other baseline models, which are not utilized in the SLADE model. (we need only `ml_dataset_name.csv` files)

Data preprocessing has been conducted for all datasets (except reddit dataset) and saved in directory `data/`.


### Run the model


Dynamic Anomaly Detection for each dataset 

```{bash}
python SLADE_main.py -d wikipedia --n_degree 30 --bs 400 --srf 10 --drf 10 --k_steps 6 --emb_type ssm --agg_his mean --n_runs 10 &
python SLADE_main.py -d reddit --n_degree 40 --bs 100 --srf 0.1 --drf 1 --k_steps 6 --emb_type ssm --agg_his mean --n_runs 10 --in_type h --d_conv 6 --d_state 8 &
python SLADE_main.py -d mooc --bs 100 --srf 0.1 --drf 1 --k_steps 2 --emb_type ssm --agg_his mean --n_runs 10 --n_epoch 30 --in_type h --d_conv 6 &
python SLADE_main.py -d bitcoinotc --bs 300 --srf 10 --drf 1 --k_steps 6 --emb_type ssm --agg_his mean --n_runs 10 &
python SLADE_main.py -d bitcoinalpha --n_degree 40 --bs 300 --srf 1 --drf 10 --k_steps 1 --emb_type ssm --agg_his mean --n_runs 10 &
```


