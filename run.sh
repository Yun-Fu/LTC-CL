python main.py -d wikipedia --n_degree 30 --bs 400 --srf 10 --drf 10 --k_steps 6 --emb_type ssm --agg_his mean --n_runs 10 &
python main.py -d reddit --n_degree 40 --bs 100 --srf 0.1 --drf 1 --k_steps 6 --emb_type ssm --agg_his mean --n_runs 10 --in_type h --d_conv 6 --d_state 8 &
python main.py -d mooc --bs 100 --srf 0.1 --drf 1 --k_steps 2 --emb_type ssm --agg_his mean --n_runs 10 --n_epoch 30 --in_type h --d_conv 6 &
python main.py -d bitcoinotc --bs 300 --srf 10 --drf 1 --k_steps 6 --emb_type ssm --agg_his mean --n_runs 10 &
python main.py -d bitcoinalpha --n_degree 40 --bs 300 --srf 1 --drf 10 --k_steps 1 --emb_type ssm --agg_his mean --n_runs 10 &