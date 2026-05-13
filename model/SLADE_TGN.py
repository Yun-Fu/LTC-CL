import logging
import numpy as np
import torch

from utils.utils import cosine_similarity
from modules.memory import Memory
from modules.message_function import get_message_function
from modules.memory_updater import get_memory_updater
from modules.embedding_module import get_embedding_module
from model.time_encoding import TimeEncode, Fixed_time_encode
from torch_scatter import scatter
import torch.nn as nn
import torch.nn.functional as F
import pdb
from mamba_ssm import Mamba


class Attention(nn.Module):
    def __init__(self, hidden_size):
        super(Attention, self).__init__()

        self.project = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False)
        )

    def forward(self, key, val, mask=None): # (b,k,d)
        w = self.project(key) # (b,k,1)
        if mask is not None: # mask: (b,k)
            w = w.masked_fill(mask.unsqueeze(-1), -1e9)
        beta = torch.softmax(w, dim=1)
        return (beta * val).sum(1), beta.squeeze()


# mamba
class Mamba_Updater(torch.nn.Module):
    def __init__(self, n_neighbors_features, time_dim, d_state=16, d_conv=4):
        super(Mamba_Updater, self).__init__()

        self.time_encoder = TimeEncode(time_dim) 
        self.reduce_layer = nn.Linear(n_neighbors_features + time_dim, n_neighbors_features)
        self.mamba = nn.ModuleList([
            Mamba(n_neighbors_features, d_state, d_conv, expand=1) 
            for _ in range(1) 
        ])

    def forward(self, neighbors_features, neighbors_time, neighbors_padding_mask, in_type='ht'):
        (b,l,d) = neighbors_features.shape

        intervals = neighbors_time[:,1:] - neighbors_time[:,:-1] # 相邻的时间间隔,(600,19)
        intervals_sum = intervals.sum(dim=1,keepdim=True)
        intervals_mean = intervals_sum/((1-neighbors_padding_mask.float()).sum(dim=-1,keepdim=True)+1e-5) 
        intervals = torch.cat([intervals_mean,intervals],dim=-1) 

        neighbors_intervals_features = self.time_encoder(intervals) 
        if in_type == 'h':
            res = neighbors_features = neighbors_features
        elif in_type == 't':
            res = neighbors_features.clone()
            neighbors_features = neighbors_intervals_features
        elif in_type == 'ht':
            res = neighbors_features = self.reduce_layer(torch.cat([neighbors_features, neighbors_intervals_features], dim=2)) 
        neighbors_features = neighbors_features.masked_fill(neighbors_padding_mask.unsqueeze(2).repeat(1,1,d), 0) 
        
        for mamba in self.mamba: 
            output = mamba(neighbors_features) 
            output = output.masked_fill(neighbors_padding_mask.unsqueeze(2).repeat(1,1,d), 0) 
            neighbors_features = output + res 
            res = neighbors_features 

        return neighbors_features


class MHA_Updater(torch.nn.Module):

    def __init__(self, n_neighbors_features, time_dim, n_head=2):
        super(MHA_Updater, self).__init__()


        self.time_encoder = TimeEncode(time_dim) 
        self.embed_dim = n_neighbors_features 
        self.reduce_layer = nn.Linear(n_neighbors_features + time_dim, n_neighbors_features) 
        self.multi_head_target = nn.MultiheadAttention(embed_dim=self.embed_dim,
                                                    kdim=self.embed_dim,
                                                    vdim=self.embed_dim,
                                                    num_heads=n_head,
                                                    batch_first=True)

    def forward(self, edge_time, neighbors_time, neighbors_features, neighbors_padding_mask, te='abs'):
        if te=='ngh':
            intervals = neighbors_time[:,1:] - neighbors_time[:,:-1] # 相邻的时间间隔,(600,19)
            intervals_sum = intervals.sum(dim=1,keepdim=True)
            intervals_mean = intervals_sum/((1-neighbors_padding_mask.float()).sum(dim=-1,keepdim=True)+1e-5) 
            intervals = torch.cat([intervals_mean,intervals],dim=-1) 
            neighbors_time_features = self.time_encoder(intervals)
        else:
            neighbors_time_features = self.time_encoder(edge_time.unsqueeze(1)-neighbors_time)
        res = query = key = val = self.reduce_layer(torch.cat([neighbors_features, neighbors_time_features], dim=2))

        # Compute mask of which source nodes have no valid neighbors
        invalid_neighborhood_mask = neighbors_padding_mask.all(dim=1, keepdim=True)
        neighbors_padding_mask[invalid_neighborhood_mask.squeeze(), 0] = False

        attn_output, attn_output_weights = self.multi_head_target(query=query, key=key, value=val,
                                                                key_padding_mask=neighbors_padding_mask)

        attn_output = attn_output.squeeze()
        attn_output_weights = attn_output_weights.squeeze()

        attn_output = attn_output.masked_fill(invalid_neighborhood_mask.unsqueeze(-1), 0)
        attn_output_weights = attn_output_weights.masked_fill(invalid_neighborhood_mask.unsqueeze(-1), 0)

        attn_output = attn_output + res 

        return attn_output 

class SLADE_TGN(torch.nn.Module):
    def __init__(self, neighbor_finder, device, n_nodes, n_edges, n_layers=1, 
                 n_heads=2, dropout=0.1, message_dimension=128, memory_dimension=256,
                 n_neighbors=10, memory_agg_type='TGAT',negative_memory_type='train', message_updater='mlp', memory_updater='gru',
                 src_reg_factor=1, dst_reg_factor=1, only_drift_loss=False, only_recovery_loss=False, 
                 k_steps=3, emb_type='attn', agg_his='attn', in_type='ht', d_state=16, d_conv=4):
        super(SLADE_TGN, self).__init__()

        self.n_layers = n_layers
        self.neighbor_finder = neighbor_finder
        self.device = device
        self.logger = logging.getLogger(__name__)


        self.n_node_features = memory_dimension
        self.n_nodes = n_nodes + 1 # first node memory is empty (because of zero neighbor masks)
        self.n_edge_features = memory_dimension
        self.n_edges = n_edges
        
        self.embedding_dimension = self.n_node_features
        self.n_neighbors = n_neighbors
        self.src_reg_factor = src_reg_factor
        self.dst_reg_factor = dst_reg_factor
        self.only_drift_loss = only_drift_loss
        self.only_recovery_loss = only_recovery_loss
        
        self.time_encoder = Fixed_time_encode(dimension=self.n_node_features)
        
        self.memory = None
        self.bias_src_memory = nn.Parameter(torch.zeros(memory_dimension), requires_grad=False)
        self.bias_dst_memory = nn.Parameter(torch.zeros(memory_dimension), requires_grad=False)

        self.memory_agg_type = memory_agg_type
        self.negative_memory_type = negative_memory_type

        self.memory_dimension = memory_dimension
        self.raw_message_dimension = self.memory_dimension + self.time_encoder.dimension


        if message_updater=='mlp'and memory_updater not in ['ssm','mamba']:
            self.message_dimension = message_dimension
        else:
            self.message_dimension = self.raw_message_dimension


        self.memory = Memory(n_nodes=self.n_nodes,
                            memory_dimension=self.memory_dimension,
                            input_dimension=self.message_dimension,
                            message_dimension=self.message_dimension,
                            raw_message_dimension=self.raw_message_dimension,
                            device=device,
                            k_steps=k_steps)
        
        
        self.message_function = get_message_function(module_type=message_updater,
                                                    raw_message_dimension=self.raw_message_dimension,
                                                    message_dimension=self.message_dimension)
        self.memory_updater = get_memory_updater(module_type=memory_updater,
                                                memory=self.memory,
                                                message_dimension=self.message_dimension,
                                                memory_dimension=self.memory_dimension,
                                                device=device)
                
        self.embedding_module_recovery = get_embedding_module(module_type="graph_attention_recovery",
                                                    memory=self.memory,
                                                    neighbor_finder=self.neighbor_finder,
                                                    time_encoder=self.time_encoder,
                                                    n_layers=self.n_layers,
                                                    n_node_features=self.n_node_features,
                                                    n_edge_features=self.n_edge_features,
                                                    n_time_features=self.n_node_features,
                                                    embedding_dimension=self.embedding_dimension,
                                                    device=self.device,
                                                    n_heads=n_heads, dropout=dropout,
                                                    use_memory=True,
                                                    n_neighbors=self.n_neighbors,
                                                    agg_ngh=memory_agg_type)
        
        if emb_type=='ssm':
            self.ngh_updater = Mamba_Updater(self.n_node_features, self.n_node_features, d_state=d_state, d_conv=d_conv)
        elif 'mha' in emb_type:
            self.ngh_updater = MHA_Updater(self.n_node_features, self.n_node_features)
        else:
            self.ngh_updater = None

        if 'attn' in agg_his:
            # self.time_encoder_mem = TimeEncode(dimension=self.n_node_features) 
            self.time_encoder_mem = Fixed_time_encode(dimension=self.n_node_features) 
            self.attention = Attention(self.n_node_features) if agg_his in ['attn-t','attn-h']  else Attention(self.n_node_features*2)

        self.dropout = dropout
        self.agg_his = agg_his
        self.in_type = in_type
        self.emb_type = emb_type

        self.agg_w_sum = 0
        self.agg_w_cnt = 0

    def compute_temporal_embeddings(self, source_nodes, destination_nodes, edge_times,
                                    src_neighbors, dst_neighbors,src_neighbors_time, dst_neighbors_time, n_neighbors, test=False):
        
        n_samples = len(source_nodes)
        nodes = torch.concat([source_nodes, destination_nodes]) # [600]
        timestamps = torch.concat([edge_times, edge_times])
        neighbors = torch.concat([src_neighbors, dst_neighbors])# [600, 20]
        neighbors_time = torch.concat([src_neighbors_time, dst_neighbors_time])

        memory = None
        if test:
            all_nodes = torch.concat([nodes,neighbors.reshape(-1)])
            memory, _ = self.get_updated_memory_tensor(all_nodes, self.memory.messages_tensor, self.memory.messages_time) 
        else:
            memory, _ = self.get_updated_memory_tensor(torch.arange(1, self.n_nodes), self.memory.messages_tensor, self.memory.messages_time)
        

        if self.emb_type=='ssm':
            memory_ngh_batch = self.ngh_updater(neighbors_features=memory[neighbors,:], 
                                                    neighbors_time=neighbors_time, 
                                                    neighbors_padding_mask=neighbors == 0, 
                                                    in_type=self.in_type)
        elif 'mha' in self.emb_type:
            memory_ngh_batch = self.ngh_updater(timestamps,neighbors_time,memory[neighbors,:],neighbors == 0,te=self.emb_type[-3:])
        else:
            memory_ngh_batch = None
        pos_node_embedding, dst_node_embedding = None, None
        # if self.memory_agg_type == 'TGAT':
        if self.memory_agg_type is not None:
            if memory_ngh_batch is None:
                neighbor_embeddings = memory[neighbors,:] 
            else:
                neighbor_embeddings = memory_ngh_batch
            node_embedding_TGAT = self.embedding_module_recovery.compute_recovery_memory_embedding2(timestamps=timestamps, 
                                                                    neighbors=neighbors,
                                                                    neighbors_time=neighbors_time,
                                                                    neighbor_embeddings=neighbor_embeddings,
                                                                    n_layers=self.n_layers,
                                                                    node_embeddings=memory[nodes,:] if self.memory_agg_type=='GAT' else None) 
            pos_node_embedding = node_embedding_TGAT[:n_samples]
            dst_node_embedding = node_embedding_TGAT[n_samples:]
        else:
            raise AssertionError('memory agg type is wrong!')
        
        node_memory = memory[source_nodes]
        dst_node_memory = memory[destination_nodes]

        self.update_memory_tensor(nodes, self.memory.messages_tensor, self.memory.messages_time) 
        self.memory.clear_messages(nodes) 

        unique_sources, source_message, source_message_ts = self.get_raw_messages(source_nodes, destination_nodes, edge_times)        
        unique_destinations, dst_message, dst_message_ts = self.get_raw_messages(destination_nodes, source_nodes, edge_times)
        
        self.memory.store_raw_messages(unique_sources, source_message, source_message_ts)
        self.memory.store_raw_messages(unique_destinations, dst_message, dst_message_ts)
        return node_memory, pos_node_embedding, dst_node_memory, dst_node_embedding 
    
    def record_agg_weights(self, weights, mask=None): # (b,k)-(k,)
        if mask is not None:
            weights = weights.masked_fill(mask, 0) 
        self.agg_w_sum += weights.detach().sum(0)
        self.agg_w_cnt += (weights.detach()!=0).float().sum(0)

    def compute_node_diff_score(self, source_nodes, destination_nodes, edge_times, src_neighbors, dst_neighbors, src_neighbors_time, dst_neighbors_time, n_neighbors, seen_nodes):
        n_samples = len(source_nodes)

        prev_memorys = self.memory.memory_k[:, source_nodes].transpose(0,1) # 没有更新前的历史表示(k,b,d)
        prev_memorys_ts = self.memory.memory_ts_k[:, source_nodes].t() # (b,k)
        mask_prev_k = ~self.memory.memory_tag_k[:, source_nodes].t() # 这里的tag=true表示是有东西的意思，取反才是要mask
        prev_dst_memorys = self.memory.memory_k[:, destination_nodes].transpose(0,1) 
        prev_dst_memorys_ts = self.memory.memory_ts_k[:, destination_nodes].t()
        mask_prev_dst_k = ~self.memory.memory_tag_k[:, destination_nodes].t()

            
        node_memory, pos_node_embedding, dst_node_memory, dst_node_embedding = self.compute_temporal_embeddings(source_nodes, destination_nodes, edge_times, src_neighbors, dst_neighbors, src_neighbors_time, dst_neighbors_time, n_neighbors)
        if self.negative_memory_type == 'random':
            random_node = np.random.randint(0, self.n_nodes, size=n_samples)
            negative_memory = self.memory.memory[random_node]
        elif self.negative_memory_type == 'train':
            negative_memory = self.memory.memory[seen_nodes]
        else:
            raise AssertionError("negative memory type is wrong")
        
        if 'attn' in self.agg_his:
            prev_memorys_dte = self.time_encoder_mem(edge_times.unsqueeze(1) - prev_memorys_ts)
            prev_dst_memorys_dte = self.time_encoder_mem(edge_times.unsqueeze(1) - prev_dst_memorys_ts) #  (b,k,d)
            key_dict = {
                'attn-t': (prev_memorys_dte, prev_dst_memorys_dte),
                'attn-h': (prev_memorys, prev_dst_memorys),
                'attn-ht': (torch.cat([prev_memorys_dte, prev_dst_memorys_dte], dim=-1), torch.cat([prev_memorys, prev_dst_memorys], dim=-1))
            }
            prev_memory, att_src = self.attention(key_dict[self.agg_his][0], prev_memorys, mask_prev_k) 
            prev_dst_memory, att_dst = self.attention(key_dict[self.agg_his][1], prev_dst_memorys, mask_prev_dst_k)
            self.record_agg_weights(att_src, mask_prev_k)
        elif self.agg_his=='time_exp':
            delta_t = edge_times.unsqueeze(1) - prev_memorys_ts # (b,k)
            delta_t = -delta_t/(delta_t.sum(dim=1,keepdim=True)[0]+1e-5)
            # delta_t = -delta_t/(delta_t.max(dim=1,keepdim=True)[0]+1e-5) 
            delta_t = delta_t.masked_fill(mask_prev_k, -1e9) 
            delta_t = F.softmax(delta_t, dim=1)            
            prev_memory = (delta_t.unsqueeze(2) * prev_memorys).sum(dim=1) #(b,k,d)-(b,d)
            delta_t_dst = edge_times.unsqueeze(1) - prev_dst_memorys_ts # (b,k)
            delta_t_dst = -delta_t_dst/(delta_t_dst.sum(dim=1,keepdim=True)[0]+1e-5)
            # delta_t_dst = -delta_t_dst/(delta_t_dst.max(dim=1,keepdim=True)[0]+1e-5)
            delta_t_dst = delta_t_dst.masked_fill(mask_prev_dst_k, -1e9) # 间隔越大权重越小
            delta_t_dst = F.softmax(delta_t_dst, dim=1)
            prev_dst_memory = (delta_t_dst.unsqueeze(2) * prev_dst_memorys).sum(dim=1)
            self.record_agg_weights(delta_t, mask_prev_k)
        elif self.agg_his=='max':
            prev_memory = prev_memorys.max(dim=1)[0]
            prev_dst_memory = prev_dst_memorys.max(dim=1)[0]
        elif self.agg_his=='mean':
            prev_memory = prev_memorys.mean(dim=1)
            prev_dst_memory = prev_dst_memorys.mean(dim=1)

        positive_recovery_score = torch.exp(torch.diag(cosine_similarity(pos_node_embedding, node_memory)).reshape(-1))
        negative_recovery_score = torch.exp(cosine_similarity(pos_node_embedding, negative_memory)).sum(dim=1)

        positive_drift_score = (torch.exp(torch.diag(cosine_similarity(node_memory, prev_memory)).reshape(-1)))
        negative_drift_score = torch.exp(cosine_similarity(node_memory, negative_memory)).sum(dim=1)

        dst_positive_recovery_score = torch.exp(torch.diag(cosine_similarity(dst_node_embedding, dst_node_memory)).reshape(-1)) 
        dst_negative_recovery_score = torch.exp(cosine_similarity(dst_node_embedding, negative_memory)).sum(dim=1)

        dst_positive_drift_score = (torch.exp(torch.diag(cosine_similarity(dst_node_memory, prev_dst_memory)).reshape(-1)))
        dst_negative_drift_score = torch.exp(cosine_similarity(dst_node_memory, negative_memory)).sum(dim=1)

        
        if self.only_drift_loss:      # only memory drift loss  
            contrastive_loss = - torch.log(positive_drift_score/(negative_drift_score)) \
                            - torch.log(dst_positive_drift_score/(dst_negative_drift_score))
            
        elif self.only_recovery_loss: # only memory reconstruciton loss
            contrastive_loss = - torch.log(positive_recovery_score/(negative_recovery_score))\
                            - torch.log(dst_positive_recovery_score/(dst_negative_recovery_score))
        else:                         # original
            contrastive_loss = - torch.log(positive_recovery_score/(negative_recovery_score)) * self.src_reg_factor  \
                                - torch.log(dst_positive_recovery_score/(dst_negative_recovery_score)) * self.dst_reg_factor \
                                - torch.log(positive_drift_score/(negative_drift_score)) \
                                - torch.log(dst_positive_drift_score/(dst_negative_drift_score))

        contrastive_loss = contrastive_loss.mean()

        return positive_recovery_score, positive_drift_score, dst_positive_recovery_score, dst_positive_drift_score, contrastive_loss
    


    def compute_anomaly_score(self, source_nodes, destination_nodes, edge_times, src_neighbors, dst_neighbors, src_neighbors_time, dst_neighbors_time, n_neighbors, test=False):
        # prev_memory = self.memory.get_memory(source_nodes)
        # prev_dst_memory = self.memory.get_memory(destination_nodes)

        n_samples = len(source_nodes)
        prev_memorys = self.memory.memory_k[:, source_nodes].transpose(0,1) # (k,b,d)
        prev_memorys_ts = self.memory.memory_ts_k[:, source_nodes].t() # (b,k)
        mask_prev_k = ~self.memory.memory_tag_k[:, source_nodes].t()
        prev_dst_memorys = self.memory.memory_k[:, destination_nodes].transpose(0,1) 
        prev_dst_memorys_ts = self.memory.memory_ts_k[:, destination_nodes].t()
        mask_prev_dst_k = ~self.memory.memory_tag_k[:, destination_nodes].t()

        node_memory, pos_node_embedding, dst_node_memory, dst_node_embedding = self.compute_temporal_embeddings(source_nodes, destination_nodes, edge_times, src_neighbors, dst_neighbors, 
                                                                                                                src_neighbors_time, dst_neighbors_time, n_neighbors, test=True)      

        if 'attn' in self.agg_his:
            prev_memorys_dte = self.time_encoder_mem(edge_times.unsqueeze(1) - prev_memorys_ts)
            prev_dst_memorys_dte = self.time_encoder_mem(edge_times.unsqueeze(1) - prev_dst_memorys_ts) #  (b,k,d)
            key_dict = {
                'attn-t': (prev_memorys_dte, prev_dst_memorys_dte),
                'attn-h': (prev_memorys, prev_dst_memorys),
                'attn-ht': (torch.cat([prev_memorys_dte, prev_dst_memorys_dte], dim=-1), torch.cat([prev_memorys, prev_dst_memorys], dim=-1))
            }
            prev_memory, att_src = self.attention(key_dict[self.agg_his][0], prev_memorys, mask_prev_k) 
            prev_dst_memory, att_dst = self.attention(key_dict[self.agg_his][1], prev_dst_memorys, mask_prev_dst_k)
            self.record_agg_weights(att_src, mask_prev_k)
        elif self.agg_his=='time_exp':
            delta_t = edge_times.unsqueeze(1) - prev_memorys_ts # (b,k)
            delta_t = -delta_t/(delta_t.sum(dim=1,keepdim=True)[0]+1e-5)
            delta_t = delta_t.masked_fill(mask_prev_k, -1e9) 
            delta_t = F.softmax(delta_t, dim=1)            
            prev_memory = (delta_t.unsqueeze(2) * prev_memorys).sum(dim=1) #(b,k,d)-(b,d)
            delta_t_dst = edge_times.unsqueeze(1) - prev_dst_memorys_ts # (b,k)
            delta_t_dst = -delta_t_dst/(delta_t_dst.sum(dim=1,keepdim=True)[0]+1e-5)
            delta_t_dst = delta_t_dst.masked_fill(mask_prev_dst_k, -1e9) 
            delta_t_dst = F.softmax(delta_t_dst, dim=1)
            prev_dst_memory = (delta_t_dst.unsqueeze(2) * prev_dst_memorys).sum(dim=1)
            self.record_agg_weights(delta_t, mask_prev_k)
        elif self.agg_his=='max':
            prev_memory = prev_memorys.max(dim=1)[0]
            prev_dst_memory = prev_dst_memorys.max(dim=1)[0]
        elif self.agg_his=='mean':
            prev_memory = prev_memorys.mean(dim=1)
            prev_dst_memory = prev_dst_memorys.mean(dim=1)

        positive_recovery_score = torch.diag(cosine_similarity(pos_node_embedding, node_memory)).reshape(-1)
        dst_positive_recovery_score = torch.diag(cosine_similarity(dst_node_embedding, dst_node_memory)).reshape(-1)
        positive_drift_score = torch.diag(cosine_similarity(node_memory, prev_memory)).reshape(-1)
        dst_positive_drift_score = torch.diag(cosine_similarity(dst_node_memory, prev_dst_memory)).reshape(-1)

        return positive_recovery_score, positive_drift_score, dst_positive_recovery_score, dst_positive_drift_score                          

    

 
    def get_raw_messages(self, source_nodes, destination_nodes, edge_times):
        destination_memory = self.memory.get_memory(destination_nodes)

        source_time_delta = edge_times - self.memory.last_update[source_nodes]
        source_time_delta_encoding = self.time_encoder(source_time_delta.unsqueeze(dim=1)).view(len(
        source_nodes), -1)
        source_message = torch.cat([destination_memory, source_time_delta_encoding], dim=1)
        source_nodes_torch = source_nodes
        (nid, idx) = torch.unique(source_nodes_torch, return_inverse=True)
        message = scatter(source_message, idx, reduce='mean', dim=0)
        message_ts = scatter(edge_times, idx, reduce='max')
        unique_sources = nid

        return unique_sources, message, message_ts


    def update_memory_tensor(self, nodes, messages_tensor, messages_ts_tensor):
        # Aggregate messages for the same nodes

        unique_node_ids = torch.unique(nodes).to(self.device)
        mask = (messages_ts_tensor[unique_node_ids] != 0)

        masked_unique_nodes = unique_node_ids[mask]
        unique_node_messages = messages_tensor[unique_node_ids][mask]
        unique_node_ts = messages_ts_tensor[unique_node_ids][mask]
        
        if len(masked_unique_nodes) > 0:
            unique_messages = self.message_function.compute_message(unique_node_messages)
        else:
            unique_messages = None

            # Update the memory with the aggregated messages
        self.memory_updater.update_memory(masked_unique_nodes, unique_messages,
                                            timestamps=unique_node_ts)
            
    def get_updated_memory_tensor(self, nodes, messages_tensor, messages_ts_tensor):
        # Aggregate messages for the same nodes

        unique_node_ids = torch.unique(nodes).to(self.device)
        mask = (messages_ts_tensor[unique_node_ids] != 0)

        masked_unique_nodes = unique_node_ids[mask]
        unique_node_messages = messages_tensor[unique_node_ids][mask]
        unique_node_ts = messages_ts_tensor[unique_node_ids][mask]

        if len(masked_unique_nodes) > 0:
            unique_messages = self.message_function.compute_message(unique_node_messages)
        else:
            unique_messages = None
        updated_memory, updated_last_update = self.memory_updater.get_updated_memory(masked_unique_nodes,
                                                                                    unique_messages,
                                                                                    timestamps=unique_node_ts)
        return updated_memory, updated_last_update

    
    def set_neighbor_finder(self, neighbor_finder):
        self.neighbor_finder = neighbor_finder
        self.embedding_module_recovery.neighbor_finder = neighbor_finder





