from torch import nn
import torch

class MemoryUpdater(nn.Module):
    def update_memory(self, unique_node_ids, unique_messages, timestamps):
        pass


class SequenceMemoryUpdater(MemoryUpdater):
    def __init__(self, memory, message_dimension, memory_dimension, device):
        super(SequenceMemoryUpdater, self).__init__()
        self.memory = memory
        self.message_dimension = message_dimension
        self.device = device
    
    def update_memory(self, unique_node_ids, unique_messages, timestamps):
        if len(unique_node_ids) <= 0:
            return
        assert (self.memory.get_last_update(unique_node_ids) <= timestamps).all().item(), "Trying to " \
                                                                                     "update memory to time in the past"
        
        memory = self.memory.get_memory(unique_node_ids)
        # self.memory.last_update[unique_node_ids] = timestamps
        self.memory.set_last_update(unique_node_ids, timestamps)
        updated_memory = self.memory_updater(unique_messages, memory)

        self.memory.set_memory(unique_node_ids, updated_memory)
    
    def get_updated_memory(self, unique_node_ids, unique_messages, timestamps):
        if len(unique_node_ids) <= 0:
            return self.memory.memory.data.clone(), self.memory.last_update.data.clone()
        assert (self.memory.get_last_update(unique_node_ids) <= timestamps).all().item(), "Trying to " \
                                                                                     "update memory to time in the past"
        
        updated_memory = self.memory.memory.data.clone()
        updated_memory[unique_node_ids] = self.memory_updater(unique_messages, updated_memory[unique_node_ids])

        updated_last_update = self.memory.last_update.data.clone()
        updated_last_update[unique_node_ids] = timestamps

        return updated_memory, updated_last_update
    

class GRUMemoryUpdater(SequenceMemoryUpdater):
    def __init__(self, memory, message_dimension, memory_dimension, device):
        super(GRUMemoryUpdater, self).__init__(memory, message_dimension, memory_dimension, device)
        self.memory_updater = nn.GRUCell(input_size=message_dimension,
                                     hidden_size=memory_dimension)
        

class RNNMemoryUpdater(SequenceMemoryUpdater):
    def __init__(self, memory, message_dimension, memory_dimension, device):
        super(RNNMemoryUpdater, self).__init__(memory, message_dimension, memory_dimension, device)

        self.memory_updater = nn.RNNCell(input_size=message_dimension,
                                     hidden_size=memory_dimension)

class LSTMMemoryUpdater(MemoryUpdater):
    def __init__(self, memory, message_dimension, memory_dimension, device):
        super(LSTMMemoryUpdater, self).__init__()
        self.memory = memory
        self.message_dimension = message_dimension
        self.memory_dimension = memory_dimension
        self.device = device

        self.memory_updater = nn.LSTMCell(
            input_size=message_dimension,
            hidden_size=memory_dimension
        )

        if not hasattr(self.memory, "cell_memory"): # lstm需要额外存一个cell单元，输出是h和cell
            self.memory.cell_memory = torch.zeros_like(self.memory.memory)

    def update_memory(self, unique_node_ids, unique_messages, timestamps):
        if len(unique_node_ids) <= 0:
            return

        # assert (self.memory.get_last_update(unique_node_ids) <= timestamps).all().item(), \
        #     "Trying to update memory to time in the past"

        h = self.memory.get_memory(unique_node_ids)
        c = self.memory.cell_memory[unique_node_ids]

        self.memory.set_last_update(unique_node_ids, timestamps)

        updated_h, updated_c = self.memory_updater(unique_messages, (h, c))

        self.memory.set_memory(unique_node_ids, updated_h)
        self.memory.cell_memory[unique_node_ids] = updated_c

    def get_updated_memory(self, unique_node_ids, unique_messages, timestamps):
        if len(unique_node_ids) <= 0:
            return (
                self.memory.memory.data.clone(),
                self.memory.last_update.data.clone(),
                # self.memory.cell_memory.data.clone()
            )

        assert (self.memory.get_last_update(unique_node_ids) <= timestamps).all().item(), \
            "Trying to update memory to time in the past"

        updated_memory = self.memory.memory.data.clone()
        updated_cell_memory = self.memory.cell_memory.data.clone()

        h = updated_memory[unique_node_ids]
        c = updated_cell_memory[unique_node_ids]

        new_h, new_c = self.memory_updater(unique_messages, (h, c))

        updated_memory[unique_node_ids] = new_h
        updated_cell_memory[unique_node_ids] = new_c

        updated_last_update = self.memory.last_update.data.clone()
        updated_last_update[unique_node_ids] = timestamps

        return updated_memory, updated_last_update   
      
def get_memory_updater(module_type, memory, message_dimension, memory_dimension, device):
    if module_type == "gru":
        print('gru!!!')
        return GRUMemoryUpdater(memory, message_dimension, memory_dimension, device)
    elif module_type == "rnn":
        print('rnn!!!!')
        return RNNMemoryUpdater(memory, message_dimension, memory_dimension, device)
    elif module_type == "lstm":
        print('lstm!!!')
        return LSTMMemoryUpdater(memory, message_dimension, memory_dimension, device)
    else:
        AssertionError('memory updater type is wrong!')

