import random
import torch
import numpy

class Memory:

    def __init__(self, capacity=100_000):
        self.buffer = []
        self.capacity = capacity
        self.position = 0

    def add(self, *data):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = data
        self.position = (self.position+1) % self.capacity

    def sample(self, device, batch_size):
        batch = random.sample(self.buffer, batch_size)
        convert = lambda x: torch.FloatTensor(numpy.stack(x)).to(device)
        return tuple(map(convert, zip(*batch)))

    def __len__(self):
        return len(self.buffer)
