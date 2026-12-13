import torch
import torch.nn as nn

class AudioCNN(nn.Module):

    def __init__(self):

        super(AudioCNN, self).__init__()

        self.conv1 = nn.Conv2d(1,16,3)
        self.conv2 = nn.Conv2d(16,32,3)

        self.pool = nn.MaxPool2d(2,2)

        self.fc1 = nn.Linear(32*30*30,64)

    def forward(self,x):

        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))

        x = x.view(x.size(0),-1)

        embedding = self.fc1(x)

        return embedding