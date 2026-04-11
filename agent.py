import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
import numpy as np
class Qnetwork(nn.Module):
    def __init__(self,state_dim,action_dim):
        super(Qnetwork,self).__init__()
        self.fc1=nn.Linear(state_dim,64)
        self.fc2=nn.Linear(64,64)
        self.fc3=nn.Linear(64,action_dim)
    def forward(self,x):
        x=F.relu(self.fc1(x))
        x=F.relu(self.fc2(x))
        return self.fc3(x)
class Replaybuffer:
    def __init__(self,capacity):
        self.buffer=[]
        self.capacity=capacity
    def push(self,state,action,reward,next_state,done):
        if len(self.buffer)>=self.capacity:
            self.buffer.pop(0)
        self.buffer.append((state,action,reward,next_state,done))
    def sample(self,batch_size):
        batch=random.sample(self.buffer,batch_size)
        states,actions,rewards,next_states,dones=zip(*batch)
        for i, s in enumerate(states):
            if callable(s):
             print(f"Index {i} in states is a function/method: {s}")
        return (np.array(states,dtype=np.float32),np.array(actions,dtype=np.int64),np.array(rewards,dtype=np.float32),np.array(next_states,dtype=np.float32),np.array(dones,dtype=np.float32))
    def __len__(self):
        return len(self.buffer)
class Dqnagent:
    def __init__(self,state_dim,action_dim,lr,gamma):
        self.q_net=Qnetwork(state_dim,action_dim)
        self.target_net=Qnetwork(state_dim,action_dim)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer=optim.Adam(self.q_net.parameters(),lr=lr)
        self.gamma=gamma
        self.action_dim=action_dim
    def select_action(self,state,epsilon):
        if np.random.rand()<epsilon:
            return np.random.randint(self.action_dim)
        state=torch.FloatTensor(state).unsqueeze(0)
        q_values=self.q_net(state)
        return q_values.argmax().item()
    def train(self,replay_buffer,batch_size=32):
        if len(replay_buffer)<batch_size:
            return
        states,actions,rewards,next_states,dones=replay_buffer.sample(batch_size)
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards).unsqueeze(1)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones).unsqueeze(1)
        q_values=self.q_net(states).gather(1,actions)
        next_q_values=self.target_net(next_states).max(1)[0].unsqueeze(1)
        target=rewards+self.gamma*next_q_values*(1-dones)
        loss=torch.mean((q_values-target.detach())**2)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
    def update_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())
        