import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
from agent import Dqnagent,Replaybuffer
from env import Pricingenv
import numpy as np
import matplotlib.pyplot as plt
all_episodes_rewards = []
all_avg_prices = []
env=Pricingenv(init_price=25,
    cost=20,
    a=100,
    b=0.05
)
state_dim=3
action_dim=3
agent=Dqnagent(state_dim,action_dim,lr=0.0003,gamma=0.96)
buffer=Replaybuffer(capacity=10000)
episodes=600

batch_size=32
epsilon=1.0
epsilon_decay=0.995
epsilon_min=0.1
for t in range(episodes):
    state=env.reset()
    total_reward=0
    episode_prices = []  # 用于记录每个episode中的价格变化
    for i in range(200):
        action=agent.select_action(state,epsilon)
        next_state,reward,done,_=env.step(action)
        buffer.push(state,action,reward,next_state,done)
        agent.train(buffer,batch_size)
        state=next_state
        total_reward+=reward
        episode_prices.append(env.price) # 记录当前价格
        if done:
            break
    all_episodes_rewards.append(total_reward)
    all_avg_prices.append(np.mean(episode_prices))
    if (t+1)%10==0:
        agent.update_target()
    epsilon=max(epsilon*epsilon_decay,epsilon_min)
    print(f"Episode{t},Reward{total_reward:.2f},Epsilon:{epsilon:.2f}")
def plot_results(rewards, prices, cost):
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # 绘制奖励曲线（左轴）
    color = 'tab:blue'
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward', color=color)
    ax1.plot(rewards, color=color, alpha=0.3, label='Reward')
    # 绘制奖励的滑动平均线，更清晰地看趋势
    if len(rewards) >= 10:
        rewards_sma = np.convolve(rewards, np.ones(10)/10, mode='valid')
        ax1.plot(range(9, len(rewards)), rewards_sma, color='blue', lw=2, label='Reward (SMA 10)')
    ax1.tick_params(axis='y', labelcolor=color)

    # 创建右轴绘制价格
    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('Average Price', color=color)
    ax2.plot(prices, color=color, linestyle='--', alpha=0.5, label='Avg Price')
    # 画出成本线作为参考
    ax2.axhline(y=cost, color='green', linestyle=':', label='Cost')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('DQN Pricing Strategy Training Progress')
    fig.tight_layout()
    plt.show()

# 调用绘图
plot_results(all_episodes_rewards, all_avg_prices, env.cost)