#!/usr/bin/env python3
"""
超简化版PPO训练脚本 - 带熵衰减

直接修改下面的配置，然后运行：
    python examples/ppo_simple.py
"""

import sys
from pathlib import Path
_repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_repo_root / "src"))

# ============ 在这里修改配置 ============
CONFIG = {
    # CARLA设置
    'host': 'localhost',
    'port': 2000,
    'town': 'Town03',
    'no_rendering': False,  # True=关闭渲染以加速

    # 训练设置
    'scenario': 's1',  # s1, s2, s3, s4, s5
    'episodes': 500,
    'max_steps': 100,
    'seed': 42,

    # PPO参数
    'lr': 3e-4,
    'gamma': 0.99,
    'clip_epsilon': 0.2,
    'batch_size': 64,

    # 熵衰减（重要！）
    'entropy_decay': 'linear',  # 'linear', 'exponential', 'cosine', 'constant'
    'initial_entropy': 0.01,
    'min_entropy': 0.001,

    # 其他
    'save_interval': 50,
    'early_stop_patience': 100,
    'quiet': False,
}
# ========================================

import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from collections import deque

def compute_entropy(episode, total_episodes, mode, initial, minimum):
    """计算当前熵系数"""
    progress = episode / total_episodes
    if mode == 'linear':
        return minimum + (initial - minimum) * (1 - progress)
    elif mode == 'exponential':
        return minimum + (initial - minimum) * np.exp(-5 * progress)
    elif mode == 'cosine':
        return minimum + 0.5 * (initial - minimum) * (1 + np.cos(np.pi * progress))
    else:
        return initial

def main():
    cfg = CONFIG

    print(f"\n{'='*70}")
    print(f" 简化版自适应PPO训练")
    print(f"{'='*70}")
    print(f"场景: {cfg['scenario']}")
    print(f"轮数: {cfg['episodes']}")
    print(f"熵衰减: {cfg['entropy_decay']} ({cfg['initial_entropy']} → {cfg['min_entropy']})")
    print(f"{'='*70}\n")

    # 创建输出目录
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(f"outputs/ppo_simple/{cfg['scenario']}_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        from torch.utils.tensorboard import SummaryWriter
        log_dir = Path(f"logs/ppo_simple/{cfg['scenario']}_{timestamp}")
        log_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(str(log_dir))
        print(f"TensorBoard: tensorboard --logdir {log_dir.parent}")
    except:
        writer = None

    # 创建PPO
    from c2o_drive.algorithms.ppo import PPOConfig, PPOPlanner
    config = PPOConfig(
        learning_rate=cfg['lr'],
        gamma=cfg['gamma'],
        clip_epsilon=cfg['clip_epsilon'],
        batch_size=cfg['batch_size'],
        entropy_coef=cfg['initial_entropy'],
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    planner = PPOPlanner(config)
    print(f"✓ PPO创建完成 (device={config.device})")

    # 创建环境
    from c2o_drive.environments.carla_env import CarlaEnvironment
    from c2o_drive.environments.carla.scenarios import get_scenario

    print(f"连接CARLA {cfg['host']}:{cfg['port']}...")
    env = CarlaEnvironment(
        host=cfg['host'],
        port=cfg['port'],
        town=cfg['town'],
        no_rendering=cfg['no_rendering'],
    )
    print(f"✓ CARLA环境已连接\n")

    # 训练
    reward_history = deque(maxlen=50)
    best_avg = -float('inf')
    best_ep = 0
    no_improve = 0

    try:
        for episode in range(1, cfg['episodes'] + 1):
            # 更新熵系数
            entropy = compute_entropy(
                episode, cfg['episodes'],
                cfg['entropy_decay'],
                cfg['initial_entropy'],
                cfg['min_entropy']
            )
            planner.config.entropy_coef = max(entropy, cfg['min_entropy'])

            # 重置环境
            scenario_def = get_scenario(cfg['scenario'])
            state, info = env.reset(options={'scenario_config': {
                'scenario': scenario_def,
                'scenario_name': cfg['scenario'],
            }})
            planner.reset()

            # 生成轨迹
            ref_path = info.get('reference_path', [])
            if not ref_path:
                x, y = state.ego.position_m
                ref_path = [(x + i*5, y) for i in range(config.lattice.horizon + 1)]

            ego_state = (state.ego.position_m[0], state.ego.position_m[1], state.ego.yaw_rad)
            trajs = planner.lattice_planner.generate_trajectories(
                reference_path=ref_path,
                horizon=config.lattice.horizon,
                dt=config.lattice.dt,
                ego_state=ego_state,
            )

            if not trajs:
                print(f"Episode {episode}: 无轨迹，跳过")
                continue

            # 选择轨迹
            features = planner._extract_state_features(state)
            with torch.no_grad():
                logits, value = planner.network(features)
                probs = F.softmax(logits, dim=-1)
                dist = Categorical(probs=probs)
                action_idx = dist.sample().item()
                log_prob = dist.log_prob(torch.tensor(action_idx, device=logits.device))

            planner._last_action_idx = action_idx
            planner._last_log_prob = log_prob
            planner._last_value = value

            action_idx = min(action_idx, len(trajs) - 1)
            traj = trajs[action_idx]

            # 执行
            ep_reward = 0.0
            steps = 0
            collision = False

            for step in range(min(cfg['max_steps'], len(traj.waypoints) - 1)):
                wp = traj.waypoints[step + 1]
                control = type('C', (), {
                    'target_position_m': (wp[0], wp[1]),
                    'target_speed_mps': 5.0
                })()

                result = env.step(control)
                state = result.observation
                ep_reward += result.reward
                steps += 1

                if result.info.get('collision'):
                    collision = True
                if result.terminated or result.truncated:
                    break

            # 存储
            if planner._last_log_prob is not None:
                planner.rollout_buffer.push(
                    state=features,
                    action=action_idx,
                    reward=ep_reward,
                    value=planner._last_value,
                    log_prob=planner._last_log_prob,
                    done=True,
                )

            # 更新
            if len(planner.rollout_buffer) >= config.batch_size:
                metrics = planner._ppo_update()

            # 记录
            reward_history.append(ep_reward)

            if len(reward_history) >= 50:
                avg = np.mean(reward_history)
                if avg > best_avg:
                    best_avg = avg
                    best_ep = episode
                    no_improve = 0
                    planner.save(str(output_dir / "ppo_best.pt"))
                    if not cfg['quiet']:
                        print(f"  ✨ 新最佳! Avg={avg:.2f}")
                else:
                    no_improve += 1

                if no_improve >= cfg['early_stop_patience']:
                    print(f"\n早停于Episode {episode} (最佳={best_ep})")
                    break

            if writer:
                writer.add_scalar('Reward', ep_reward, episode)
                writer.add_scalar('Entropy', entropy, episode)
                writer.add_scalar('BestAvg', best_avg, episode)

            if not cfg['quiet']:
                c = "[C]" if collision else ""
                a = f"Avg={np.mean(reward_history):.1f}" if len(reward_history)>=10 else ""
                print(f"Ep{episode:>4}/{cfg['episodes']} R={ep_reward:>6.1f} {a} Ent={entropy:.5f} {c}")

            if episode % cfg['save_interval'] == 0:
                planner.save(str(output_dir / f"ppo_ep{episode}.pt"))

    except KeyboardInterrupt:
        print("\n\n⚠️ 用户中断")
    finally:
        planner.save(str(output_dir / "ppo_final.pt"))
        env.close()
        if writer:
            writer.close()

    print(f"\n✓ 完成!")
    print(f"  最佳: {output_dir / 'ppo_best.pt'} (Ep{best_ep}, Avg={best_avg:.2f})")
    print(f"  输出: {output_dir}")

if __name__ == "__main__":
    main()
