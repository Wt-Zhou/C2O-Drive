#!/usr/bin/env python3
"""
简化版自适应PPO训练脚本

特性：
- 熵系数自动衰减
- 最佳模型保存
- 早停机制

使用：
python examples/ppo_train_adaptive.py --scenario s1 --episodes 500 \
    --entropy-decay linear --initial-entropy 0.01 --min-entropy 0.001
"""

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_repo_root / "src"))

import argparse
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from collections import deque

def main():
    parser = argparse.ArgumentParser(description="自适应PPO训练")

    # CARLA设置
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--town", type=str, default="Town03")
    parser.add_argument("--no-rendering", action="store_true")
    parser.add_argument("--scenario", type=str, default="s1")
    parser.add_argument("--list-scenarios", action="store_true")

    # 训练参数
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)

    # 输出
    parser.add_argument("--output-dir", type=str, default="outputs/ppo_adaptive")
    parser.add_argument("--log-dir", type=str, default="logs/ppo_adaptive")
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--quiet", action="store_true")

    # 自适应探索 ⭐
    parser.add_argument("--entropy-decay", type=str, default="linear",
                       choices=['linear', 'exponential', 'cosine', 'constant'])
    parser.add_argument("--initial-entropy", type=float, default=0.01)
    parser.add_argument("--min-entropy", type=float, default=0.001)
    parser.add_argument("--early-stop-patience", type=int, default=100)

    args = parser.parse_args()

    # 列出场景
    if args.list_scenarios:
        from c2o_drive.environments.carla.scenarios import list_scenarios, get_scenario
        print("\n可用场景:")
        for name in list_scenarios():
            s = get_scenario(name)
            print(f"  {name}: {s.description} (难度: {s.difficulty})")
        return

    print(f"\n{'='*70}")
    print(f" 自适应PPO训练")
    print(f"{'='*70}")
    print(f"场景: {args.scenario}")
    print(f"轮数: {args.episodes}")
    print(f"熵衰减: {args.entropy_decay} ({args.initial_entropy} → {args.min_entropy})")
    print(f"{'='*70}\n")

    # 创建输出目录
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"{args.scenario}_{args.entropy_decay}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        from torch.utils.tensorboard import SummaryWriter
        log_dir = Path(args.log_dir) / f"{args.scenario}_{args.entropy_decay}_{timestamp}"
        log_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(str(log_dir))
    except:
        writer = None

    # 创建PPO配置和模型
    from c2o_drive.algorithms.ppo import PPOConfig, PPOPlanner
    config = PPOConfig(
        learning_rate=args.lr,
        gamma=args.gamma,
        clip_epsilon=args.clip_epsilon,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        entropy_coef=args.initial_entropy,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    planner = PPOPlanner(config)

    # 创建环境
    from c2o_drive.environments.carla_env import CarlaEnvironment
    from c2o_drive.environments.carla.scenarios import get_scenario
    env = CarlaEnvironment(
        host=args.host,
        port=args.port,
        town=args.town,
        no_rendering=args.no_rendering,
    )

    # 训练循环
    reward_history = deque(maxlen=50)
    best_avg_reward = -float('inf')
    best_episode = 0
    no_improve_count = 0

    for episode in range(1, args.episodes + 1):
        # 1. 计算当前熵系数
        progress = episode / args.episodes
        if args.entropy_decay == 'linear':
            entropy = args.min_entropy + (args.initial_entropy - args.min_entropy) * (1 - progress)
        elif args.entropy_decay == 'exponential':
            entropy = args.min_entropy + (args.initial_entropy - args.min_entropy) * np.exp(-5 * progress)
        elif args.entropy_decay == 'cosine':
            entropy = args.min_entropy + 0.5 * (args.initial_entropy - args.min_entropy) * (1 + np.cos(np.pi * progress))
        else:
            entropy = args.initial_entropy

        planner.config.entropy_coef = max(entropy, args.min_entropy)

        # 2. 运行一个episode
        scenario_def = get_scenario(args.scenario)
        state, info = env.reset(options={'scenario_config': {
            'scenario': scenario_def,
            'scenario_name': args.scenario,
        }})

        planner.reset()

        # 生成候选轨迹
        reference_path = info.get('reference_path', [])
        if not reference_path:
            ego_x, ego_y = state.ego.position_m
            reference_path = [(ego_x + i * 5.0, ego_y) for i in range(planner.config.lattice.horizon + 1)]

        ego_state_tuple = (state.ego.position_m[0], state.ego.position_m[1], state.ego.yaw_rad)
        candidate_trajectories = planner.lattice_planner.generate_trajectories(
            reference_path=reference_path,
            horizon=planner.config.lattice.horizon,
            dt=planner.config.lattice.dt,
            ego_state=ego_state_tuple,
        )

        if not candidate_trajectories:
            print(f"Episode {episode}: 无有效轨迹，跳过")
            continue

        # 选择轨迹
        state_features = planner._extract_state_features(state)
        with torch.no_grad():
            logits, value = planner.network(state_features)
            action_probs = F.softmax(logits, dim=-1)
            action_dist = Categorical(probs=action_probs)
            action_idx = action_dist.sample().item()
            log_prob = action_dist.log_prob(torch.tensor(action_idx, device=logits.device))

        planner._last_action_idx = action_idx
        planner._last_log_prob = log_prob
        planner._last_value = value

        action_idx = min(action_idx, len(candidate_trajectories) - 1)
        trajectory = candidate_trajectories[action_idx]

        # 执行轨迹
        episode_reward = 0.0
        steps = 0
        collision = False

        for step in range(min(args.max_steps, len(trajectory.waypoints) - 1)):
            wp = trajectory.waypoints[step + 1]
            control = type('EgoControl', (), {
                'target_position_m': (wp[0], wp[1]),
                'target_speed_mps': 5.0
            })()

            result = env.step(control)
            state = result.observation
            episode_reward += result.reward
            steps += 1

            if result.info.get('collision', False):
                collision = True

            if result.terminated or result.truncated:
                break

        # 3. 存储到buffer
        if planner._last_log_prob is not None:
            planner.rollout_buffer.push(
                state=state_features,
                action=action_idx,
                reward=episode_reward,
                value=planner._last_value,
                log_prob=planner._last_log_prob,
                done=True,
            )

        # 4. PPO更新
        if len(planner.rollout_buffer) >= planner.config.batch_size:
            metrics = planner._ppo_update()
            if not args.quiet and episode % 10 == 0:
                print(f"  更新 - loss: {metrics.get('policy_loss', 0):.4f}, "
                      f"entropy: {metrics.get('entropy', 0):.4f}")

        # 5. 记录和保存
        reward_history.append(episode_reward)

        if len(reward_history) >= 50:
            avg_reward = np.mean(reward_history)

            # 保存最佳模型
            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                best_episode = episode
                no_improve_count = 0
                planner.save(str(output_dir / "ppo_best.pt"))
                if not args.quiet:
                    print(f"  ✨ 新最佳! Avg={avg_reward:.2f}")
            else:
                no_improve_count += 1

            # 早停
            if no_improve_count >= args.early_stop_patience:
                print(f"\n早停于Episode {episode} (最佳: Episode {best_episode})")
                break

        # 日志
        if writer:
            writer.add_scalar('Train/Reward', episode_reward, episode)
            writer.add_scalar('Train/Entropy', entropy, episode)
            writer.add_scalar('Train/BestAvg', best_avg_reward, episode)

        if not args.quiet:
            coll_str = "[COLL]" if collision else ""
            avg_str = f"Avg={np.mean(reward_history):.1f}" if len(reward_history) >= 10 else ""
            print(f"Ep {episode:>4}/{args.episodes} | R={episode_reward:>7.2f} | {avg_str} | "
                  f"Ent={entropy:.5f} | Steps={steps:>2d} {coll_str}")

        # 定期保存
        if episode % args.save_interval == 0:
            planner.save(str(output_dir / f"ppo_ep{episode}.pt"))

    # 完成
    planner.save(str(output_dir / "ppo_final.pt"))
    env.close()
    if writer:
        writer.close()

    print(f"\n✓ 训练完成!")
    print(f"  最佳模型: {output_dir / 'ppo_best.pt'} (Episode {best_episode}, Avg={best_avg_reward:.2f})")
    print(f"  最终模型: {output_dir / 'ppo_final.pt'}")


if __name__ == "__main__":
    main()
