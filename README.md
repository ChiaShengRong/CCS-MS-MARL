

# 高级多船智能体训练环境

本项目实现了一个基于PPO算法的高级多船智能体训练与仿真平台，支持多智能体协作、复杂奖励系统、自适应学习、经验回放、环境事件等功能，适用于强化学习、群体智能、协同控制等研究方向。

## 目录结构

```
train_advanced_env.py         # 主训练与测试脚本
envs/
    __init__.py
    advanced_multi_ship_env.py    # 高级多船环境主类
    multi_ship_env.py             # 基础多船环境
    components/
        __init__.py
        base_entity.py            # 基础实体类
        environment_events.py     # 环境事件系统
        experience_buffer.py      # 经验回放缓冲区
        obstacle.py               # 障碍物定义
        reward_system.py          # 高级奖励系统
        ship.py                   # 船只实体
        target.py                 # 目标实体
```

## 主要特性
- **高级多船环境**：支持多船只协作、障碍物、动态目标、环境事件等。
- **丰富奖励系统**：实现层次化奖励、协作奖励、包围奖励、自适应奖励、风险评估等。
- **PPO训练框架**：支持并行环境、经验回放、奖励再构造、模型保存与测试。
- **可视化与数据分析**：支持训练/测试过程视频录制、数据保存与分析。

## 安装依赖
建议使用 Python 3.8+，推荐使用如下命令一键安装所有依赖：

```bash
pip install -r requirements.txt
```

> 依赖库及版本要求见 requirements.txt 文件。

## 快速开始
### 训练智能体
```bash
python train_advanced_env.py --mode train --num_ships 3 --use_fixed_speed --fixed_speed 2.0 --save_video --num_updates 10 --video_interval 1 --adaptive_feedback_enabled --use_experience_replay
```

### 测试智能体
```bash
python train_advanced_env.py --mode test --model model/model_10.pt --num_ships 3 --save_video --save_data
```

## 主要参数说明
- `--num_ships`：船只数量
- `--num_obstacles`：障碍物数量
- `--max_steps`：每轮最大步数
- `--use_fixed_speed`：是否使用固定速度
- `--adaptive_feedback_enabled`：是否启用自适应反馈
- `--use_experience_replay`：是否使用经验回放
- `--save_video`：是否保存训练/测试视频
- `--save_data`：是否保存训练/测试数据
- `--video_interval`：视频保存间隔
- `--save_interval`：模型保存间隔
- 其余奖励、环境、PPO等参数详见脚本注释

## 训练与测试结果
- 训练过程会自动保存模型、视频和数据到 `model/`、`video/`、`data/` 目录。
- 测试过程会生成测试视频、数据和可视化图表。

## 贡献与反馈
欢迎提交 issue 或 PR 进行改进。

## 许可证
本项目采用 MIT License。
