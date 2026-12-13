# hunter_sim

hunter_sim 是用于 Hunter130 系列的 MuJoCo 桌面仿真应用，运行于 Ubuntu 24.04。在顶部选择机器人型号，在右侧选择键盘行走、遥控器、Rebocap 动捕或动作库。切换型号会将新机器人放回起点。

| 型号 | 启动参数 | 机械配置 |
| --- | --- | --- |
| Hunter130S（默认） | `--robot hunter130s` | 29 个关节，每侧手腕有三个自由度 |
| Hunter130S · 灵巧手 | `--robot hunter130s_dexhand` | 29 个机身关节，左右 EC-DexHand v2 各 21 个手指关节 |
| Hunter130 原厂版 | `--robot hunter130_25dof` | 25 个关节，每侧手腕可滚转 |
| Hunter130 29 自由度版 | `--robot hunter130_29dof` | Hunter130 机身与上臂，在肘关节处接入 Hunter130S 小臂 |

Hunter 机身由 50 Hz 的 AMP 行走策略或 GenCoord SuperMimic 动捕策略控制。灵巧手版复用 Hunter130S 的 29 关节策略和动作轨迹，手指由独立的位置伺服控制。

## 在 Ubuntu 24.04 上安装

在工程目录的上一级打开终端，安装依赖并启动仿真。

```bash
cd hunter_sim
sudo apt update
sudo apt install python3-venv libgl1 libegl1 libxcb-cursor0 libxkbcommon-x11-0 fonts-noto-cjk pkexec acl
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run.sh
```

资源随仓库提供。Hunter130S 机器人模型来自部署仓库版本 `2d4a85f09f8f`，两款 Hunter130 的模型与电机参数来自 [HunterOpensource/amp](https://github.com/HunterOpensource/amp/tree/053c6dd627976faba39cf24b53c44d91cd545266/src/assets/robots)。可在启动时直接指定型号。

```bash
./run.sh --robot hunter130_25dof
```

`--deploy` 可覆盖整个部署资源根目录。该目录须包含所选型号的模型、网格和 `motors.json`。还需在 `src/ec_controller/config/policy/<机身型号>/` 下提供配套的 `amp.onnx` 和 `mimic.onnx`。动作库优先加载同目录下的 `skills.onnx`，自定义部署缺少该文件时沿用 `mimic.onnx`。

```bash
./run.sh --deploy /path/to/hunter_deploy
```

### Hunter130S 灵巧手版

```bash
./run.sh --robot hunter130s_dexhand
```

也可在顶部「机器人型号」选择「Hunter130S · 灵巧手」。双手初始目标为 URDF 零位。每只手的拇指有 5 个关节，其余四指各有 4 个。左右手的 URDF 和 STL 随包提供，使用 `--deploy` 时机身读取指定目录下的 `hunter130s` 资源。

#### EC 手套遥操

仿真按 `ec_glove_tool_stream_receive_demo` 的 TCP/UDP 示例接收手套数据。示例的 `stream_protocol.h` 定义帧格式，`docs/stream-protocol.md` 定义左右手数据字段。

1. 在灵巧手版右侧的「灵巧手遥操」选择 TCP 或 UDP，点击「开始接收手套」。默认 TCP、端口 `8080`。手套和仿真分属两台电脑时，在开始接收前勾选「接收局域网手套数据」。
2. 在连接手套的电脑上打开交互式终端，运行示例 README 中的发送命令。

   ```bash
   ec-glove-tool stream
   ```

3. 启用要跟随的左手、右手或双手，完成对应手侧和手套型号的手型标定，并启用 MediaPipe 输出。在 `Network connection` 中填写仿真电脑的 IPv4 地址（同机为 `127.0.0.1`），选择与仿真一致的协议和端口，点击 `Connect`。
4. 面板显示「左手跟随中」或「右手跟随中」后即可遥操。若显示「等待有效骨架」，检查该手是否已标定并启用了 MediaPipe 输出。每只手独立更新，停止接收或断流时保持最近的目标。切换身体控制模式可继续遥操，重置场景或切换机型会关闭手套接收。

仿真直接接收 `ec-glove-tool stream` 的数据。示例仓库 `ec_glove_tool_stream_receive_demo` 中的 `tcp_server` 和 `udp_server` 可单独用于查看原始 JSON，联调时将发送端指向当前使用的接收程序。

接收端校验帧头、长度、消息类型、CRC8 和帧尾。帧头序号与 JSON 序号独立，UDP 按 JSON 的 32 位序号处理乱序和回绕。仿真使用 `mediapipe` 的 21 个三维关键点，在手掌坐标系内匹配五指的指节方向，通过带关节限位的逆运动学生成弧度指令。只发送原始或增量编码器角度时，面板等待骨架数据。

如需从其他话题写入手指目标，可将消息交给仿真线程，在该线程调用 `sim.set_hand_targets(...)`。键名是 `left_hand_` 或 `right_hand_` 加原 URDF 关节名，可从 `sim.hand_actuators` 枚举。角度单位为弧度，超出限位的目标会截到关节边界。只更新消息中列出的关节。

```python
sim.set_hand_targets({"left_hand_finger_2": 0.6, "right_hand_thumb_1": -0.3})
```

行走、动捕和策略跟舞时，MuJoCo 位置伺服跟踪手指目标。参考姿态回放时，手指随每帧直接采用目标角度。切换控制模式保留手指目标，重置场景恢复零位。仿真假设腕部安装面与掌底贴合，法兰惯量按铝材密度估算。手指伺服增益和力矩上限为仿真设定值。

### 当前仿真策略

本机保留了 `/home/milkyway/docker/policy` 中的行走和实时动捕策略。动作库使用针对 SKILLS 的 11 段示例继续训练的专用 SuperMimic 策略。各机身新增 25,000 个训练迭代，表内最后一列为原权重步数加本轮迭代数。Hunter130S 灵巧手版与 Hunter130S 共用机身策略。

| 机型 | AMP 行走检查点 | 实时动捕步数 | 动作库累计步数 |
| --- | --- | ---: | ---: |
| Hunter130S | `model_20800.pt` | 280,540 | 305,540 |
| Hunter130 25DoF | `model_23700.pt` | 307,648 | 332,648 |
| Hunter130 29DoF | `model_22200.pt` | 289,230 | 314,230 |

AMP 使用各自中断前最后保存的版本，按训练配置使用 4 帧时间顺序观测、20 ms 控制周期，不额外裁剪网络动作。SuperMimic 使用三个已完成任务的 `final/policy_motion.onnx`，按 50 Hz 的外部参考轨迹每隔 2 帧取样，共取 10 帧。

部署文件位于 `assets/hunter_deploy/src/ec_controller/config/policy/<机身型号>/`。其中 `amp.onnx` 对应键盘和遥控器行走，`mimic.onnx` 对应实时动捕，`skills.onnx` 对应动作库的策略跟踪和回站。新增检查点位于 [本地训练目录](../supermimic/logs/skills-25000-20261213-144421/README.md) 各机型的 `final/` 下。

如需重新导入，在工程目录执行以下命令，完成后重启仿真。导入环境需要 ONNX 和 PyYAML，仿真运行环境只需要 ONNX Runtime。

```bash
../supermimic/.venv/bin/python tools/import_trained.py /home/milkyway/docker/policy
../supermimic/.venv/bin/python tools/import_skills.py ../supermimic/logs/skills-25000-20261213-144421 --policies-only
```

导入工具先核对归档校验和、关节顺序、观测维度和控制周期，再更新对应的部署文件。导入时只补充仿真需要的元数据，保留原始计算图和权重。`tools/import_amp.py` 和 `tools/import_policies.py` 适用于其他归档格式。

### 使用便携包

持有便携包时，可将 `hunter_sim-Ubuntu24.04-amd64.tar.gz` 复制到 Ubuntu 24.04（x86_64）桌面电脑，在终端解压并启动。

```bash
tar -xzf hunter_sim-Ubuntu24.04-amd64.tar.gz
cd hunter_sim
./run.sh
```

便携包自带 MuJoCo、Qt、ONNX Runtime、中文字体和 Hunter130 系列仿真资源，使用目标电脑的系统 Python 3.12 和桌面的 OpenGL 驱动，可离线启动。

## 操作

| 操作 | 控制方式 |
| --- | --- |
| 前进、后退、左右横移 | `W`、`S`、`A`、`D` 或方向键。也可按住右侧对应按钮 |
| 向左或向右转弯 | `Q` 或 `E`，单独按下时只发出转向指令 |
| 键盘急停 | 同按 `W + S`、`A + D` 或 `Q + E`，任意一组都能停止移动和转向 |
| 遥控器行走 | 在「遥控器」开始接收后，用 iBUS 发射机的摇杆前进、横移和转向 |
| 旋转或平移视角 | 按住左键旋转，按住中键平移 |
| 拉拽施力 | 实时运行时，用右键按住机器人的躯干或四肢并拖动。松开右键卸力 |
| 缩放 | 鼠标滚轮 |
| 实时动捕 | 切到「Rebocap 动捕」，接收 VMC 骨骼数据后校准并开始跟随 |
| 暂停或继续 | `Space` |
| 重置场景 | `R`，回到起点和初始视角 |
| 切换全屏 | `F11` |

相机默认跟随机器人。中键平移后可点「跟随相机」恢复跟随，或点「复位视角」恢复初始构图。

### 命令速度

右侧「键盘行走」面板的「命令速度」显示当前传给 AMP 策略的三轴指令，包含起步和松键时的加减速过渡。前后、横移以 m/s 表示，转向以 rad/s 表示。前进、左移、左转为正。急停时三项指令一起归零，机器人可能因惯性继续收步。暂停时保留当前帧的指令，复位后归零。

### AMP 速度范围

键盘使用固定速度。遥控器保留三款 Hunter 机身共同的 AMP 最终训练范围，取自训练归档的 `config/env.yaml` 中 `curriculum.command_vel.params.velocity_stages` 的最后一阶段。灵巧手版沿用 Hunter130S 的范围。

| 机身坐标系指令 | AMP 训练范围 | 键盘目标速度 |
| --- | --- | --- |
| 前后速度 `vx` | −1 ～ +2 m/s | W 前进 1.6 m/s，S 后退 1.0 m/s |
| 横移速度 `vy` | −1 ～ +1 m/s | A 左移、D 右移，均为 1.0 m/s |
| 转向角速度 `wz` | −3 ～ +3 rad/s | Q 左转、E 右转，均为 2.4 rad/s |

按住移动键，速度指令在 0.1 秒内从零升至目标值。斜向移动时先将方向向量归一化，再按各轴速度换算，可同时转向。普通松键时，对应轴的指令在 0.08 秒内降至零。

同按任意一组相反方向键，下一次 50 Hz 控制更新就会将全部移动和转向指令清零。按住两键保持急停，松开其中一个键后按仍按住的方向重新起步。方向键和面板按钮也可组合使用。急停只改变 AMP 指令，机器人在仿真中仍会因惯性迈步调整姿态。

## 遥控器

仿真直接读取 iBUS 接收机的串口数据，帧格式、死区、通道缩放和档位映射与部署仓库 `hunter_deploy/src/ec_radio/src/radio_node.cpp` 一致，不依赖 ROS。

1. 插入接收机，切换到右侧的「遥控器」标签，点击「刷新」，从列表中选择实际设备，例如 `/dev/ttyUSB0`。列表仅显示编号的 `/dev/ttyUSB` 串口。
2. 若当前用户缺少读写权限，桌面会弹出系统认证窗口。按提示输入管理员密码，看到「串口已就绪」后即可继续。已有权限时跳过此步。
3. 确认波特率（默认 `115200`），点击「开始接收」。收到数据后，卡片显示当前档位和 `vx`、`vy`、`wz` 三路速度指令。

授权需要桌面提供 Polkit 认证服务，并安装 `pkexec` 和 `acl`。密码由系统处理，仿真程序只请求为当前用户添加所选设备的读写权限。停止接收会关闭串口，权限保留到设备节点被移除。重新插拔后请刷新并重新选择。

| 通道 | 作用 | 指令 |
| --- | --- | --- |
| CH2 | 前后 | `vx`，前推至 +2 m/s，后拉至 −1 m/s |
| CH3 | 左右 | `vy`，推满为 ±1 m/s |
| CH0 | 转向 | `wz`，推满为 ±3 rad/s |
| CH4–CH7 | 模式切换 | 每次只按一个键，按键大于 1500 µs 生效 |

三个摇杆通道带 ±10% 死区，1450–1550 µs 归中。档位与部署端的 `controller_switcher_node` 一致：

| 通道 | 模式 | 仿真行为 |
| --- | --- | --- |
| CH4–CH7 全部松开 | Default 阻尼 | 停止动作播放与动捕，在遥控器页待命 |
| CH4 | Stand 站姿 | 同上，站立待命 |
| CH5 | AMP Walk 平衡与行走 | 使用摇杆控制前进、横移和转向 |
| CH6 | Mimic 动作库 | 在接收机下方显示动作面板，播放当前选中的动作，结束后回站 |
| CH7 | Quest 实时跟随 | 在接收机下方显示 VMC 面板，可开始接收和校准 |

遥控器模式下，键盘移动键始终停用。发射机切换档位时，界面保留在「遥控器」标签。要重播 CH6 的动作，先切回 CH5，再拨到 CH6。超过 0.5 秒未收到新帧时，摇杆指令归零，面板提示信号中断。

点击「停止接收」或切换到其他标签会关闭串口并清除遥控指令。要使用键盘，请选择「键盘行走」。返回「遥控器」后需再次点击「开始接收」。

## Mimic 动作库

打开右侧「动作库」，在「Mimic · 选择动作」中选择一条轨迹，点击「播放」。也可在遥控器页使用 CH6。默认的「SuperMimic 策略跟踪」由当前机型的策略控制电机，位移由 MuJoCo 物理仿真产生。「参考姿态回放」直接显示同一条轨迹的目标姿态和位移，方便对照。两次播放前可分别按 `R` 复位。

五支舞蹈包括震感舞、霹雳舞、曳步舞、西海岸舞和长篇舞蹈组合。五段徒手武术包括竞赛南拳、段位长拳二段和三段、42 式太极拳开篇与长篇。「技巧 · 后空翻」使用 SKILLS 里的后空翻轨迹。每款机身均使用单独重定向的 50 Hz 轨迹，灵巧手版复用 Hunter130S 机身轨迹。

动作库跟踪期间，如果机身高度或倾角超出普通站立范围，仿真器会对照当前参考动作的高度和朝向，识别预期的低姿势与翻转。普通行走和实时动捕沿用原复位条件。

面板显示当前进度和动作时长，首姿过渡另计。后空翻的参考轨迹共 7.10 秒，起势前和落地回稳后各保持默认站姿 2 秒，正常播完后直接交给 AMP。其余动作结束时另有回站过渡。顶部「暂停」可暂停或继续，点击「停止」或按 `Esc` 可提前结束。[动作时长、来源、许可与转换方法](assets/dances/README.md)

## Rebocap 15 点实时动捕

1. 在 Rebocap 客户端连接设备并完成动作校准，然后打开 PC 面板的「VMC输出」。 [Rebocap VMC 说明](https://doc.rebocap.com/zh-Hans/docs/third_party_software_access/VMC/)
2. 将 VMC 输出端口设为 `39539`，或在两边填写同一个 UDP 端口。同一台电脑使用 `127.0.0.1`。两台电脑使用仿真电脑的局域网 IPv4 地址，并在仿真中勾选「接收局域网数据」。
3. 在仿真中切换到「Rebocap 动捕」，点击「开始接收」。显示「已收到骨骼数据」后，点击「校准并开始跟随」。在 3 秒倒计时内自然站直、面向前方，双手放在身侧。显示「正在缓冲动捕数据」后就可以开始动作。

倒计时结束时，仿真记录人体的自然站姿和机器人在 MuJoCo 中的实际站姿。实时动作以这两个姿态为零位，机器人使用约 0.46 秒的跟随缓冲。SuperMimic 从已收到的动捕数据中每隔 0.04 秒取一个参考姿态，共 10 帧，覆盖 0～0.36 秒。缓冲不足时，跟随进度等待数据补齐。暂停后继续时会重新缓冲。停止跟随或信号中断时，机器人以校准时记录的站姿为回站目标。

如需使用 Hunter130S 的骨骼尺寸，在 Rebocap 的「骨架设置」中找到「骨架导入」，选择 `Hunter130S.rebo_skeleton` 并开启「应用导入骨架」。文件由 Hunter130S 的 MuJoCo 模型生成，包含每只脚的六个接触点。切换骨架后，在仿真中重新做站姿校准。 [Hunter130S 骨架配置](assets/rebocap/Hunter130S.rebo_skeleton) · [Rebocap 骨架导入说明](https://doc.rebocap.com/zh-Hans/docs/ui_help_doc/control/skeleton_setting/#骨架导入)

动捕模式跟随骨盆朝向以及躯干、手臂、手腕和双腿的姿态。仿真还会用 VMC 骨骼位置重建手相对身体的位置。检测到双手靠近，或手靠近胸口、髋部、另一侧前臂或同侧大腿时，会根据当前型号的碰撞表面调整手臂目标。接触由骨骼数据推断，精度取决于动作校准、人体比例和机器人关节限位。

SuperMimic 维持平衡，接触力和鼠标拖拽由 MuJoCo 计算。头部随躯干一起移动，地面位移取决于机器人迈步和接触。点击「停止跟随」或按 `Esc` 可回到站姿。信号中断后，重新收到骨骼数据时可再次校准并开始跟随。切回「键盘行走」即可恢复移动控制。

## 抗外力演示

让机器人站稳，再用右键拖动躯干。橙色箭头显示力的方向，视窗下方持续显示当前外力、本次拉拽的峰值和机器人坐标。当前外力旁的指示条显示拉力占 110 N 上限的比例。拉拽提供水平外力，控制器在受力时继续运行。松手后可观察机器人调整姿态。受力过大导致失稳时，软件会复位站姿并显示「失稳后已复位」。[MuJoCo 外力接口](https://mujoco.readthedocs.io/en/3.6.0/programming/simulation.html)
