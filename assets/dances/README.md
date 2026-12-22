# SKILLS 舞蹈、徒手武术和后空翻

在「动作库」中选择动作。默认使用 SuperMimic 策略跟踪，也可选择参考姿态回放。参考轨迹合计约 12 分 17 秒，额外的进场和回站过渡另计。

| 动作 | 时长 | 文件名 |
| --- | ---: | --- |
| 舞蹈 · 震感舞 | 47.93 秒 | `popping.npz` |
| 舞蹈 · 霹雳舞 | 29.50 秒 | `breaking.npz` |
| 舞蹈 · 曳步舞 | 32.02 秒 | `shuffle.npz` |
| 舞蹈 · 西海岸舞 | 39.90 秒 | `west_coast.npz` |
| 舞蹈 · 长篇舞蹈组合 | 119.43 秒 | `long_dance.npz` |
| 武术 · 竞赛南拳 · 选段 | 21.30 秒 | `nanquan.npz` |
| 武术 · 段位长拳 · 二段 | 29.56 秒 | `changquan_2.npz` |
| 武术 · 段位长拳 · 三段 | 33.36 秒 | `changquan_3.npz` |
| 武术 · 42 式太极拳 · 开篇 | 60.94 秒 | `taichi_1.npz` |
| 武术 · 42 式太极拳 · 长篇 | 315.84 秒 | `taichi_long.npz` |
| 技巧 · 后空翻 | 7.10 秒 | `backflip.npz` |

## 播放文件和生成方法

`library.json` 保存显示顺序、名称及原始帧数和帧率。每款机身目录下的 NPZ 含 50 Hz 的 `position`、`rotation`、`translation` 和对应策略的 `joint_names`。参考回放使用平移数据，策略跟踪中的实际位移由物理仿真产生。灵巧手版复用 Hunter130S。

每款机型的 11 段播放文件均随仓库提供，见 [Hunter130 25DoF](hunter130_25dof/)、[Hunter130 29DoF](hunter130_29dof/) 和 [Hunter130S](hunter130s/)。播放使用独立的 `skills.onnx`，不改变实时动捕的通用模型。

后空翻共 356 帧。以 0 为起点，第 0～100 帧和第 255～355 帧分别保持对应机型的 AMP 零速度站姿 2 秒，第 128～216 帧保留原始起跳、腾空和落地缓冲轨迹。`returns_to_idle` 表示轨迹已包含回站，正常播完即可切回行走，提前停止仍使用常规恢复流程。旧训练清单记录的是原始 321 帧文件的校验值，重新导入该轮策略时请用 `--policies-only` 保留新版动作。

```bash
# 可选，在仓库根目录导入自己的动作库策略，归档要求见主 README
python3 tools/import_skills.py /path/to/skills-run --policies-only
.venv/bin/python -m unittest tests.test_dances -v
```

如需从外部 29 自由度轨迹重新生成动作，在仿真仓库根目录运行 `.venv/bin/python -m tools.retarget_motions --source-dir /path/to/data --source-xml /path/to/model.xml`。数据目录应包含 `manifest.json` 和 `source/`，模型文件为录制时使用的 MJCF。

## 来源和使用条件

- 震感舞、霹雳舞来自 [Kyry10](https://huggingface.co/Kyry10) 发布的舞蹈数据集，选用 AIST++ heldout 编舞。引用 Shuhei Tsuchida、Satoru Fukayama、Masahiro Hamasaki 和 Masataka Goto 的《AIST Dance Video Database: Multi-genre, Multi-dancer, and Multi-camera Database for Dance Information Processing》，ISMIR 2019。再分发时保留引用要求，商业使用参阅 [AIST 条款](https://aistdancedb.ongaaccel.jp/terms_of_use/)。
- 曳步舞、西海岸舞及长篇舞蹈组合来自 [Mitch Chaiet](https://huggingface.co/exptech) 于 2026 年发布的动作数据集，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。前两段由 Jasmine Coro 表演，长篇由 Mitch Chaiet 表演。使用重定向后的 CSV。
- 五段徒手武术来自 Zhongxiang Lei、Lulu Cao 等的 [KungfuAthleteBot](https://huggingface.co/datasets/LuluCao/KungfuAthleteBot)，选用 `org_smooth/ground_smoothed` 场景，场景号依次为 235、918、1315、1422、1307。数据仓库标注 [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)，参见[项目论文](https://arxiv.org/abs/2602.13656)。
- 上述十段轨迹都经过重采样、关节重定向和平滑。保留的是所选场景的完整时段，部分武术场景为套路选段。两段太极是不同录制。后空翻来自 SKILLS 的 BACKFLIP 动作，每款机型的播放文件均为 `backflip.npz`。
