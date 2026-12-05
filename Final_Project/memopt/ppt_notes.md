# PPT 素材：C 部分（访存优化 memopt）

自用笔记，只放在 repo759，不复制到 mutton。每个数字都标了来源（Euler 作业号 / 哪张卡 / 本机）。
正式的英文说明和完整表格在 README.md。
图都在 `figures/`（最终版来自作业 138785，RTX 4000 Ada）：`ladder.png`、`prefill.png`、`regblock.png`、`decode.png`、`roofline.png`。

---

## PPT 提纲（最终版，建议 12 页，C 部分）

PPT 上的主数字统一用**作业 138785（RTX 4000 Ada，所有版本同一次作业）**；ncu 证据来自各步的作业，页上注明卡型即可。
每页的详细素材在后面对应的小节里（括号里是节号）。

| 页 | 标题 | 放什么（图 / 表） | 要讲的 1–3 句话 |
|---|---|---|---|
| 1 | 任务和方法 | 三段 kernel 示意（qk → softmax → pv）；版本表（README "Versions"） | 只改访存、计算量不变（FFMA 数相同）；每段单独计时；正确性：每次都和 CPU 双精度比，另外所有版本都用 A 的 PyTorch 参考校验（80/80 PASS，最大误差 1.4e-7）。(§1) |
| 2 | 结果总览 | `ladder.png` + Summary 表 | N=4096、d=64：23.6 → 0.97 ms，**24.4x**；d=128 最高 **33x**。三项必做 + 两项加分。(§0) |
| 3 | v0 的问题 | sector 表（32 sector / 12.5% 有效） | 一个 warp 读 32 行的同一列 → 8 倍浪费；两次矩阵乘占 90% 的时间。(§2) |
| 4 | v1 合并访存 7.7x | ncu：sector/request 32 → 4 | 预测 8x、实测 7.3–7.8x；反直觉点 1：浪费在 L1↔L2，而不是显存。(§3) |
| 5 | v2 bank conflict 和 padding | bank 编号示意（`tx*32+kk` 对 `tx*33+kk`）；wavefront 17 → 1 | 分块反而慢 2.1x → 32 路 conflict；补 1 个 float，qk 快 1.9x；反直觉点 2：pv 加 padding 反而变慢（丢了 LDS.128）。(§5, §6) |
| 6 | 关键洞察 | 表：v1 和 v2b 都是 16.78 M 条读指令 | Ada 上 L1 和 shared 是同一块硬件 → 真正的成本是**每次乘加要几条读指令** → 推出 v3、v4。(§7) |
| 7 | v3 float4 | 32 / 33 / 36 padding 表 | 读指令少 4 倍、仍无 conflict；反直觉点 3：wavefront 只少 25%，时间却减半。(§8) |
| 8 | v4 寄存器分块 + 资源取舍 | `regblock.png` + 资源表（寄存器 / occupancy / block 数） | 读指令/乘加 0.5 → 1/(2T)，ncu 完全吻合；**最优 T 因 kernel 和规模而异**：qk 要大 T（即使 occupancy 只有 17%），pv 要小 T（block 太少）。回应 TA 意见 1。(§12) |
| 9 | v6 double buffering | 两块缓冲的时序示意；Ada/SFF 两卡的对比表 | 藏的是**延迟**不是**字节**：decode 1.36x，大 prefill 只有 1.0–1.1x；ncu：等待全局读取的 stall −36~44%。(§15) |
| 10 | Roofline | `roofline.png` | 三 kernel 方案的算术强度只有 d/4 → v6 已到上限的 78%，softmax 占 43% → 只能靠融合（D），融合后的强度约 N/4。(§13) |
| 11 | Prefill vs decode | `decode.png` + 加速比表 | prefill 最好的 v4c 在 decode 最差，最简单的 v1 最快；假设被 ncu 推翻一半（所有版本的 V 都出了 L2）；decode 需要沿 key 方向并行。回应 TA 意见 2。(§16) |
| 12 | 测量的严谨性 + 总结 | 三次运行的差异表；一句话结论列表 | boost 频率 1.8–2.4 GHz 使片上受限的 kernel 差 25–35%，受显存限制的只差 1% → 预热 300 ms 后差异 < 4%；两种卡只在同型号内比较。(§11, §14) |

**每项优化一句话（第 12 页用）：**
- 合并访存：让一个 warp 读连续的 128 字节，7.7x。
- padding：只在有 conflict 的地方加，qk 1.9x；加错地方反而变慢。
- float4：同样的字节用 1/4 的指令，qk 1.9x。
- 寄存器分块：每个值用 T 次，2.4x（d=128 时 3.1x）；T 要按 kernel 和规模选。
- double buffering：只在延迟暴露时有效（decode 1.36x）。
- 下一步：不把 S 写回显存（D 的融合 kernel）；decode 要沿 key 方向切分。

**可以被问到的问题（准备好答案）：**
- "为什么 v0 这么慢，是不是故意的？" → 是，v0 故意让 threadIdx.x 走行方向，作为访存问题的起点；和 B 的 naive 比，最好版本快 8 倍（SFF 卡，baseline/README）。
- "为什么不和 PyTorch/cuBLAS 比？" → A 的对比表里有：PyTorch 在 GPU 上更快（A 在 5090 机器上测的 sdpa 0.43 ms 对 v3 1.24 ms，N=4096；那台机器没有 v4/v6 的数字）。sdpa 调用的是库里的注意力 kernel（很可能是融合的），不用把 S 写回显存；我们的三 kernel 方案受 roofline 限制，正好说明了 D 的必要性。
- "为什么 qk 不做 double buffering？" → d 方向只循环 2 次，没有可重叠的；而且两块 8×8 缓冲超过 48 KB。
- "数字可信吗？" → 每个版本都和 CPU 双精度 + PyTorch 校验；两种卡分开比较；预热修正后重复作业差异 < 4%。

---

## 0. 一句话故事线

> 同样的计算量（FFMA 数完全一样），只改"线程怎么访问内存"，N=4096、d=64 从 **23.6 ms 降到 0.97 ms（24.4x）**；d=128 从 43.8 降到 1.32 ms（**33x**）。
> 每一步都用 Nsight 计数器解释原因，而且计数和手算的预测完全对得上。
> 数据：Euler RTX 4000 Ada，作业 138785（所有版本在同一次作业里）。
> 但在 decode（Nq=1）下最多只快 4.2x → 第二个故事：**优化是针对工作负载的**。

主线（每一步都是被上一步的测量结果推出来的）：

1. 全局内存访问不合并 → **v1 合并访存**（7.7x）
2. 加 shared memory 分块，反而变慢 → 原因是 **bank conflict** → **v2b padding**（1.43x）
3. 分块 + padding 仍然没比 v1 快 → 真正的瓶颈是**每次乘加要几条读指令** → **v3 float4**（1.31x）
4. 让每个读进来的值多用几次 → **v4 寄存器分块**（2.4x）；最优分块大小因 kernel 和规模而异 → v4m 组合两者
5. pv 的 warp 太少、延迟藏不住 → **v6 double buffering**（decode 1.36x，大 prefill 只有 1.02–1.12x）
6. 现在三 kernel 方案已经达到它的 roofline 的 78%，softmax 占 43% → **只能靠融合（D）再进一步**
7. decode（Nq=1）的排名完全不同：prefill 最好的 v4c 在 decode 最差，最简单的 v1 在 Nk≤16384 时最快 → 需要不同的并行方式

---

## 1. 方法页（可信度）

- attention 拆成三个 kernel：qk（S=QKᵀ/√d）、softmax、pv（O=SV），每段单独计时，所以能看出每项优化作用在哪一段。
- 正确性：CPU 双精度参考，抽 256 行，最大绝对误差 < 1e-4。所有版本都在 1e-7 量级。
- 计时：CUDA event，先预热 300 ms（第 7 次之前是 3 次），再取 10 次里的最小值。
- **两张卡的坑**：Euler instruction 分区里混着 RTX 4000 SFF Ada（70 W，280 GB/s）和 RTX 4000 Ada（130 W，360 GB/s），Slurm 随机分配，而且 GRES 名称一样（`gpu:rtx4000ada`），没法指定。
  → 只比较同一作业里的数字；每个作业打印节点名和显卡名。
  → 两张卡上的加速比一致（合并 7.3x 对 7.8x，padding 1.41x 对 1.43x），说明结论不依赖具体哪张卡。
- ncu 会锁频率、清缓存，所以 ncu 时间只用来在 kernel 之间对比，不当作正式耗时。

---

## 2. v0 朴素版：问题在哪

- 写法：一个线程算一个输出，`threadIdx.x → 行号 i`（初学者常见写法）。
- 一个 warp 是 32 个相邻 x 的线程，它们读的是 32 个不同行的同一列 → 一次访问 32 个 sector，只有 12.5% 的字节有用。
- softmax 一个线程处理一行 → N=4096 时整个 GPU 上只有 4096 个线程；decode 时只有 1 个线程。
- 数据（Euler SFF 卡）：24.27 ms，其中 qk 占 44%、softmax 13%、pv 44% → 两次矩阵乘占了近 90%。

## 3. v1 合并访存：7.3x / 7.8x

- 改动：`threadIdx.x` 改为走内存里连续的那一维；K 先转置；softmax 改成一个 block 处理一行。
- **预测和实测对得上**（ncu，作业 118708）：
  - sector/request：32 → 4（store），16.5 → 2.5（load）
  - 每个 sector 的有效字节：12.5% → 82.5%
  - 82.5% 也能手算出来：广播读只用到 sector 32 B 中的 4 B，(4 + 4×32)/(5×32) = 82.5%
- 预测 8x，实测 7.3x。
- **反直觉点 1**：v0 浪费的不是显存（DRAM）流量。qk 在 v0 和 v1 都只从 DRAM 读了 1.05 MB（Q 和 K 各一次），浪费发生在 L1↔L2 之间。合并访存仍然有效，因为每个 sector 都要算一次传输。
- 转置的代价：8.9 μs，对比 qk 的 1.00 ms，不到 1%。
- 合并之后 softmax 达到 259 GB/s，接近 SFF 卡 280 GB/s 的峰值 → **已经被显存带宽限制**。

## 4. 缓存大小决定瓶颈（可以单独一页）

- N=2048 时 S 是 16.8 MB，能放进 L2（40 MB，`./memopt info` 实测）→ softmax 683 GB/s，**超过了显存峰值**，因为读的是 qk 刚写进 L2 的数据。
- N=4096 时 S 是 64 MB，放不进 L2 → 259 GB/s，被显存带宽限制。
- 结论：同一个 kernel，问题规模和 L2 大小的关系决定了它受哪个上限限制。

## 5. v2a 分块：反面教材（分块反而变慢）

- 32×32 tile 放进 shared memory，每个从全局内存读进来的数被 32 个线程复用。
- 但 qk 是 2.1 倍**变慢**（1.364 → 2.842 ms，SFF 卡）。
- 原因：qk 按列读 K 的 tile，`Ks[tx][kk]` 相邻线程相隔 32 个 float → 全部落在同一个 bank → **32 路 bank conflict**。
- ncu（作业 121248）：每条 shared load 平均 17 个 wavefront，可以精确算出来：Ks 32 个 + Qs 广播 2 个，平均 (32+2)/2 = 17。

## 6. v2b padding：1.89x（qk），以及"padding 不是免费的"

- 每行补 1 个 float（`[32][33]`）→ 第 tx 行落在 bank (tx+kk)%32，32 个线程正好各占一个 bank。
- ncu：wavefront 从 71.3 M 降到 16.8 M（4.25x），bank conflict 从 58.7 M 降到 0，qk 快了 1.89x。
- **反直觉点 2**：pv 本来就没有 conflict，加了 padding 反而变慢。原因是 33 个 float 的行不是 16 字节对齐，编译器没法再用 128 位的 `LDS.128`（SASS 里能看到）。
  → padding 是针对特定访问模式的修复，不是"加了就好"。

## 7. 关键洞察：为什么分块 + padding 还没 v1 快

- qk v2b 1.507 ms，v1 1.364 ms（SFF 卡）。
- Ada 上 L1 和 shared memory 是**同一块硬件**；v1 和 v2b 的内层循环都要 16.78 M 条读指令（一个从 L1 读，一个从 shared 读）。
- 分块确实把全局读请求减少了 32 倍，但这不是瓶颈。
- **真正的成本 = 每次乘加需要几条读指令**（两个版本都是 2 条）。
- 这条直接推出了后面两步：v3 让每条指令读得更宽，v4 让每个读进来的值被多次使用。

## 8. v3 float4：qk 1.94x，总时间 1.31x

- 改动：内层循环一条 `LDS.128` 读 4 个 float；全局→shared、softmax 读写也都改成 float4。
- **36 的 padding**（PPT 上放这张表）：

  | 每行 | 读 Ks 用的指令 | 每个 tile 的指令数 | conflict |
  |---|---|---|---|
  | 32 | LDS.128 | 16 | 32 路 |
  | 33 | LDS | 64 | 无 |
  | 36 | LDS.128 | 16 | 无 |

  36×4 = 144 字节，满足 16 字节对齐；128 位读取每批服务 8 个线程，8×4 正好覆盖 32 个 bank。

- ncu（N=2048）：
  - shared load 指令 16.78 M → 4.19 M（正好 4 倍），conflict 仍为 0
  - 时间 590 → 302 μs
- **反直觉点 3**：wavefront 只少了 25%（16.8 M → 12.6 M），时间却减半 → 证明瓶颈是**读指令条数**，不是 shared memory 搬运的字节数。这是对第 7 页结论的直接验证。
- 全局读：请求少 4 倍、sector 数不变 → 字节一样多，只是指令更少更宽。
- softmax：S 在 L2 里时（N=2048）快 1.21x；N=4096 时已经在显存带宽的约 90%（325 → 329 GB/s），没法再快。→ 优化要看瓶颈在哪。
- pv：内层循环不变，时间也不变 → 需要 v4。
- 正式数据（Euler RTX 4000 Ada，同一作业）：v2b 3.162 → v3 2.421 ms；qk 1.521 → 0.785 ms。

## 9. 全规模扫描（第 6 次，Euler SFF 卡，`results/sff_run1.txt`）

> 注意：这一节是第 6 次在 SFF 卡上的数字（没有 v4）。PPT 上的图和表请用第 7 次在 RTX 4000 Ada 上的数据（README 的 Results 部分、`figures/`），结论不变，只是数字不同。

图：`figures/ladder.png`（开场页）、`figures/prefill.png`、`figures/decode.png`。
卡的参数（`./memopt info`）：48 SM、1560 MHz、FP32 峰值 19.2 TFLOP/s、显存 280 GB/s、L2 40 MB。

- **v3 从 N=512 开始在所有规模上都最快**，两种 d 都是。N=4096 时相对 v0：d=64 是 8.5x，d=128 是 10.4x。
- **d=128 时 v3 的收益更大**（比 v1 快 1.59x，d=64 时是 1.19x）：qk 的计算量翻倍，v3 加速的那部分占比更大。
- **离峰值还很远**：v3 最高 1880 GFLOP/s（d=64）和 2260 GFLOP/s（d=128），只有峰值的 10–12%。→ 瓶颈是读指令，不是算力，这就是 v4 要解决的。适合放在 v4 之前作为过渡页。
- **所有版本的 GFLOP/s 在 N>2048 后都下降：S 放不进 L2 了。**
  - N=2048 时 S 是 16.8 MB（L2 是 40 MB），N=4096 时 S 是 64 MB。
  - v3 的 softmax：0.035 ms → 0.513 ms，数据量 4 倍，时间却是 14.7 倍。
  - 0.513 ms 对应 262 GB/s，是显存峰值的 93%。
  - 讲法：一张图说明"缓存容量是一道悬崖"。
- **softmax 的占比越来越大**：v0 时占 13%，v3 时占 18%。它已经到显存带宽上限，唯一的办法是不把 S 写回显存 → 引出 D 的融合 kernel（flash attention）。**这是和队友部分衔接的好过渡。**

## 10. Prefill 和 decode → 见第 16 节（第 8 次的最终结论）

## 11. 测量本身的坑：GPU 频率（推荐做成一页，很能体现严谨）

- 同一节点、同一型号（euler01，SFF）跑了 3 次全规模扫描（results/sff_run1/2/3）。
- qk 和 pv（受片上资源限制）在三次之间差 **1.25–1.35 倍**；softmax（N≥4096 时受显存带宽限制）只差 **1.1%**；v0 只差 2%。
- 第 2、3 次记录了频率：SM 频率在 **1785–2370 MHz** 之间变化，功耗最高 66 W（上限 70 W），温度 44°C → **不是因为过热或功耗墙而降频，而是 boost 频率本身不稳定**。
- 一句话讲法：**受片上资源限制的 kernel 跟着 SM 频率走，受显存限制的不跟** → 同一组数据，正好用来区分 kernel 的瓶颈类型。
- `./memopt info` 报告的是 1560 MHz，但卡实际跑到 2370 MHz → roofline 用实测的最高频率（29.1 TFLOP/s，而不是规格上的 19.2）。
- 很可能的原因：每次 ./memopt 都是新进程，GPU 从空闲状态开始，原来只预热 3 次（几毫秒），频率还没升上去。第 7 次改成预热 300 ms，看下次运行是否一致。

## 12. v4 寄存器分块（第 7 次，Euler RTX 4000 Ada）

- 思路：每个线程算 T×T 个输出，读进寄存器的每个值用 T 次。每次乘加需要的 shared memory 读指令：
  - qk：v3 0.5 → v4 1/(2T) = 0.25 / 0.125 / 0.0625
  - pv：v3 1.25 → (T+4)/(16T) = 0.19 / 0.125 / 0.094
  - **ncu 实测和预测完全一致**；三个版本的 FFMA 都是 268.4 M，说明计算量没变，只是读少了。
- 设计细节（可讲）：
  - qk 里线程负责的行相隔 16（ty, ty+16, …），而不是相邻的 T 行 → 128 位读取仍然没有 bank conflict（沿用 v3 的 36 padding）。
  - pv 里线程负责连续 4 列 → 读 V、写 O 都是 float4。
  - 寄存器数组必须完全展开（`#pragma unroll`），否则会被放到 local memory（显存）。这也是"循环展开"不再单独成为一个版本的原因。
- 结果（N=4096，d=64）：

  | | v3 | v4a (T=2) | v4b (T=4) | v4c (T=8) |
  |---|---|---|---|---|
  | qk (ms) | 0.772 | 0.361 | 0.234 | **0.211**（3.7x） |
  | pv (ms) | 1.196 | **0.355**（3.4x） | 0.374 | 0.426 |
  | 总时间 (ms) | 2.384 | 1.129 | **1.021**（2.3x） | 1.051 |

- **资源取舍（回应 TA 意见 1，PPT 上重点讲）**，ncu 作业 138761，N=2048：

  | | T | 寄存器 | occupancy（理论/实际） | block 数 | ncu 时间 |
  |---|---|---|---|---|---|
  | qk | 2/4/8 | 44/56/168 | 83/67/17% ・ 80/62/17% | 4096/1024/256 | 122/77/83 μs |
  | pv | 2/4/8 | 48/56/75 | 83/67/50% ・ 23/17/17% | 64/32/16 | 192/215/294 μs |

  - qk：T=8 时 168 个寄存器，每个 SM 只能放 1 个 block（occupancy 17%），warp 太少，延迟藏不住 → N=2048 时 T=4 最好，N=4096 时 block 多了，T=8 最好。
  - pv：只有 N×d 个输出，block 太少（T=8 时只有 16 个 block，48 个 SM 里 2/3 没活干），实际 occupancy 只有 17–23% → T 小反而快。
  - **一句话：最优分块大小由 kernel 的输出数量和问题规模决定，不是"越大越好"。** 扫描中也看得到：小 N 时 v4a 最快，中等 N 时 v4b 最快，大 N 和 d=128 时 v4c 最快。
- 把两个 kernel 各自最好的配置组合（qk T=8 + pv T=2）≈ 0.98 ms，比 v4b 再快 4%。v6 就从这个组合出发。

## 13. Roofline（`figures/roofline.png`）

- 三 kernel 方案至少要把 S 写一次、读一次、再写一次、再读一次 → 16N² 字节 → 算术强度约 d/4（d=64 时是 15.8 FLOP/B），**处在显存斜线上**。这里的上限是 360 GB/s × 15.8 = 5.7 TFLOP/s。
- 达到 roof 的比例（作业 138785）：v3 31% → v4b 74% → **v6 78%**（d=64）；d=128 时 v3 19% → v4c 58%。
- 峰值用实测的最高频率 2385 MHz 来算：29.3 TFLOP/s。最好的点是 v6 的 7.3 TFLOP/s（d=128，N=2048），即 25%。
- 融合 kernel（D）不写 S，算术强度约 N/4 = 1024 → 进入计算受限区。**这是引出 D 部分的最好的一张图。**
- softmax 的占比：v0 12% → v3 17% → **v6 43%**。它从 v1 开始就在显存带宽上限，只能靠融合去掉。

## 14. 测量方法的修正（接第 11 节）

- 预热从"3 次"改成"持续跑 300 ms"之后，两次作业（不同节点）总时间的差异中位数是 2.5%，最大 3.4%（之前 SFF 卡上差了 25–35%）。
- 记录到的忙碌时间采样点从 25–30 个增加到 190–200 个，平均频率稳定在 2.3 GHz 左右。
- 诚实说明：前后两次分到的卡型号不同（SFF → 非 SFF），所以不算严格的同卡对照，但频率已经稳定，结果也一致。

## 15. v6 double buffering（第 8 次）

- 对照组 v4m = qk 用 T=8 + pv 用 T=2（第 7 次各 stage 最好的组合），v4m → v6 只差 double buffering。
- 做法：两块 shared memory 缓冲。计算当前 tile 时，下一个 tile 的全局读取已经发出去了；每个 tile 只需 1 次 `__syncthreads()`，原来是 2 次。
- 只做 pv：qk 沿 d 只循环 2 次，没有可重叠的；而且 8×8 的两块缓冲会超过 48 KB。（这是"知道什么时候不做"的好例子。）
- 结果（pv 时间，两张卡一致）：

  | | Ada | SFF |
  |---|---|---|
  | decode Nk=16384 | 1.36x | 1.37x |
  | decode Nk=65536 | 1.36x | 1.37x |
  | prefill N=1024 | 1.33x | 1.32x |
  | prefill N=4096 | 1.06x | 1.00x |

- ncu（SFF 卡，作业 138786）：等待全局读取的 stall 减少 36–44%（prefill 2.66 → 1.48）。
- **讲法**：double buffering 藏的是**延迟**，不是**字节数**。
  - decode 时只有 1 个 block 在走完整个 KV cache，没有别的 warp 能藏延迟 → 效果好。
  - 大 prefill 时 pv 要从显存读 64 MB 的 S，瓶颈是字节数 → 效果小；缓冲变大还让 occupancy 从 41.9% 降到 37.5%。

## 16. Prefill vs decode（回应 TA 意见 2，PPT 上推荐单独一页）

相对 v0 的加速（作业 138785，d=64）：

| | prefill N=4096 | decode Nk=16384 | decode Nk=65536 |
|---|---|---|---|
| v1 | 7.7x | **4.2x** | 2.5x |
| v3 | 9.7x | 2.0x | 2.5x |
| v4c (8×8) | 22.0x | **1.2x** | 1.6x |
| v6 | **24.4x** | 3.0x | **3.9x** |

- **线程太少**：Nq=1 时 pv 只有 1–4 个 block（48 个 SM 里只有 1–4 个在干活），pv 占 90% 以上的时间。
- **反直觉点 5：prefill 最好的 v4c，在 decode 里最差**（128 行的 tile 里只有 1 行有用）；最简单的 v1 在 Nk≤16384 时最快（多余线程直接 return，没有 barrier）。
- **我的假设被 ncu 推翻了一半**（诚实地讲，很加分）：
  - 原来的假设：Nk=65536 时只有 v1 的 V 被挤出 L2（因为 v1 多存了一份转置的 K）。
  - ncu（`--cache-control none`）显示：Nk=16384 时 L2 命中率 98–100%；Nk=65536 时**所有版本**都掉到约 5%，从显存读的字节数正好等于 V 的大小（16.5 MB）。
  - 更正后的解释：大家都要从显存读 V；v1 只有 2 个 warp，在途请求最少，等待 stall 从 6.2 涨到 10.8，所以时间涨了 8.8 倍；v6 的在途请求最多，还能边算边读，所以在 Nk=65536 时最快。
  - 还没查清楚的：为什么 32 MB 的 K+V 放不进 40 MB 的 L2（L2 不是完美的 LRU）。
- **结论**：decode 需要沿 key 方向并行（把 KV cache 切给很多 block，再合并 softmax 的部分和，即 flash-decoding 的思路），而不是更大的寄存器分块。按团队分工，没有写专门的 decode kernel，同一套 kernel 在两种形状下都测了。

---

## 待补充
- [x] 第 6 次：Euler 全规模扫描的图和表（见第 9–11 节）
- [x] 降频检查（第 11 节）
- [x] 第 7 次：v4、roofline、预热修正（第 12–14 节）
- [x] v5 循环展开：不单独做（理由见第 12 节）
- [x] 第 8 次：v6、prefill vs decode（第 15–16 节）
- [x] 第 9 次（总结）：PyTorch 校验 80/80、README 定稿（交接 / 局限 / 文件列表）、本笔记加了 PPT 提纲

---

## 讲稿：中英对照（最终 4 页 PPT 的演讲备注，`/data/Zhengyang/Course/CS759/final-project-partC.pptx`）

PPT 里的备注是英文版。每页约 1.2 分钟，共约 5 分钟。加粗是要重读的地方，中英文的加粗位置一一对应。

### 第 1 页：Part C: Memory-Access Optimizations

**KEY MESSAGE: Same arithmetic, only memory access changes: 24x faster. (about 1.2 min)**

**核心信息：计算量完全不变，只改访存方式，快了 24 倍。（约 1.2 分钟）**

EN：My part is **memory-access optimization**. We start from a naive CUDA version that splits attention into three kernels: QK-transpose, softmax, and PV. **Every version does exactly the same arithmetic.** The only thing we change is how the threads touch memory.

中：我负责的是**访存优化**。我们从一个朴素的 CUDA 版本出发，它把 attention 拆成三个 kernel：QKᵀ、softmax 和 PV。**每个版本做的计算完全一样**，我们唯一改变的，是线程访问内存的方式。

EN：The key point is how we chose each step: **we measured the previous version with Nsight Compute and fixed the bottleneck it showed.**

中：关键在于每一步是怎么选出来的：**我们先用 Nsight Compute 测量上一个版本，再针对它暴露出的瓶颈去修。**

EN：First, **coalescing**. In the naive code a warp reads 32 different rows, so seven of every eight bytes are wasted. Letting neighboring threads read neighboring addresses gives **7.7x**.

中：第一步是**合并访存**。朴素版本里一个 warp 读的是 32 个不同的行，每 8 个字节就浪费 7 个。让相邻线程读相邻地址之后，快了 **7.7 倍**。

EN：Second, our shared-memory tiles had a **32-way bank conflict**. One extra float per row removes it. Third, the real cost turned out to be the **number of load instructions**, so we use 128-bit float4 loads.

中：第二步，我们的 shared memory 分块出现了 **32 路 bank conflict**，每行多补一个 float 就消除了。第三步，我们发现真正的代价其实是**读指令的条数**，所以改用 128 位的 float4 读取。

EN：Fourth, **register blocking** reuses every loaded value several times. That is the **biggest single step, 2.5x**. Finally, **double buffering** hides memory latency. And every version **matches PyTorch**.

中：第四步是**寄存器分块**，让每个读进来的值被重复使用多次，这是**单步收益最大的一步，2.5 倍**。最后用 **double buffering** 把访存延迟藏起来。而且每个版本的结果都**和 PyTorch 一致**。

*Transition: So how far did this get us?*

*过渡：那这些优化最终带来了多大的提升？*

### 第 2 页：Part C: Results

**KEY MESSAGE: 24.4x faster, and close to the limit of a three-kernel design. (about 1.2 min)**

**核心信息：快了 24.4 倍，已经接近三 kernel 方案的上限。（约 1.2 分钟）**

EN：At N = 4096 and head dimension 64, the time drops **from 23.6 milliseconds to under one millisecond: 24 times faster**, and 33 times for head dimension 128.

中：在 N = 4096、head 维度 64 时，耗时**从 23.6 毫秒降到不到 1 毫秒，快了 24 倍**；head 维度为 128 时快了 33 倍。

EN：On the left you can see every step. Notice that **tiling alone made it slower**, until we fixed the bank conflict with padding.

中：左图能看到每一步的效果。注意，**只加分块反而变慢了**，直到我们用 padding 修掉 bank conflict 才好转。

EN：The roofline on the right shows where we stand. With three separate kernels, the N-by-N score matrix has to go **through DRAM four times**, so the arithmetic intensity is only about d over 4. Our final version reaches **78% of that limit**, and softmax, which only streams S through memory, is now **43% of the time**.

中：右边的 roofline 说明了我们现在所处的位置。三个 kernel 分开执行时，N×N 的分数矩阵必须**在显存里来回四次**，所以算术强度只有大约 d/4。我们的最终版本已经达到**这个上限的 78%**；而 softmax 只是把 S 在显存里读写一遍，现在却占了**总时间的 43%**。

EN：So the next big speedup does not come from tuning these kernels. It comes from **never writing S to memory**: that is the fused kernel of Part D.

中：所以下一次大幅提速，不会来自继续调这几个 kernel，而是来自**根本不把 S 写回显存**，这就是 Part D 的融合 kernel。

*Transition: Two results answer the TA comments. First, resources.*

*过渡：接下来有两个结果回应了 TA 的意见。先看资源的取舍。*

### 第 3 页：Part C: Register Tile Size

**KEY MESSAGE: Bigger register tiles are not always better; the best size depends on the kernel and on N. (about 1.2 min)**

**核心信息：寄存器分块不是越大越好，最优大小取决于 kernel 和问题规模 N。（约 1.2 分钟）**

EN：The TA pointed out that **registers, shared memory and parallelism compete**. Register blocking shows this clearly. A bigger tile means fewer loads per multiply-add, but **more registers per thread and fewer thread blocks**.

中：TA 提到**寄存器、shared memory 和并行度之间会互相竞争**，寄存器分块正好清楚地体现了这一点。分块越大，每次乘加需要的读取越少，但**每个线程用的寄存器更多，线程块也更少**。

EN：The two kernels react differently. **QK has N-squared outputs**, so even with 8-by-8 tiles there are plenty of blocks. It is **fastest with 8 by 8**, even though 168 registers per thread leave only 17% occupancy.

中：两个 kernel 的反应不一样。**QK 有 N² 个输出**，即使用 8×8 的分块，线程块也足够多，所以它**用 8×8 最快**，尽管每个线程 168 个寄存器让 occupancy 只剩 17%。

EN：**PV has only N times d outputs.** With 8-by-8 tiles there are just 16 blocks for 48 SMs, so **two thirds of the GPU sits idle**, and small 2-by-2 tiles win.

中：**PV 只有 N×d 个输出。**用 8×8 分块时，48 个 SM 只分到 16 个线程块，**三分之二的 GPU 都闲着**，所以小的 2×2 分块反而更快。

EN：The chart shows the same pattern over N: small tiles for small problems, big tiles for big ones. **Our final version uses 8 by 8 for QK and 2 by 2 for PV.**

中：图里随 N 的变化也是同样的规律：问题小时用小分块，问题大时用大分块。**我们的最终版本对 QK 用 8×8，对 PV 用 2×2。**

*Transition: The second comment was about prefill versus decoding.*

*过渡：TA 的第二条意见是关于 prefill 和 decoding 的区别。*

### 第 4 页：Part C: Prefill vs. Decoding

**KEY MESSAGE: What works for prefill barely helps decoding. (about 1.2 min)**

**核心信息：对 prefill 有效的优化，对 decoding 几乎没有帮助。（约 1.2 分钟）**

EN：In decoding we have **one new query against a long KV cache**, and the picture changes completely. With a single query row, **PV runs on only one of the 48 SMs**.

中：decoding 时只有**一个新的 query，要和很长的 KV cache 计算**，情况就完全不同了。只有一行 query，**PV 只能在 48 个 SM 中的 1 个上运行**。

EN：The 8-by-8 tile that was great for prefill is **the worst here**: only one of its 128 rows is real. **Plain coalescing is the fastest up to 16 K keys.** Double buffering helps, **1.36x**, because it hides latency when only one block is working. But decoding really needs a different kind of parallelism: **splitting the KV cache across many blocks**.

中：在 prefill 里表现很好的 8×8 分块，在这里**反而最差**：它的 128 行里只有 1 行是有效的。**直到 16K 个 key，最简单的合并访存版本都是最快的。**double buffering 有帮助，快了 **1.36 倍**，因为只有一个线程块在工作时，它能把延迟藏起来。但 decoding 真正需要的是另一种并行方式：**把 KV cache 切分给很多个线程块**。

EN：Three lessons from Part C. **Measure first**: every step came from a profiler counter. **Match the fix to the bottleneck**: the same trick can help or hurt. And **measure carefully**: our cluster mixes two GPU models and the clock varies, so we warm up before timing and compare only on the same GPU type.

中：Part C 的三点经验：**先测量**，每一步都来自 profiler 的计数器；**优化要对准瓶颈**，同一个技巧可能有帮助，也可能帮倒忙；**测量本身也要严谨**，我们的集群混用两种型号的 GPU，频率也会变化，所以计时前要先预热，并且只在同一型号的 GPU 上比较。

*Close: That concludes Part C.*

*结束：Part C 的内容就到这里。*
