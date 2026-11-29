---
date: '2026-08-09T00:43:41+08:00'
draft: false
title: 'PX4 飞控加一路 PWM：h743-v2 的 PD14 实战'
tags: [PX4, HAL, NuttX, FMU]
categories: [PX4源码阅读]
series: ['PX4源码阅读']
---

# PX4 飞控加一路 PWM：h743-v2 的 PD14 实战

> 以 `boards/micoair/h743-v2` 为例，从 PX4 HAL 的两张表讲到实战：把板上没被注册的 `PD14 / TIM4_CH3` 变成可用的第 11 路 PWM。最终只改两个文件、两行，但有几个坑值得提前知道。

---

## 问题与目标

`h743-v2` 出厂固件只有 10 路 PWM，板上的 4-pin SH1.0 接口（丝印 **LED**）用的是 `PD14 / TIM4_CH3`，在 PX4 侧却从未注册，`pwm_out` 完全看不到它。目标是把它接成 **PWM11**。

先给结论：

| 文件 | 改动 |
| --- | --- |
| `src/board_config.h` | `DIRECT_PWM_OUTPUT_CHANNELS` 从 `10` 改成 `11` |
| `src/timer_config.cpp` | 在 `timer_io_channels[]` 的 `Timer4_CH2` 之后插入 `{Timer4, Channel3, PD14}` |

剩下的篇幅解释为什么这两行够了，以及哪里容易踩坑。

---

## PX4 的 HAL 怎么描述 PWM

### 三层目录

第一次打开 PX4 仓库容易迷路，跟硬件相关的其实就三个根目录：

| 目录 | 角色 | 改它的频率 |
| --- | --- | --- |
| `boards/<vendor>/<board>/` | 板级：每块飞控一份 | 加新板必改 |
| `platforms/` | HAL：把外设抽象成可复用的 C++ 类 | 加通用能力才动 |
| `src/drivers/`、`src/modules/` | 设备驱动与飞行控制模块 | 加新传感器/新算法时改 |

硬件的真相都在板级目录里。HAL 看到的 `io_timers`、`i2c_hw_description`，都是板级文件用 `constexpr` 表填出来的，HAL 自己不写死。

### HAL 里的两张表

`platforms/nuttx/src/px4/stm/stm32_common/` 下，`io_pins/` 管 PWM/输入捕获，`include/px4_arch/io_timer.h` 定义容量宏。板级 `timer_config.cpp` 用 `initIOTimer` / `initIOTimerChannel` 两个 `constexpr` 工厂填两张表：

```cpp
constexpr io_timers_t io_timers[MAX_IO_TIMERS] = {
    initIOTimer(Timer::Timer1, DMA{DMA::Index1}),
    initIOTimer(Timer::Timer3, DMA{DMA::Index1}),
    initIOTimer(Timer::Timer4, DMA{DMA::Index1}),
    initIOTimer(Timer::Timer15),
};

constexpr timer_io_channels_t timer_io_channels[MAX_TIMER_IO_CHANNELS] = {
    initIOTimerChannel(io_timers, {Timer::Timer1, Timer::Channel4}, {GPIO::PortE, GPIO::Pin14}),  // PWM1
    // ...
};

constexpr io_timers_channel_mapping_t io_timers_channel_mapping =
    initIOTimerChannelMapping(io_timers, timer_io_channels);
```

- `io_timers[]` 列出被 PX4 接管的定时器；`timer_io_channels[]` 的每个元素对应一个 `(定时器, Channel, GPIO)`，**数组下标就是 `pwm_out` 的通道号**（从 0 起）。
- `initIOTimerChannel` 在编译期校验 pin 能否映射到该 timer/channel、算出 CCR 偏移与中断 mask，并在 `io_timers[]` 里反查 timer index。写错会在编译期失败。
- **同一 timer 的通道必须在数组里连续成组**，否则 `initIOTimerChannelMapping` 里的 `constexpr_assert("Timers are not grouped together")` 会拍死你。
- 容量由板级宏决定：`MAX_IO_TIMERS` 来自 `BOARD_NUM_IO_TIMERS`，`MAX_TIMER_IO_CHANNELS` 在 `DIRECT_PWM_OUTPUT_CHANNELS > 8` 时直接等于通道数。`src/drivers/pwm_out/PWMOut.cpp` 也用这个宏生成 `_pwm_mask` 和 `setMaxNumOutputs`，上层（mixer、control_allocator、uORB）在编译期就拿到对应数量的槽位。

一句话：HAL 不写死硬件，只给一组 `constexpr` 工厂，让板级用表格把拓扑交出来。

---

## 板级目录里有什么

`boards/micoair/h743-v2/` 下的文件就是一块飞控的全部家当，按职责分五类：

| 类别 | 关键文件 |
| --- | --- |
| 构建/裁剪 | `default.px4board`、`bootloader.px4board`（逐行 `CONFIG_xxx=y`） |
| 系统集成脚本 | `init/rc.board_defaults`、`rc.board_sensors`、`rc.board_extras` |
| NuttX 内核配置 | `nuttx-config/nsh/defconfig`（如 `CONFIG_STM32H7_TIM4=y`） |
| 板级 C/C++ | `src/board_config.h`、`src/timer_config.cpp`、`src/init.c` 等 |
| 链接与烧录 | `firmware.prototype`、`extras/*.bin`、`scripts/*.ld` |

加一块和现有板子很像的飞控，直接 `cp -r boards/<vendor>/<existing> boards/<vendor>/<new>` 再按清单改名，比从头写快得多。`boards/micoair/` 下就有 `h743`、`h743-aio`、`h743-lite`、`h743-v2` 四兄弟可参考。本次实战只动表里带 ★ 的两个文件：`board_config.h` 和 `timer_config.cpp`。

---

## 实战：给 h743-v2 加 PD14

### 为什么是 PD14

`h743-v2` 的 SH1.0 接口按 ArduPilot 习惯布线：

- **PD14 / TIM4_CH3**：ArduPilot 当作 PWM11，接单色 LED 调光信号。
- **PD15**：ArduPilot 当作 BUZZER OUTPUT。

对照 ArduPilot 的 `MicoAir743-v2` 板型定义可以确认 PWM11 = PD14 = TIM4_CH3，这个对应关系是硬件定死的，跟 PX4 侧的 `timer_io_channels[]` 有没有登记它无关。

PX4 这一侧，`board_config.h:108-109` 把 PD15 用作 `GPIO_TONE_ALARM_*`（tone_alarm），buzzer 是活的；但同一排线上的 PD14 从未出现在 `timer_config.cpp` 里，所以在 PX4 上是死的。

对比同厂旧板 `h743` 的 `timer_config.cpp` 就能看出差异——它把 Timer4 的四个通道全开了：

```cpp
initIOTimerChannel(io_timers, {Timer::Timer4, Timer::Channel1}, {GPIO::PortD, GPIO::Pin12}),  // PD12
initIOTimerChannel(io_timers, {Timer::Timer4, Timer::Channel2}, {GPIO::PortD, GPIO::Pin13}),  // PD13
initIOTimerChannel(io_timers, {Timer::Timer4, Timer::Channel3}, {GPIO::PortD, GPIO::Pin14}),  // PD14
initIOTimerChannel(io_timers, {Timer::Timer4, Timer::Channel4}, {GPIO::PortD, GPIO::Pin15}),  // PD15
```

到 `h743-v2`，板厂把 CH4（PD15）挪给 buzzer，CH1/CH2 留下，CH3（PD14）直接没补。所以这版「少一路 PWM」不是硬件问题，是出厂固件没登记。

### 改动一：`board_config.h` 把通道数调到 11

```diff
-#define DIRECT_PWM_OUTPUT_CHANNELS   10
+#define DIRECT_PWM_OUTPUT_CHANNELS   11
```

这一行同时影响三处：

- HAL 的 `MAX_TIMER_IO_CHANNELS`（`io_timer.h:53-56`）走到 `> 8` 分支，变成 11，`io_timer.c` 里相关数组跟着扩。
- `PWMOut.cpp:43-44` 的 `_pwm_mask` 与 `setMaxNumOutputs`，上层看到 11 个槽位。
- `init.c` 的 `board_on_reset` 循环走 11 次，复位时把 11 个脚拉成输入态，防止软复位瞬间误点亮 ESC。

> 不要顺手改 `BOARD_NUM_IO_TIMERS`（当前 5，实际用到 4 个 timer）。PWM11 复用已有的 `Timer4`，不需要新增 timer 实体。

### 改动二：`timer_config.cpp` 插入 PD14

新行**不能追加到数组尾部**，必须插在 `Timer4` 那组末尾（`Timer4_CH2` 之后、`Timer15_CH1` 之前），否则编译期报 `Timers are not grouped together`。

```diff
      initIOTimerChannel(io_timers, {Timer::Timer4, Timer::Channel1}, {GPIO::PortD, GPIO::Pin12}),  // 通道 6  PD12
      initIOTimerChannel(io_timers, {Timer::Timer4, Timer::Channel2}, {GPIO::PortD, GPIO::Pin13}),  // 通道 7  PD13
+     initIOTimerChannel(io_timers, {Timer::Timer4, Timer::Channel3}, {GPIO::PortD, GPIO::Pin14}),  // 通道 8  PD14 (PWM11)
      initIOTimerChannel(io_timers, {Timer::Timer15, Timer::Channel1}, {GPIO::PortE, GPIO::Pin5}),  // 通道 9  PE5
      initIOTimerChannel(io_timers, {Timer::Timer15, Timer::Channel2}, {GPIO::PortE, GPIO::Pin6}),  // 通道 10 PE6
```

改完后的完整表：

```cpp
constexpr timer_io_channels_t timer_io_channels[MAX_TIMER_IO_CHANNELS] = {
    initIOTimerChannel(io_timers, {Timer::Timer1, Timer::Channel4}, {GPIO::PortE, GPIO::Pin14}),  // PWM1  PE14 TIM1_CH4
    initIOTimerChannel(io_timers, {Timer::Timer1, Timer::Channel3}, {GPIO::PortE, GPIO::Pin13}),  // PWM2  PE13 TIM1_CH3
    initIOTimerChannel(io_timers, {Timer::Timer1, Timer::Channel2}, {GPIO::PortE, GPIO::Pin11}),  // PWM3  PE11 TIM1_CH2
    initIOTimerChannel(io_timers, {Timer::Timer1, Timer::Channel1}, {GPIO::PortE, GPIO::Pin9}),   // PWM4  PE9  TIM1_CH1
    initIOTimerChannel(io_timers, {Timer::Timer3, Timer::Channel4}, {GPIO::PortB, GPIO::Pin1}),   // PWM5  PB1  TIM3_CH4
    initIOTimerChannel(io_timers, {Timer::Timer3, Timer::Channel3}, {GPIO::PortB, GPIO::Pin0}),   // PWM6  PB0  TIM3_CH3
    initIOTimerChannel(io_timers, {Timer::Timer4, Timer::Channel1}, {GPIO::PortD, GPIO::Pin12}),  // PWM7  PD12 TIM4_CH1
    initIOTimerChannel(io_timers, {Timer::Timer4, Timer::Channel2}, {GPIO::PortD, GPIO::Pin13}),  // PWM8  PD13 TIM4_CH2
    initIOTimerChannel(io_timers, {Timer::Timer4, Timer::Channel3}, {GPIO::PortD, GPIO::Pin14}),  // PWM11 PD14 TIM4_CH3  ← 新增
    initIOTimerChannel(io_timers, {Timer::Timer15, Timer::Channel1}, {GPIO::PortE, GPIO::Pin5}),  // PWM9  PE5  TIM15_CH1
    initIOTimerChannel(io_timers, {Timer::Timer15, Timer::Channel2}, {GPIO::PortE, GPIO::Pin6}),  // PWM10 PE6  TIM15_CH2
};
```

几个关键点：

- **数组下标 ≠ 丝印编号**。新行插在 Timer4 组末尾（下标 8），Timer15 两条挪到 9、10。丝印 `PWM11`（PD14）在 `pwm_out` 里其实是 `Channel 8`，不是 10。
- 丝印 `PWM9/10` 本身没动，但它们的通道号从 8/9 变成 9/10。`mixer` 配置、QGC servo 映射、actuator test 用的是丝印号；调试时看到 `Channel N` 报错，先分清是哪套编号。
- 同一 Timer4 的 CH1/CH2/CH3 共享 `CR1`/`PSC`/DMA，周期严格同源。
- `constexpr` 工厂会校验 `{Timer4, Channel3, PD14}` 在 STM32H7 复用表里是否合法。写成 `PA7` 这种不映射到 `TIM4_CH3` 的脚，编译期就会报 `Timer not found`。

### 不需要改的地方

| 路径 | 要不要改 | 原因 |
| --- | --- | --- |
| `default.px4board` | 否 | `CONFIG_DRIVERS_PWM_OUT=y` 已够，通道数从 `board_config.h` 读 |
| `nuttx-config/nsh/defconfig` | 否 | `CONFIG_STM32H7_TIM4=y` 已开 |
| `init/rc.board_*` | 否 | 没引入新传感器 |
| `src/spi.cpp` / `src/i2c.cpp` | 否 | 不影响总线拓扑 |
| `CMakeLists.txt` | 否 | `timer_config.cpp` 已在 `drivers_board` 库里 |

> 顺带提醒：`CONFIG_STM32H7_TIM4` 一旦没开，`initIOTimer(Timer::Timer4, ...)` 照样能编过，但运行时时钟门不会打开，表现为「配了但没输出」。新手最容易漏这里。

---

## 构建与验证

**第一步必须 clean 重建**，原因见下一节：

```bash
rm -rf build/micoair_h743-v2
make micoair_h743-v2
make micoair_h743-v2 upload    # USB DFU 烧录
```

烧录后进 NSH 验证：

1. **通道列表**

   ```text
   nsh> pwm_out status
   ```

   会看到 11 行 `Channel 0 ~ 10`。注意 `Channel N` 是数组下标：`PWM11`（PD14）是 `Channel 8`，`PWM10`（PE6）是 `Channel 10`。

2. **PWM 手动测试**

   ```text
   nsh> actuator_test set -s 11 -v 0.5    # Servo 11 = 丝印 PWM11 (PD14)
   nsh> actuator_test set -s 11 -v 0      # 释放
   ```

   拿示波器或舵机测试器看 PD14 上有没有 1500 µs 脉冲（默认 1000~2000 µs，中位 `v=0.5`），周期约 50 Hz。注意命令是 `actuator_test`，不是 `pwm test`。

3. **DSHOT（可选）**

   ```text
   nsh> dshot start
   nsh> actuator_test set -s 11 -v 0.5
   ```

   PD14 接支持 DSHOT 的 ESC，`v` 会被转成 11-bit DSHOT 帧经 DMA 写进 `CCR3`。遥测走 `dshot telemetry -d /dev/ttyS<n>`，具体 UART 看 `board_config.h` 里 `RC_SERIAL_PORT` 的注释。

> 排错顺序：`pwm_out status` 有 11 行但 PD14 没输出，先 `dmesg | grep -i tim4`，再确认 `CONFIG_STM32H7_TIM4`；编译挂在 `constexpr_assert`，八成是把 `Timer4_CH3` 写到了 Timer15 后面；通道数对但老通道全 0，直接看下一节。

---

## 踩坑：Channel 10 全 0

没 clean 重建就烧录，串口会看到：

```text
Channel 8:  func: 0, value: 1000, ... center: 65535
Channel 9:  func: 0, value: 1000, ... center: 65535
Channel 10: func: 0, value:    0, ... center:     0
Timer 2: rate: 400 channels: 6 7 8
Timer 3: rate: 400 channels: 9 10
```

第一眼容易以为「Timer15 没配 DMA，PE6 死了」，其实不是。

**先确认 Channel 10 是谁**：按上面的插入位置，`Timer15_CH1/CH2` 挪到下标 9、10，所以 `Channel 10 = PE6 = Timer15_CH2`，不是新加的 PD14。`Timer 3: ... channels: 9 10` 也说明 PE5/PE6 已被 `io_timer` 正常接管，硬件是活的。

**真正死因是参数元数据陈旧**。`MixingOutput::printStatus()` 读的 `_function_assignment[i]`、`_disarmed_value[i]` 等数组，由 `updateParams()` 通过 `param_find("PWM_MAIN_FUNC<n>")` 这一组 param 查出。而 `PWM_MAIN_*10` 这组是构建时由 `Tools/module_config/generate_actuators_metadata.py` 扫描 `timer_config.cpp` 数出 11 行才生成的。增量构建里 JSON 缓存不失效，param 表里根本没有 `_10` 这套，`param_find` 全返回 `PARAM_INVALID`，于是 `Channel 10` 整行保持零值——**不是 PWM 没输出，是这条通道的元数据从来没存在过**。

`actualFailsafeValue(10)` 返回 0 也容易误读成 failsafe 设成 0；实际是没人写过 `_failsafe_value[10]`（初始化为 `UINT16_MAX`），走了 `default_failsafe` 路径。

**救法**：`rm -rf build/micoair_h743-v2 && make micoair_h743-v2`。重新生成 0..10 共 11 套 param 后，`Channel 10` 会回到正常默认值，`PWM_MAIN_FUNC11` 也会出现在 `param show` 里。**只要改了 `timer_io_channels[]` 的长度，这条就要默认走一遍**。

几个常被一起怀疑、但无关的点：

- Timer15 没传 `DMA{DMA::Index1}` 不影响 PWM。DMA 字段只服务 DShot；纯 PWM 由 `io_timer.c` 直接写 CCR。
- PE6 没被 PD15 的 buzzer 抢。`GPIO_TONE_ALARM_*` 占的是 PD15，跟 PE6 无关。
- 新增 Timer4_CH3 没有挤掉谁。`Timer4` 早就在 `io_timers[]` 里，新加的是 `timer_io_channels[]` 多一行，两个数组大小互不相干。

---

## 小结

- PX4 的 HAL 不写死硬件，只给 `constexpr` 工厂；加一路 PWM 等价于在板级数组里多放一行。
- 新增一块飞控，文件清单是固定的：构建层、集成层、NuttX 配置、板级代码、链接脚本。
- 给 `h743-v2` 加 PWM11 只动两个文件、两行：`DIRECT_PWM_OUTPUT_CHANNELS 10 → 11`；`timer_io_channels[]` 在 `Timer4_CH2` 之后插入 `{Timer4, Channel3, PD14}`。
- 三个最容易踩的坑：
  - **必须 clean 重建**，否则新增通道的 param 元数据不存在，`pwm_out status` 看上去像「新通道死了」。
  - **数组下标 ≠ 丝印号 ≠ channel 号**，出错时先分清按哪套编号。
  - **Timer15 不写 DMA 不是 bug**，DMA 只服务 DShot，纯 PWM 不需要。
