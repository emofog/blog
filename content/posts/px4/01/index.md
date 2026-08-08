---
date: '2026-08-09T00:43:41+08:00'
draft: false
title: '01 PX4 HAL 导读与 micoair/h743-v2 增加 PWM11(PD14/TIM4_CH3)实录'
tags: [PX4, HAL, NuttX, FMU]
categories: [PX4源码阅读]
series: ['PX4源码阅读']
---

> 拿 `boards/micoair/h743-v2` 当例子,这一篇先说 PX4 的硬件抽象层(HAL)长什么样,再顺着"加一路 PWM"这个最小需求,看改一块飞控到底要动哪些文件。

# 1. PX4 的代码组织(三层视角)

第一次打开 PX4 仓库容易迷路,其实跟硬件相关的就三个根目录:

| 目录 | 角色 | 改它的频率 |
| --- | --- | --- |
| `boards/<vendor>/<board>/` | 板级:每块飞控一份 | 加新板必改 |
| `platforms/` | HAL:把外设抽象成可复用的 C++ 类 | 加通用能力才动 |
| `src/drivers/`、`src/modules/` | 设备驱动与飞行控制模块 | 加新传感器/新算法时改 |

硬件的真相都在板级目录里。HAL 看到的 `io_timers`、`i2c_hw_description`,都是板级文件用 `constexpr` 表填出来的,HAL 自己不写死。

## 1.1 HAL 内部的分层

`platforms/nuttx/src/px4/`(NuttX 是 PX4 跑的 RTOS,所有 STM32 飞控都在它上面):

```
platforms/nuttx/src/px4/
├── common/                       # 跨架构共用:board_ctrl, hrt, cpuload, console_buffer
├── stm/
│   ├── stm32_common/             # STM32 跨系列共用
│   │   ├── dshot/                # DSHOT 协议驱动
│   │   ├── hrt/                  # 高分辨率定时器
│   │   ├── io_pins/              # PWM/输入捕获/触发(io_timer.c, pwm_servo.c)
│   │   ├── led_pwm/              # LED PWM
│   │   ├── spi/                  # SPI 总线抽象
│   │   ├── tone_alarm/           # 蜂鸣器
│   │   └── ...
│   ├── stm32f4/  stm32f7/  stm32h7/   # 系列特定(目前主要是 ADC 寄存器布局)
│   └── stm32_common/include/px4_arch/
│       ├── io_timer.h            # MAX_IO_TIMERS / MAX_TIMER_IO_CHANNELS 宏
│       ├── io_timer_hw_description.h
│       ├── dshot.h
│       ├── spi_hw_description.h
│       ├── i2c_hw_description.h
│       └── ...
```

几个关键点:

- `io_timer` 不用 STM32 寄存器名,靠 `Timer::Timer1` 这种枚举和 `initIOTimer` / `initIOTimerChannel` 两个 `constexpr` 工厂,把硬件信息写到 `io_timers[]` 和 `timer_io_channels[]` 两个数组里。`io_timer.c` 启动时读这两张表,再去配 `TIMx->CCMR`、`CCER`、DMA、中断向量。
- `MAX_IO_TIMERS` 和 `MAX_TIMER_IO_CHANNELS` 这两个宏是 HAL 留给板级的容量口子,定义在 `io_timer.h:48-55`:

  ```c
  #ifdef BOARD_NUM_IO_TIMERS
  #define MAX_IO_TIMERS     BOARD_NUM_IO_TIMERS
  #else
  #define MAX_IO_TIMERS     2
  #endif
  #if DIRECT_PWM_OUTPUT_CHANNELS > 8
  #define MAX_TIMER_IO_CHANNELS  DIRECT_PWM_OUTPUT_CHANNELS
  #else
  #define MAX_TIMER_IO_CHANNELS  8
  #endif
  ```

  HAL 不自己定这两个数,直接读 `board_config.h` 里的 `BOARD_NUM_IO_TIMERS` 和 `DIRECT_PWM_OUTPUT_CHANNELS`。把板级宏改大,`io_timer.c` 里的 `for (int i = 0; i < MAX_TIMER_IO_CHANNELS; i++)` 就跟着扩,HAL 一行不用动。
- `src/drivers/pwm_out/PWMOut.cpp` 也用 `DIRECT_PWM_OUTPUT_CHANNELS` 决定 `_pwm_mask` 和 `setMaxNumOutputs`,上层(`mixer`、`control_allocator`、uORB 的 `actuator_outputs`)在编译期就拿到 11 个槽位。

一句话:PX4 的 HAL 几乎不写死硬件,只给一组 `constexpr` 工厂,让板级用表格把拓扑交出来。

# 2. 新增一块飞控要写哪些文件

`boards/micoair/h743-v2` 这个目录下的文件,就是一块飞控要准备的全部家当:

```
boards/micoair/h743-v2/
├── default.px4board              # 普通固件要启用的 Kconfig 模块
├── bootloader.px4board            # Bootloader 固件 Kconfig(更精简)
├── firmware.prototype            # bin 文件命名/版本原型
├── extras/                        # 额外烧录资产(如出厂 bootloader bin)
│
├── init/
│   ├── rc.board_defaults          # 板级默认参数(param set-default)
│   ├── rc.board_sensors           # 启动传感器驱动(bmi088, spl06, ...)
│   └── rc.board_extras            # 板级额外动作(OSD、外部外设)
│
├── nuttx-config/
│   ├── include/
│   │   ├── board.h                # 时钟/SDIO/RCC 等 NuttX 通用板级头
│   │   └── board_dma_map.h        # DMA 通道映射(给 SPI/UART 选 DMA 流)
│   ├── nsh/defconfig              # 应用固件的 NuttX 内核配置
│   ├── bootloader/defconfig       # Bootloader 的 NuttX 配置
│   └── scripts/
│       ├── script.ld              # 应用固件链接脚本
│       └── bootloader_script.ld   # Bootloader 链接脚本
│
└── src/
    ├── CMakeLists.txt             # 把这些 .c/.cpp 编进 drivers_board 库
    ├── board_config.h             # 板级核心定义:IO 口、ADC、PWM 数、串口映射
    ├── hw_config.h                # Bootloader 用的 VID/PID/CPU 型号等
    ├── init.c                     # 早期初始化(board_app_initialize)
    ├── bootloader_main.c          # Bootloader 入口
    ├── led.c                      # 板级 LED 驱动(继而注册到 drv_led)
    ├── usb.c                      # USB 识别/OTG 初始化
    ├── sdio.c                     # SD 卡底层
    ├── i2c.cpp                    # I2C 总线注册(板级 bus 列表)
    ├── spi.cpp                    # SPI 总线注册(含 DMA、片选)
    └── timer_config.cpp           # PWM/IO Timer 表(io_timers + timer_io_channels)
```

> 后面实操只动带 ★ 的两个文件。

## 2.1 几类文件的分工

按职责归纳一下,加板就是这五类:

1. **构建/裁剪(Kconfig 层)**
   - `default.px4board` / `bootloader.px4board`:逐行 `CONFIG_xxx=y` 决定启用哪些 drivers/modules,本质是 `make menuconfig` 的快照。
2. **系统集成脚本(RC 层)**
   - `init/rc.board_*`:NuttX 启动后由 `/etc/init.d/rcS` 依次调用,负责用命令行拉起 sensor、设默认 param。
3. **NuttX 内核配置**
   - `nuttx-config/nsh/defconfig`:管 `CONFIG_STM32H7_TIM4=y` 这类 NuttX 自己的 Kconfig。PWM 用到的定时器必须在这里打开,NuttX 才会给它分配中断向量和时钟门。
4. **板级 C/C++ 代码**
   - `src/board_config.h`:宏王国,GPIO 复用、ADC 通道、PWM 通道数、`/dev/ttyS<n>` 映射都在这里。
   - `src/timer_config.cpp`:整篇的戏眼,后面单独讲。
   - `src/init.c`:`stm32_boardinitialize` 在 NuttX 起来后第一个被调用,负责复位 PWM、把 GPIO 配成默认状态、初始化 SPI/USB。
5. **链接与烧录**
   - `firmware.prototype`、`extras/*.bin`、`scripts/*.ld`:管 Flash 分区和 `.px4` 产物。

加一块跟现有板子很像的飞控,直接 `cp -r boards/<vendor>/<existing> boards/<vendor>/<new>`,然后按这个清单 sed/改名,比从头写快得多。`boards/micoair/` 下就有 `h743` / `h743-aio` / `h743-lite` / `h743-v2` 四兄弟可以参考。

# 3. timer_config.cpp:把引脚变成通道的唯一入口

`boards/micoair/h743-v2/src/timer_config.cpp` 完整内容就几十行:

```cpp
constexpr io_timers_t io_timers[MAX_IO_TIMERS] = {
    initIOTimer(Timer::Timer1, DMA{DMA::Index1}),
    initIOTimer(Timer::Timer3, DMA{DMA::Index1}),
    initIOTimer(Timer::Timer4, DMA{DMA::Index1}),
    initIOTimer(Timer::Timer15),
};

constexpr timer_io_channels_t timer_io_channels[MAX_TIMER_IO_CHANNELS] = {
    initIOTimerChannel(io_timers, {Timer::Timer1, Timer::Channel4}, {GPIO::PortE, GPIO::Pin14}),
    initIOTimerChannel(io_timers, {Timer::Timer1, Timer::Channel3}, {GPIO::PortE, GPIO::Pin13}),
    initIOTimerChannel(io_timers, {Timer::Timer1, Timer::Channel2}, {GPIO::PortE, GPIO::Pin11}),
    initIOTimerChannel(io_timers, {Timer::Timer1, Timer::Channel1}, {GPIO::PortE, GPIO::Pin9}),
    initIOTimerChannel(io_timers, {Timer::Timer3, Timer::Channel4}, {GPIO::PortB, GPIO::Pin1}),
    initIOTimerChannel(io_timers, {Timer::Timer3, Timer::Channel3}, {GPIO::PortB, GPIO::Pin0}),
    initIOTimerChannel(io_timers, {Timer::Timer4, Timer::Channel1}, {GPIO::PortD, GPIO::Pin12}),
    initIOTimerChannel(io_timers, {Timer::Timer4, Timer::Channel2}, {GPIO::PortD, GPIO::Pin13}),
    initIOTimerChannel(io_timers, {Timer::Timer15, Timer::Channel1}, {GPIO::PortE, GPIO::Pin5}),
    initIOTimerChannel(io_timers, {Timer::Timer15, Timer::Channel2}, {GPIO::PortE, GPIO::Pin6}),
};

constexpr io_timers_channel_mapping_t io_timers_channel_mapping =
    initIOTimerChannelMapping(io_timers, timer_io_channels);
```

逐行说明:

- `io_timers[]` 列出被 PX4 拿来当 IO 用的定时器。这里 `Timer4` 选了 `DMA1`,DSHOT 之类的高速协议就靠这条 DMA。
- `timer_io_channels[]` 写每个通道对应的定时器、Channel、GPIO。下标就是 `pwm_out` 给外面看的通道号,从 0 起。比如 PWM1 对应 `PE14`,由 `TIM1_CH4` 驱动,后面的以此类推。
- `initIOTimerChannel` 是个 `constexpr` 工厂(`platforms/nuttx/src/px4/stm/stm32_common/include/px4_arch/io_timer_hw_description.h:42`),做三件事:
  1. 校验这个 pin 能不能映射到这个 timer/channel(编译期断言,手抖写错会直接编译失败);
  2. 根据 `Channel1~4` 算出 CCR 偏移和中断 mask;
  3. 在 `io_timers[]` 里反查这个 timer 的 index,填进 `ret.timer_index`。运行时 `io_timer.c` 拿 `timer_index + channel` 直接定位寄存器。
- `io_timers_channel_mapping` 把这两张表压成一个查找表,`io_timer.c` 在 `io_timer_channel_init` 里查它。

加一路 PWM,只在数组里多放一行就行,HAL 和 `pwm_out` 都不用动。

# 4. Case Study:给 micoair/h743-v2 加一路 PWM11(PD14 / TIM4_CH3)

需求很具体:`h743-v2` 现在只 10 路 PWM(PWM1~PWM10),`PD14` 正是 `TIM4_CH3` 的备用脚。`Timer4` 也已经登记在 `io_timers[]` 里,所以这次就是"一行 + 一宏"的事。

## 4.1 改之前先确认

手册上 PD14 的 AF2 就是 `TIM4_CH3`,`nuttx-config/nsh/defconfig` 里也已经开着 `CONFIG_STM32H7_TIM4=y`,所以 NuttX 配置和 `script.ld` 都不用动。新手容易漏的是:`CONFIG_STM32H7_TIM4` 一旦没开,`Timer4` 在编译期会触发 `nuttx_config_timer_enabled = false`(`io_timer_hw_description.h`),`initIOTimer(Timer::Timer4, ...)` 照样编过,但运行时定时器的时钟门不会被打开,看上去就是"配了但没输出"。

## 4.2 改动一:`board_config.h` 把通道数从 10 调到 11

`boards/micoair/h743-v2/src/board_config.h` 第 92 行附近:

```diff
 /* PWM
  */
-#define DIRECT_PWM_OUTPUT_CHANNELS   10
+#define DIRECT_PWM_OUTPUT_CHANNELS   11
```

这一行同时影响三处:

- HAL 的 `MAX_TIMER_IO_CHANNELS`(`io_timer.h:53-56`):`if DIRECT_PWM_OUTPUT_CHANNELS > 8` 分支让它等于 `DIRECT_PWM_OUTPUT_CHANNELS`,也就是 11。`io_timer.c` 里 `io_timer_channel_stats[MAX_TIMER_IO_CHANNELS]` 等数组跟着扩到 11。
- `src/drivers/pwm_out/PWMOut.cpp:43-44`:
  ```cpp
  _pwm_mask = ((1u << DIRECT_PWM_OUTPUT_CHANNELS) - 1);
  _mixing_output.setMaxNumOutputs(DIRECT_PWM_OUTPUT_CHANNELS);
  ```
  `_pwm_mask` 决定 `pwm_out` 公告给上层(`mixer`、`control_allocator`)的可用通道位图,11 路就是 `0b11111111111`。
- `init.c` 的 `board_on_reset` 循环 `for (int i = 0; i < DIRECT_PWM_OUTPUT_CHANNELS; ++i)`,也跟着走 11 次,保证每次复位都会把 11 个脚拉成输入态(防止 ESC 在软复位瞬间被点亮)。

> 不要顺手改 `BOARD_NUM_IO_TIMERS`(当前是 5,实际只用到 4 个 timer)。`MAX_IO_TIMERS` 统计的是被 PX4 接管为 IO 的定时器数量,PWM11 复用了已有的 `Timer4`,不用新增 timer 实体,这个宏保持原值。

## 4.3 改动二:`timer_config.cpp` 把 PD14 登记成第 11 个通道

`timer_io_channels[]` 末尾照原样加一行,数组下标就是 `pwm_out` 暴露的通道号:

```diff
 constexpr timer_io_channels_t timer_io_channels[MAX_TIMER_IO_CHANNELS] = {
     initIOTimerChannel(io_timers, {Timer::Timer1, Timer::Channel4}, {GPIO::PortE, GPIO::Pin14}),
     initIOTimerChannel(io_timers, {Timer::Timer1, Timer::Channel3}, {GPIO::PortE, GPIO::Pin13}),
     initIOTimerChannel(io_timers, {Timer::Timer1, Timer::Channel2}, {GPIO::PortE, GPIO::Pin11}),
     initIOTimerChannel(io_timers, {Timer::Timer1, Timer::Channel1}, {GPIO::PortE, GPIO::Pin9}),
     initIOTimerChannel(io_timers, {Timer::Timer3, Timer::Channel4}, {GPIO::PortB, GPIO::Pin1}),
     initIOTimerChannel(io_timers, {Timer::Timer3, Timer::Channel3}, {GPIO::PortB, GPIO::Pin0}),
     initIOTimerChannel(io_timers, {Timer::Timer4, Timer::Channel1}, {GPIO::PortD, GPIO::Pin12}),
     initIOTimerChannel(io_timers, {Timer::Timer4, Timer::Channel2}, {GPIO::PortD, GPIO::Pin13}),
     initIOTimerChannel(io_timers, {Timer::Timer15, Timer::Channel1}, {GPIO::PortE, GPIO::Pin5}),
     initIOTimerChannel(io_timers, {Timer::Timer15, Timer::Channel2}, {GPIO::PortE, GPIO::Pin6}),
+    initIOTimerChannel(io_timers, {Timer::Timer4, Timer::Channel3}, {GPIO::PortD, GPIO::Pin14}),
 };
```

这一行够用是因为:

- `Timer4` 已经在 `io_timers[]` 里,`initIOTimerChannel` 会反查它的 `timer_index`。新通道和原来的 PWM7/8 共享同一个 `TIM4` 外设,跟 `CH1/CH2` 共用 `CR1`/`PSC`,三个通道的 PWM 周期严格同源,相位差最多一两个 tick。
- `constexpr` 工厂会校验 `{Timer4, Channel3, PD14}` 在 STM32H7 复用表里合不合法。比如不小心写成 `PA7`(它不映射到 `TIM4_CH3`),编译期就会在 `Timer::Channel3` 分支报 `Timer not found`(`io_timer_hw_description.h:88-94`)。错配在编译期就死,不会留到飞控上才炸。

## 4.4 不需要改的地方(以及为什么)

| 路径 | 要不要改 | 原因 |
| --- | --- | --- |
| `default.px4board` | 否 | `CONFIG_DRIVERS_PWM_OUT=y` / `CONFIG_DRIVERS_DSHOT=y` 已经够,通道数运行时从 `board_config.h` 读 |
| `nuttx-config/nsh/defconfig` | 否 | `CONFIG_STM32H7_TIM4=y` 已开 |
| `init/rc.board_*` | 否 | 没引入新传感器,默认参数也不用加 |
| `src/spi.cpp` / `src/i2c.cpp` | 否 | 不影响总线拓扑 |
| `CMakeLists.txt` | 否 | `timer_config.cpp` 已经在 `drivers_board` 库列表里 |

要把这 11 路都切成 DSHOT 时,得再确认 `DShotConfig`(MIXER/几何)、DMA 流、反向,以及 `pwm_servo` 和 `dshot` 怎么复用同一个 CCR。

## 4.5 编译与上机验证

```bash
# 板级 + PX4 主仓库并行布局
make micoair_h743-v2          # 走 px4 的 cmake 工具链
make micoair_h743-v2 upload   # 通过 USB DFU 烧录
```

烧录完开机,串口进 NSH,三步验证:

1. **通道列表**

   ```text
   nsh> pwm info
   ```

   看到 11 行 `channel 0 ~ 10`,每行带 `TIMx_CHy @ PDn`(最后一行是 `gpio: GPIOD14`)。
2. **PWM 手动测试**

   ```text
   nsh> pwm arm
   nsh> pwm test -c 10 -p 1500      # channel 10 即 PWM11
   ```

   拿示波器或舵机测试器看 `PD14` 上有没有 1500 µs 的脉冲,周期 ~50 Hz。
3. **DSHOT(可选)**

   ```text
   nsh> dshot info
   nsh> dshot reverse -c 10
   nsh> dshot beep -c 10            # 让 ESC 哔一声
   ```

   PD14 上接的是支持 DSHOT 的 ESC,这一行能通信就说明 `Timer4_CH3` 的 DMA 触发、帧时序都正常。

> 排错小贴士:`pwm info` 看到 11 行但 PD14 没输出,先 `dmesg | grep -i tim4` 看有没有 `stm32_tim_init` 失败,再看 `CONFIG_STM32H7_TIM4` 有没有被 menuconfig 误关。`io_timer.c` 自己不报错,出问题基本都是 NuttX 那一层把 timer 整个禁掉了。

# 5. 小结

- PX4 的 HAL 不写死硬件,只给 `constexpr` 工厂;加一路 PWM/IO,等价于在板级数组里多放一行。
- 新增一块飞控,文件清单是死的:构建层(`*.px4board`)、集成层(`init/rc.board_*`)、NuttX 内核(`defconfig`)、板级代码(`board_config.h` / `timer_config.cpp` / `init.c`)、链接脚本(`*.ld`)。
- 这次给 `h743-v2` 加 PWM11 只动两个文件、两行:
  - `board_config.h`:`DIRECT_PWM_OUTPUT_CHANNELS 10 → 11`
  - `timer_config.cpp`:`timer_io_channels[]` 末尾加 `{Timer4, Channel3, PD14}`
