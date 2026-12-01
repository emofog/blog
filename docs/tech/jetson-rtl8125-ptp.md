---
date: 2026-12-01
draft: false
title: 'Jetson Orin Nano 2.5G 网卡配置与 PTP 支持排查实录'
tags: [Jetson, RTL8125, PTP, NetworkManager]
categories: [技术积累]
---

# Jetson Orin Nano 2.5G 网卡配置与 PTP 支持排查实录

> 一块 RTL8125 2.5G 网卡，从“驱动认到了”一路查到“PTP 硬件时间戳用不了”。驱动绑定、NetworkManager 改绑、静态 IP 都顺利，最后卡在 `r8125` 的编译选项上。

文中的 MAC 地址用 `<MAC 地址>` 代替，IP 为示例地址。

---

## 设备和目标

设备是 NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super，系统 Ubuntu 22.04，内核 `5.15.199-tegra`。底板上除了板载千兆口，还通过 PCIe 挂了两块 Realtek 网卡：

```text
0007:01:00.0 Ethernet controller: Realtek RTL8125 2.5GbE Controller (rev 05)
0008:01:00.0 Ethernet controller: Realtek RTL8111/8168/8411 Gigabit Ethernet (rev 15)
```

需要让 2.5G 口 `enP7p1s0` 承担激光雷达的 PTP 授时链路。要确认的事情有三件：驱动有没有正常接管、静态 IP 怎么配、PTP 硬件时间戳能不能用。

---

## 一、先看驱动绑定

配 IP 之前，先确认网卡被内核正确接管：

```bash
lspci -nn | grep -i ethernet
lspci -k
```

重点看 `Kernel driver in use`：

- `0007:01:00.0`（RTL8125 2.5G）→ `r8125`
- `0008:01:00.0`（RTL8111 千兆）→ `r8168`

再补一条模块检查：

```bash
lsmod | grep r8125
```

```text
r8125                 249856  0
```

2.5G 口用的是 Realtek 专用 `r8125`，不是通用 `r8169` 兜底。驱动这一层没问题，才往下看网络配置。

---

## 二、连接绑错了接口

Jetson 的网络由 NetworkManager 管理，先看连接列表：

```bash
nmcli connection show
```

当时有两个以太网连接：`lidar` 和 `Wired connection 1`，但 `DEVICE` 列都是 `--`，都没绑到活动接口。继续查 `lidar`：

```bash
nmcli connection show lidar
```

关键字段是：

```text
connection.interface-name: enP8p1s0
connection.autoconnect: yes
```

`lidar` 绑的是千兆口 `enP8p1s0`，不是 2.5G 口。另一个 `Wired connection 1` 的 `interface-name` 是空，只是个占位连接。

对照 `lspci` 的总线号：`0008` 对应千兆口 `enP8p1s0`，`0007` 对应 2.5G 口 `enP7p1s0`。要让雷达走 2.5G，得把连接改绑过去。

---

## 三、改绑到 2.5G 口

先确认接口名和当前状态：

```bash
ip -brief link | grep enP7
```

```text
enP7p1s0  DOWN  <MAC 地址> <NO-CARRIER,BROADCAST,MULTICAST,UP>
```

`DOWN` 和 `NO-CARRIER` 只是没插网线，不影响改配置。改绑和激活：

```bash
sudo nmcli connection modify lidar connection.interface-name enP7p1s0
sudo nmcli connection up lidar
```

看到 `Connection successfully activated` 就说明改绑成功。

`nmcli connection modify` 改的是持久化配置，写在 `/etc/NetworkManager/system-connections/lidar.nmconnection` 里，重启和插拔网线都会按它拉起。这和 `ifconfig enP7p1s0 192.168.1.5` 不一样，后者重启就没了，而且在 NM 托管的接口上手动加地址，重连时可能被冲掉。

---

## 四、静态 IP 的配法

查 `lidar` 的 IPv4 配置：

```bash
nmcli -f ipv4.method,ipv4.addresses,ipv4.gateway,ipv4.dns,ipv4.routes connection show lidar
```

```text
ipv4.method:     manual
ipv4.addresses:  192.168.1.5/24
ipv4.gateway:    --
ipv4.dns:        --
ipv4.routes:     --
```

等效的 `nmcli` 写法：

```bash
sudo nmcli connection modify lidar \
  ipv4.method manual \
  ipv4.addresses 192.168.1.5/24
sudo nmcli connection up lidar
```

`manual` 加 `192.168.1.5/24`，不设网关、DNS 和额外路由。对 PTP 点对点链路来说这样合适：对端在同一个 `/24` 网段就能二层互通，PTP 报文走二层组播，不需要网关转发。不设网关还有个实际好处，避免 NetworkManager 往系统里加一条指向这个网口的默认路由，跟 Wi-Fi 或另一块网卡抢上网出口。

插上线后看物理状态：

```bash
ip -brief link show enP7p1s0
```

出现 `LOWER_UP` 说明链路通了，`ip addr show enP7p1s0` 能看到 `192.168.1.5/24`。

---

## 五、PTP：芯片有能力，驱动没开

链路和地址都就绪，检查时间戳能力：

```bash
sudo ethtool -T enP7p1s0
```

```text
Capabilities:
        software-transmit
        software-receive
        software-system-clock
PTP Hardware Clock: none
Hardware Transmit Timestamp Modes: none
Hardware Receive Filter Modes: none
```

只有软件时间戳，没有 `hardware-transmit`、`hardware-receive`、`hardware-raw-clock`，`PTP Hardware Clock` 是 `none`。这种状态下 `ptp4l -H` 起不来，只能用软件时间戳，精度和稳定性都不够雷达授时使用。

问题不在硬件。RTL8125 芯片本身带 PTP 硬件时钟，卡点在驱动。Realtek 官方 `r8125` 驱动的 Makefile 里，PTP 支持默认关闭，要在编译前显式打开：

```makefile
ENABLE_PTP_SUPPORT = y
ENABLE_PTP_MASTER_MODE = y
```

第二行只在需要这个口当 PTP 主时钟给雷达授时时才加。当前系统加载的 `r8125` 是默认编译产物，所以 `ethtool -T` 看不到任何硬件时间戳项。同类平台上有人验证过，换用启用 PTP 的驱动重编安装后，`ethtool -T` 会显示 `hardware-transmit` 和 `hardware-raw-clock`，并出现 `PTP Hardware Clock: 1`。

---

## 六、重编驱动并验证

路径是把 `r8125` 用 PTP 选项重新编译安装：

1. 拿到与当前内核匹配的 Realtek `r8125` 驱动源码，装好编译工具和内核头文件。Jetson 的内核头文件通常随 JetPack 一起提供。
2. 在驱动的 Makefile 里加上 `ENABLE_PTP_SUPPORT = y`，需要做主时钟再加 `ENABLE_PTP_MASTER_MODE = y`。
3. 编译安装模块。卸载模块前先把连接断开，否则接口还占用着驱动：

```bash
sudo nmcli connection down lidar
sudo modprobe -r r8125
sudo modprobe r8125
sudo nmcli connection up lidar
```

4. 再验证能力：

```bash
sudo ethtool -T enP7p1s0
```

期望看到硬件时间戳项，以及 `PTP Hardware Clock: N`。

有个风险要提前留意：有开发者反馈 RTL8125 的 PTP 在部分平台上不够稳，可能出现 PHC 不走时或 TX 时间戳异常。启用后先确认硬件时钟正常跑：

```bash
phc_ctl /dev/ptp0 get
```

再用 `ptp4l -H -i enP7p1s0` 起服务。如果 PHC 读数不动，就得换驱动版本或调整 linuxptp 配置，别直接拿去跑授时。

---

## 小结

排查按层走，每层都有对应的命令：

```text
驱动绑定   lspci -k / lsmod | grep r8125
连接绑定   nmcli connection show lidar
物理链路   ip -brief link，看 LOWER_UP
IP 地址    ip addr show enP7p1s0
时间戳能力 ethtool -T enP7p1s0
硬件时钟   phc_ctl /dev/ptp0 get
授时服务   ptp4l -H -i enP7p1s0
```

这次前四层都正常，卡在时间戳能力。`lidar` 原来绑在千兆口，改到 `enP7p1s0` 后静态 IP 生效，但 `ethtool -T` 只有软件时间戳。根因是 `r8125` 编译时没打开 PTP，属于 Jetson 上第三方网卡跑 PTP 时比较典型的坑。把“硬件识别、驱动绑定、连接绑定、IP 配置、时间戳能力”分开看，问题落在哪一层就很清楚。
